// Evolution-strategies league trainer. One process, N worker threads (default 10).
//   node --import tsx competitors/claude-fable-5.2/train.ts --tag official --minutes 84 --hard 88
// K independent ES "islands" (antithetic OpenAI-ES + Adam) start from random weights. Every candidate is
// scored on the same list of matches: the POLICIES bots, the island's own current centre, and snapshots of
// past centres from all islands (the league). At the end a dev-seed tournament picks the network to freeze.
import { Worker, isMainThread, parentPort } from 'node:worker_threads';
import { fileURLToPath } from 'node:url';
import * as fs from 'node:fs';
import * as path from 'node:path';
import { createHash } from 'node:crypto';
import { RULES, random } from '../../src/simulation';
import { setFast, runMatch, newOut, netActor, SCRIPTED_ACTORS, SCRIPTED_NAMES, paramCount, gaussFill, toJSON, type Actor, type MatchOut } from './fastsim';

const SIZES = [15, 32, 32, 2];
const NP = paramCount(SIZES);
const MAX_TICK = RULES.duration * RULES.hz;
// k: 0 = POLICIES bot (id = index), 1 = the island's own centre, 2 = league snapshot (id = pool id), 3 = inline weights
type MatchSpec = { k: number; id: number; seed: number; mode: number; side: number; noise: number };

function fitness(side: number, o: MatchOut): number {
  const used = (o.tick - o.startTick) / (MAX_TICK - o.startTick);
  const adv = (side === 0 ? 1 : -1) * o.adv / Math.max(1, o.steps); // mean (opp dist - my dist)/radius
  if (o.winner === side) return 1 + 0.2 * (1 - used) + 0.1 * adv;
  // "danger" = largest (distance from centre / ring radius) reached; 1 would be a ring-out
  // endAdv = (opp dist - my dist)/radius at the final tick: how far a clinch has been shifted onto the opponent's side
  const shape = 0.15 * adv + 0.15 * (side === 0 ? o.dng1 - o.dng0 : o.dng0 - o.dng1) + (o.winner < 0 ? 0.3 * (side === 0 ? 1 : -1) * o.endAdv : 0); // zero-sum
  if (o.winner === 1 - side) return -1 - 0.2 * (1 - used) + shape;
  return shape;
}

if (!isMainThread) {
  const pool = new Map<number, Actor>();
  type Isl = { theta: Float64Array; sigma: number; matches: MatchSpec[]; centre: Actor };
  let rd: Isl[] = [];
  const out = newOut(), eps = new Float64Array(NP), cand = new Float64Array(NP);
  setFast(false); // exact summation order everywhere (the re-associated variant measured no faster)
  const evalW = (w: Float64Array, isl: Isl, outcomes: number[] | null) => {
    const me = netActor(SIZES, w); let sum = 0;
    for (const m of isl.matches) {
      const opp = m.k === 0 ? SCRIPTED_ACTORS[m.id] : m.k === 1 ? isl.centre : pool.get(m.id)!;
      if (m.side === 0) runMatch(me, opp, m.seed, m.mode, m.noise > 0 ? 1 : -1, m.noise, out);
      else runMatch(opp, me, m.seed, m.mode, m.noise > 0 ? 0 : -1, m.noise, out);
      sum += fitness(m.side, out);
      if (outcomes) outcomes.push(out.winner < 0 ? 0 : out.winner === m.side ? 1 : -1);
    }
    return sum / isl.matches.length;
  };
  parentPort!.on('message', (msg: any) => {
    if (msg.type === 'snap') { pool.set(msg.id, netActor(SIZES, msg.w)); return; }
    if (msg.type === 'round') { rd = msg.islands.map((i: any) => ({ ...i, centre: netActor(SIZES, i.theta) })); return; }
    if (msg.type === 'es') {
      const isl = rd[msg.isl], fits: number[] = [];
      for (const seed of msg.seeds as number[]) {
        gaussFill(seed, eps);
        for (let k = 0; k < NP; k++) cand[k] = isl.theta[k] + isl.sigma * eps[k];
        fits.push(evalW(cand, isl, null));
        for (let k = 0; k < NP; k++) cand[k] = isl.theta[k] - isl.sigma * eps[k];
        fits.push(evalW(cand, isl, null));
      }
      parentPort!.postMessage({ tid: msg.tid, fits }); return;
    }
    if (msg.type === 'centre') {
      const isl = rd[msg.isl], outcomes: number[] = [];
      const fit = evalW(isl.theta, isl, outcomes);
      parentPort!.postMessage({ tid: msg.tid, fit, outcomes }); return;
    }
    if (msg.type === 'sel') { // official starts, both sides, points per opponent
      setFast(false);
      const me = netActor(SIZES, msg.w), pts: number[] = [];
      for (const o of msg.opps as { k: number; id: number; w?: Float64Array }[]) {
        const opp = o.k === 0 ? SCRIPTED_ACTORS[o.id] : o.k === 2 ? pool.get(o.id)! : netActor(SIZES, o.w!);
        let p = 0, n = 0;
        for (const seed of (o.k === 0 ? msg.seedsS : msg.seedsP) as number[]) {
          runMatch(me, opp, seed, 0, -1, 0, out); p += out.winner === 0 ? 1 : out.winner < 0 ? .5 : 0;
          runMatch(opp, me, seed, 0, -1, 0, out); p += out.winner === 1 ? 1 : out.winner < 0 ? .5 : 0; n += 2;
        }
        pts.push(p / n);
      }
      parentPort!.postMessage({ tid: msg.tid, pts }); return;
    }
  });
} else {
  main().catch(e => { console.error(e); process.exit(1); });
}

async function main() {
  const arg = (name: string, def: string) => { const i = process.argv.indexOf('--' + name); return i >= 0 ? process.argv[i + 1] : def; };
  const MINUTES = +arg('minutes', '2'), NW = Math.min(10, +arg('workers', '10')), K = +arg('islands', '3'), P = +arg('pairs', '40'), TAG = arg('tag', 'trial');
  const SIGMA0 = +arg('sigma', '0.05'), LR0 = +arg('lr', '0.02'), L2 = +arg('l2', '0.01'), HARD = +arg('hard', String(MINUTES + 4));
  const SNAP = +arg('snap', '8'), CH = 2, LOGN = +arg('logn', '20');
  const LR_MULT = [1, 1.5, 0.7], SIG_MULT = [1, 1.3, 0.8]; // islands hedge over step size / exploration width
  const T0 = Date.now();
  const dir = path.dirname(fileURLToPath(import.meta.url));
  const res = JSON.parse(fs.readFileSync(path.join(dir, '../../reservation.json'), 'utf8'));
  let trainSeed: number = res.training[0] + (TAG === 'official' ? 1000000 : 0);
  const nextSeed = () => { const s = trainSeed++; if (trainSeed > res.training[1]) trainSeed = res.training[0]; return s; };
  fs.mkdirSync(path.join(dir, 'logs'), { recursive: true }); fs.mkdirSync(path.join(dir, 'checkpoints'), { recursive: true });
  const logFile = path.join(dir, 'logs', `${TAG}.log`);
  const log = (s: string) => { const line = `[${((Date.now() - T0) / 60000).toFixed(2)}m] ${s}`; console.log(line); fs.appendFileSync(logFile, line + '\n'); };
  log(`start ${new Date().toISOString()} tag=${TAG} minutes=${MINUTES} hard=${HARD} workers=${NW} islands=${K} pairs=${P} sigma=${SIGMA0} lr=${LR0} l2=${L2} lrMult=${LR_MULT} sigMult=${SIG_MULT} net=${SIZES.join('-')} params=${NP} firstSeed=${trainSeed}`);

  const workers = Array.from({ length: NW }, () => new Worker(fileURLToPath(import.meta.url)));
  const pending = new Map<number, (r: any) => void>(); let nextTid = 0; const idle = [...workers]; const queue: any[] = [];
  const pump = () => { while (idle.length && queue.length) idle.pop()!.postMessage(queue.shift()); };
  for (const w of workers) { w.on('message', (r: any) => { idle.push(w); const cb = pending.get(r.tid)!; pending.delete(r.tid); cb(r); pump(); }); w.on('error', e => { console.error('worker error', e); try { freeze(islands[0].theta, 'worker-error fallback'); } catch { } process.exit(1); }); }
  const submit = (task: any): Promise<any> => new Promise(resolve => { task.tid = nextTid++; pending.set(task.tid, resolve); queue.push(task); pump(); });
  const broadcast = (msg: any) => { for (const w of workers) w.postMessage(msg); };

  const islands = Array.from({ length: K }, () => {
    const theta = new Float64Array(NP); gaussFill(nextSeed(), theta); let p = 0;
    for (let l = 1; l < SIZES.length; l++) { const nIn = SIZES[l - 1], nOut = SIZES[l], sc = 1 / Math.sqrt(nIn); for (let q = 0; q < nOut * nIn; q++) theta[p + q] *= sc; p += nOut * nIn; for (let q = 0; q < nOut; q++) theta[p + q] = 0; p += nOut; }
    return { theta, m: new Float64Array(NP), v: new Float64Array(NP), t: 0 };
  });
  const pool: { id: number; isl: number; gen: number; w: Float64Array }[] = [];
  const rnd = random(nextSeed());
  const side = () => rnd() < .5 ? 0 : 1;
  const buildMatches = (): MatchSpec[] => {
    const ms: MatchSpec[] = [];
    for (const id of [1, 2, 3]) for (const mode of [0, rnd() < .5 ? 1 : 2]) ms.push({ k: 0, id, seed: nextSeed(), mode, side: side(), noise: 0 });
    ms.push({ k: 0, id: 0, seed: nextSeed(), mode: rnd() < .5 ? 0 : 2, side: side(), noise: 0 });
    ms.push({ k: 1, id: 0, seed: nextSeed(), mode: 0, side: side(), noise: 0 }); ms.push({ k: 1, id: 0, seed: nextSeed(), mode: 1, side: side(), noise: 0 });
    if (pool.length) {
      const picks: number[] = [], recentN = Math.min(pool.length, 3 * K);
      for (let q = 0; q < 2; q++) picks.push(pool.length - 1 - Math.floor(rnd() * recentN));
      picks.push(pool.length - 1 - Math.floor(rnd() * Math.max(1, Math.floor(pool.length / 4)))); // last quarter of the league
      for (let q = 0; q < 2; q++) picks.push(Math.floor(rnd() * pool.length)); // anywhere in its history
      for (const pi of picks) {
        ms.push({ k: 2, id: pool[pi].id, seed: nextSeed(), mode: 0, side: side(), noise: rnd() < .3 ? 0.01 : 0 });
        ms.push({ k: 2, id: pool[pi].id, seed: nextSeed(), mode: rnd() < .5 ? 1 : 2, side: side(), noise: rnd() < .3 ? 0.01 : 0 });
      }
    }
    return ms;
  };
  const saveCentres = (name: string) => fs.writeFileSync(path.join(dir, 'checkpoints', name), JSON.stringify({ round, minutes: (Date.now() - T0) / 60000, centres: islands.map(i => toJSON(SIZES, i.theta)) }));
  const outFile = path.join(dir, TAG === 'official' ? 'bot.json' : `${TAG}_bot.json`);
  const freeze = (w: Float64Array, why: string) => {
    const text = JSON.stringify(toJSON(SIZES, w)); fs.writeFileSync(outFile, text);
    const sha = createHash('sha256').update(text).digest('hex'); log(`FROZEN ${path.basename(outFile)} (${why}) sha256=${sha}`); return sha;
  };
  let round = 0;
  const hardTimer = setTimeout(() => { log('HARD LIMIT reached, freezing island 0 centre and exiting'); freeze(islands[0].theta, 'hard-limit fallback'); process.exit(2); }, HARD * 60000);

  const trainEnd = T0 + MINUTES * 60000, eps = new Float64Array(NP), g = new Float64Array(NP);
  const cats = ['S0', 'SR', 'self', 'P0', 'PR'];
  let agg = islands.map(() => cats.map(() => [0, 0, 0])), aggFit = islands.map(() => 0), aggN = 0, matchCount = 0, lastLogT = Date.now(), lastCk = Date.now();
  while (Date.now() < trainEnd) {
    const prog = (Date.now() - T0) / (MINUTES * 60000);
    const sigmas = islands.map((_, i) => SIGMA0 * SIG_MULT[i % 3] * (1 - 0.5 * prog)), lrs = islands.map((_, i) => LR0 * LR_MULT[i % 3] * (1 - 0.8 * prog));
    const specs = islands.map((isl, i) => ({ theta: isl.theta, sigma: sigmas[i], matches: buildMatches() }));
    broadcast({ type: 'round', islands: specs });
    const jobs: Promise<any>[] = [], seedsByIsl: number[][] = [];
    for (let i = 0; i < K; i++) {
      const seeds = Array.from({ length: P }, () => nextSeed()); seedsByIsl.push(seeds);
      for (let c = 0; c < P; c += CH) jobs.push(submit({ type: 'es', isl: i, seeds: seeds.slice(c, c + CH) }).then(r => ({ i, c, fits: r.fits as number[] })));
      jobs.push(submit({ type: 'centre', isl: i }).then(r => ({ i, c: -1, fit: r.fit as number, outcomes: r.outcomes as number[] })));
    }
    const rs: any[] = await Promise.all(jobs);
    for (let i = 0; i < K; i++) {
      const isl = islands[i], fits = new Float64Array(2 * P), sigma = sigmas[i], lr = lrs[i];
      for (const r of rs) if (r.i === i) {
        if (r.c >= 0) for (let q = 0; q < r.fits.length; q++) fits[2 * r.c + q] = r.fits[q];
        else { aggFit[i] += r.fit; specs[i].matches.forEach((m, j) => { const c = m.k === 0 ? (m.mode === 0 ? 0 : 1) : m.k === 1 ? 2 : (m.mode === 0 ? 3 : 4); agg[i][c][1 - r.outcomes[j]]++; }); }
      }
      matchCount += (2 * P + 1) * specs[i].matches.length;
      const order = Array.from({ length: 2 * P }, (_, q) => q).sort((a, b) => fits[a] - fits[b]);
      const rank = new Float64Array(2 * P); order.forEach((q, r) => { rank[q] = r / (2 * P - 1) - 0.5; });
      g.fill(0);
      for (let j = 0; j < P; j++) { const d = rank[2 * j] - rank[2 * j + 1]; if (d === 0) continue; gaussFill(seedsByIsl[i][j], eps); for (let k = 0; k < NP; k++) g[k] += d * eps[k]; }
      isl.t++; const b1 = 0.9, b2 = 0.999, c1 = 1 - b1 ** isl.t, c2 = 1 - b2 ** isl.t, sc = 1 / (2 * P * sigma);
      for (let k = 0; k < NP; k++) {
        const gk = g[k] * sc; isl.m[k] = b1 * isl.m[k] + (1 - b1) * gk; isl.v[k] = b2 * isl.v[k] + (1 - b2) * gk * gk;
        isl.theta[k] += lr * (isl.m[k] / c1) / (Math.sqrt(isl.v[k] / c2) + 1e-8) - lr * L2 * isl.theta[k];
      }
    }
    round++; aggN++;
    if (round % SNAP === 0) for (let i = 0; i < K; i++) { const e = { id: pool.length, isl: i, gen: round, w: islands[i].theta.slice() }; pool.push(e); broadcast({ type: 'snap', id: e.id, w: e.w }); }
    if (round % LOGN === 0) {
      const secs = (Date.now() - lastLogT) / 1000;
      log(`round=${round} pool=${pool.length} sigma0=${sigmas[0].toFixed(4)} lr0=${lrs[0].toFixed(4)} ${(matchCount / secs).toFixed(0)} matches/s | ` + islands.map((_, i) => `i${i} fit=${(aggFit[i] / aggN).toFixed(3)} ` + cats.map((c, ci) => `${c}=${agg[i][ci].join('/')}`).join(' ')).join(' | '));
      agg = islands.map(() => cats.map(() => [0, 0, 0])); aggFit = islands.map(() => 0); aggN = 0; matchCount = 0; lastLogT = Date.now();
    }
    if (Date.now() - lastCk > 5 * 60000) { saveCentres(`${TAG}_latest.json`); lastCk = Date.now(); }
  }
  log(`training finished after ${round} rounds; league size ${pool.length}; seeds used up to ${trainSeed - 1}`);
  saveCentres(`${TAG}_final_centres.json`);

  // ---- selection on development seeds (official starts only) ----
  const cands: { name: string; w: Float64Array }[] = [];
  for (let i = 0; i < K; i++) { cands.push({ name: `isl${i}-final`, w: islands[i].theta }); for (const p of pool.filter(p => p.isl === i).slice(-8)) cands.push({ name: `isl${i}-gen${p.gen}`, w: p.w }); }
  const nPoolOpp = Math.min(60, pool.length), poolIdx = [...new Set(Array.from({ length: nPoolOpp }, (_, j) => nPoolOpp > 1 ? Math.round(j * (pool.length - 1) / (nPoolOpp - 1)) : 0))];
  const opps: any[] = [0, 1, 2, 3].map(id => ({ k: 0, id })).concat(poolIdx.map(pi => ({ k: 2, id: pool[pi].id })), islands.map(isl => ({ k: 3, id: 0, w: isl.theta })));
  const seedsS = Array.from({ length: 40 }, (_, q) => res.development[0] + q), seedsP = Array.from({ length: 6 }, (_, q) => res.development[0] + 1000 + q);
  const selRes = await Promise.all(cands.map(c => submit({ type: 'sel', w: c.w, opps, seedsS, seedsP })));
  const table = cands.map((c, ci) => {
    const pts = selRes[ci].pts as number[], scr = pts.slice(0, 4), net = pts.slice(4);
    const mScr = scr.reduce((a, b) => a + b, 0) / 4, mNet = net.length ? net.reduce((a, b) => a + b, 0) / net.length : 0;
    return { name: c.name, score: 0.65 * mNet + 0.35 * mScr, league: mNet, practice: mScr, vs: Object.fromEntries(SCRIPTED_NAMES.map((n, q) => [n, scr[q]])), ci };
  }).sort((a, b) => b.score - a.score);
  for (const r of table) log(`SEL ${r.name.padEnd(16)} score=${r.score.toFixed(4)} league=${r.league.toFixed(4)} practice=${r.practice.toFixed(4)} ${SCRIPTED_NAMES.map(n => `${n}=${r.vs[n].toFixed(3)}`).join(' ')}`);
  const best = table[0];
  const sha = freeze(cands[best.ci].w, `selected ${best.name}`);
  fs.writeFileSync(path.join(dir, 'logs', `${TAG}_selection.json`), JSON.stringify({ selected: best.name, sha256: sha, rounds: round, leagueSize: pool.length, wallMinutes: (Date.now() - T0) / 60000, table }, null, 1));
  log(`done; total wall-clock ${((Date.now() - T0) / 60000).toFixed(2)} min`);
  clearTimeout(hardTimer);
  await Promise.all(workers.map(w => w.terminate()));
  process.exit(0);
}
