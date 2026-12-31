// Master: OpenAI-style evolution strategies with a mirror-symmetric MLP, self-play hall of fame,
// the four practice bots as fixed opponents, and dev-seed checkpoint selection at the end.
// Several independent ES lineages start from different random weights and share one hall of fame
// (so they also train against each other); the weakest lineage is culled at fixed times by a
// dev-seed tournament, so one bad random start cannot sink the run.
// Usage: npx tsx competitors/claude-opus-5.5/train.ts --minutes 89 --select 4 --workers 10 --lineages 3 --cull 20,40 --out runs/official
import { Worker } from 'node:worker_threads';
import { mkdirSync, writeFileSync, appendFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { MLP, expand, freeCount, gaussFill, PRACTICE_NAMES } from './lib.ts';
import { random } from '../../src/simulation.ts';
import type { MatchSpec } from './worker.ts';

const args = Object.fromEntries(process.argv.slice(2).reduce<[string, string][]>((a, v, i, arr) => (v.startsWith('--') ? [...a, [v.slice(2), arr[i + 1]]] : a), []));
const DIR = new URL('.', import.meta.url).pathname;
const MINUTES = Number(args.minutes ?? 90);          // total wall-clock budget including selection
const SELECT_MIN = Number(args.select ?? Math.min(7, MINUTES * 0.1)); // reserved for final selection
const WORKERS = Math.min(10, Number(args.workers ?? 10));
const OUT = DIR + (args.out ?? 'runs/trial');
const SIZES = (args.sizes ?? '15,32,32,2').split(',').map(Number);
const PAIRS = Number(args.pairs ?? 64);
const SIGMA0 = Number(args.sigma ?? 0.06), SIGMA_MIN = 0.025;
const LR0 = Number(args.lr ?? 0.03), LR_MIN = 0.008;
const WD = 0.002;
const SNAP_EVERY = 8, MON_EVERY = 20;
const RUN_SEED = Number(args.seed ?? 1);
const RAND = Number(args.rand ?? 0.25); // fraction of training matches with randomized start
const LINEAGES = Number(args.lineages ?? 3);
const CULL = (args.cull ?? '20,40').split(',').map(Number).filter(x => x > 0); // minutes at which the weakest lineage is dropped
const TRAIN = [710000000, 719999999], DEV = [2410000000, 2419999999];
mkdirSync(OUT, { recursive: true });
const LOG = OUT + '/train.log', GENLOG = OUT + '/generations.jsonl';
const t0 = Date.now();
const elapsedMin = () => (Date.now() - t0) / 60000;
const log = (s: string) => { const line = `[${new Date().toISOString()} +${elapsedMin().toFixed(2)}m] ${s}`; console.log(line); appendFileSync(LOG, line + '\n'); };

// ---------------- worker pool ----------------
type Job = { msg: any; resolve: (v: any) => void };
const workers: Worker[] = []; const idle: Worker[] = []; const queue: Job[] = []; const pending = new Map<Worker, Job>();
function pump() { while (idle.length && queue.length) { const w = idle.pop()!, j = queue.shift()!; pending.set(w, j); w.postMessage(j.msg); } }
function run(msg: any): Promise<any> { return new Promise(resolve => { queue.push({ msg, resolve }); pump(); }); }
function broadcast(msg: any): Promise<void> {
  return Promise.all(workers.map(w => new Promise<void>(res => { const h = (m: any) => { if (m.type === 'ack') { w.off('message', h); res(); } }; w.on('message', h); w.postMessage(msg); }))).then(() => {});
}
for (let i = 0; i < WORKERS; i++) {
  const w = new Worker(new URL('./worker.ts', import.meta.url));
  w.on('message', (m: any) => { if (m.type === 'ack') return; const j = pending.get(w)!; pending.delete(w); idle.push(w); j.resolve(m); pump(); });
  w.on('error', e => { log('WORKER ERROR ' + e.stack); process.exit(1); });
  workers.push(w); idle.push(w);
}

// ---------------- state ----------------
const NF = freeCount(SIZES);
type Lin = { k: number; theta: Float64Array; m1: Float64Array; m2: Float64Array; adamT: number; gen: number; alive: boolean };
function initTheta(seed: number) { // random init, scale 1/sqrt(fan_in) per layer, zero biases
  const theta = new Float64Array(NF); const g = gaussFill(seed, new Float64Array(NF)); let o = 0;
  for (let l = 1; l < SIZES.length; l++) {
    const rows = l === SIZES.length - 1 ? 1 : SIZES[l] / 2, nin = SIZES[l - 1];
    for (let r = 0; r < rows; r++) { for (let j = 0; j < nin; j++) theta[o + j] = g[o + j] / Math.sqrt(nin); theta[o + nin] = 0; o += nin + 1; }
  }
  return theta;
}
const lins: Lin[] = Array.from({ length: LINEAGES }, (_, k) => ({ k, theta: initTheta(RUN_SEED * 7777 + 13 + k * 101), m1: new Float64Array(NF), m2: new Float64Array(NF), adamT: 0, gen: 0, alive: true }));
type Snap = { id: string; k: number; gen: number; free: Float64Array };
const hof: Snap[] = [];
const checkpoints: { id: string; k: number; gen: number; free: Float64Array; mon: any }[] = [];

async function registerNet(id: string, free: Float64Array) { await broadcast({ type: 'nets', nets: [{ id, sizes: SIZES, params: expand(SIZES, free) }] }); }
async function registerSnap(L: Lin) {
  const id = `L${L.k}g${L.gen}`; const free = L.theta.slice();
  hof.push({ id, k: L.k, gen: L.gen, free }); await registerNet(id, free);
}

function genMatches(L: Lin): MatchSpec[] {
  const rng = random(RUN_SEED * 1000003 + L.gen * 7919 + L.k * 104729);
  const seed = () => TRAIN[0] + Math.floor(rng() * (TRAIN[1] - TRAIN[0]));
  const ms: MatchSpec[] = [];
  for (const p of PRACTICE_NAMES) { const reps = p === 'Dummy' ? 1 : 2; for (let k = 0; k < reps; k++) { const s = seed(), rand = rng() < RAND; ms.push({ opp: 'P:' + p, seed: s, side: 0, group: 0, rand }, { opp: 'P:' + p, seed: s, side: 1, group: 0, rand }); } }
  const opps: string[] = ['cur'];
  const own = hof.filter(h => h.k === L.k); const recent = (own.length ? own : hof).slice(-6);
  for (let k = 0; k < 3; k++) opps.push(recent[Math.floor(rng() * recent.length)].id);
  // 3 from the later half of the shared hall of fame, 2 from anywhere (keeps old styles in the mix)
  for (let k = 0; k < 3; k++) opps.push(hof[Math.floor(hof.length * (0.5 + 0.5 * rng()))].id);
  for (let k = 0; k < 2; k++) opps.push(hof[Math.floor(rng() * hof.length)].id);
  for (const o of opps) { const s = seed(), rand = rng() < RAND; ms.push({ opp: 'H:' + o, seed: s, side: 0, group: 1, rand }, { opp: 'H:' + o, seed: s, side: 1, group: 1, rand }); }
  return ms;
}

async function evalSubject(subject: string, matches: MatchSpec[], chunk = 40) {
  const jobs: Promise<any>[] = [];
  for (let i = 0; i < matches.length; i += chunk) jobs.push(run({ type: 'eval', job: i, subject, matches: matches.slice(i, i + chunk) }));
  const res = await Promise.all(jobs); return res.flatMap(r => r.raw as number[]);
}
const devSeed = (k: number) => DEV[0] + k;
const spread = (n: number) => { const m = Math.min(n, hof.length); return Array.from({ length: m }, (_, i) => hof[Math.floor(i * (hof.length - 1) / Math.max(1, m - 1))].id); };

async function monitor(L: Lin) {
  const id = `L${L.k}c${L.gen}`; const free = L.theta.slice(); await registerNet(id, free);
  const ms: MatchSpec[] = [];
  for (const p of PRACTICE_NAMES) for (let k = 0; k < 12; k++) for (const side of [0, 1] as const) ms.push({ opp: 'P:' + p, seed: devSeed(100000 + (L.gen * 50 + k) % 90000), side, group: 0 });
  const refs = hof.length > 1 ? spread(8) : [];
  refs.forEach((r, k) => { for (let q = 0; q < 3; q++) for (const side of [0, 1] as const) ms.push({ opp: 'H:' + r, seed: devSeed(200000 + (L.gen * 50 + k * 3 + q) % 90000), side, group: 1 }); });
  const raw = await evalSubject(id, ms);
  const per: Record<string, number> = {}; PRACTICE_NAMES.forEach((p, i) => { per[p] = raw.slice(i * 24, i * 24 + 24).reduce((a, b) => a + b, 0) / 24; });
  const r2 = raw.slice(96);
  const practice = Object.values(per).reduce((a, b) => a + b, 0) / 4, pool = r2.length ? r2.reduce((a, b) => a + b, 0) / r2.length : 0;
  const mon = { practice, pool, per };
  checkpoints.push({ id, k: L.k, gen: L.gen, free, mon });
  writeFileSync(OUT + `/ckpt_L${L.k}_${L.gen}.json`, JSON.stringify({ lineage: L.k, gen: L.gen, sizes: SIZES, free: Array.from(free), mon }));
  log(`MON L${L.k} gen ${L.gen} practice ${practice.toFixed(3)} [${PRACTICE_NAMES.map(p => p[0] + ':' + per[p].toFixed(2)).join(' ')}] pool(old snaps) ${pool.toFixed(3)}`);
}

// Score subjects: dev games vs the practice bots + round-robin vs (subjects + reference snapshots).
async function rank(subjects: string[], refs: string[], NP: number, NR: number, tag: string, deadline: number) {
  const poolIds = [...new Set([...subjects, ...refs])];
  const results: { id: string; practice: number; per: Record<string, number>; pool: number; score: number }[] = [];
  for (const id of subjects) {
    if (elapsedMin() > deadline) { log(`${tag} out of time, stopping early`); break; }
    const ms: MatchSpec[] = [];
    for (const p of PRACTICE_NAMES) for (let k = 0; k < NP; k++) for (const side of [0, 1] as const) ms.push({ opp: 'P:' + p, seed: devSeed(k), side, group: 0 });
    for (const o of poolIds) if (o !== id) for (let k = 0; k < NR; k++) for (const side of [0, 1] as const) ms.push({ opp: 'H:' + o, seed: devSeed(1000 + k), side, group: 1 });
    const raw = await evalSubject(id, ms, 60);
    const per: Record<string, number> = {}; PRACTICE_NAMES.forEach((p, i) => { per[p] = raw.slice(i * NP * 2, (i + 1) * NP * 2).reduce((a, b) => a + b, 0) / (NP * 2); });
    const practice = Object.values(per).reduce((a, b) => a + b, 0) / 4;
    const pr = raw.slice(4 * NP * 2); const pool = pr.reduce((a, b) => a + b, 0) / Math.max(1, pr.length);
    const score = 0.4 * practice + 0.6 * pool;
    results.push({ id, practice, per, pool, score });
    log(`${tag} ${id} practice ${practice.toFixed(3)} [${PRACTICE_NAMES.map(p => p[0] + ':' + per[p].toFixed(2)).join(' ')}] pool ${pool.toFixed(3)} score ${score.toFixed(4)}`);
  }
  return results.sort((a, b) => b.score - a.score);
}

async function cull() {
  const alive = lins.filter(l => l.alive); if (alive.length < 2) return;
  const ids: string[] = [];
  for (const L of alive) { const id = `L${L.k}x${L.gen}`; await registerNet(id, L.theta.slice()); ids.push(id); }
  const res = await rank(ids, spread(10), 30, 12, 'CULL', MINUTES - SELECT_MIN);
  if (res.length < alive.length) return;
  const worst = res[res.length - 1]; const k = Number(worst.id.slice(1, worst.id.indexOf('x')));
  lins[k].alive = false;
  log(`CULL dropped lineage L${k} (score ${worst.score.toFixed(4)}); alive: ${lins.filter(l => l.alive).map(l => 'L' + l.k).join(',')}`);
}

async function select() {
  log('SELECTION start');
  const survivors = new Set(lins.filter(l => l.alive).map(l => l.k));
  const mine = checkpoints.filter(c => survivors.has(c.k));
  const lastGen = Math.max(...mine.map(c => c.gen));
  const late = mine.filter(c => c.gen >= lastGen * 0.4);
  const byMon = [...late].sort((a, b) => (b.mon.practice + b.mon.pool) - (a.mon.practice + a.mon.pool));
  const chosen = new Map<string, typeof checkpoints[0]>();
  for (const c of mine.slice(-8)) chosen.set(c.id, c);
  for (const c of byMon) { if (chosen.size >= 20) break; chosen.set(c.id, c); }
  // best monitored checkpoint of each culled lineage also gets a chance (and adds diversity to the pool)
  for (const L of lins.filter(l => !l.alive)) { const best = checkpoints.filter(c => c.k === L.k).sort((a, b) => (b.mon.practice + b.mon.pool) - (a.mon.practice + a.mon.pool))[0]; if (best) chosen.set(best.id, best); }
  const res = await rank([...chosen.keys()], spread(12), 50, 8, 'SEL', MINUTES - 0.7);
  writeFileSync(OUT + '/selection.json', JSON.stringify(res.map(r => ({ ...r, gen: chosen.get(r.id)!.gen, lineage: chosen.get(r.id)!.k })), null, 1));
  if (!res.length) { const c = mine[mine.length - 1]; return { ck: c, r: { id: c.id, practice: c.mon.practice, pool: c.mon.pool, score: 0 } }; }
  return { ck: chosen.get(res[0].id)!, r: res[0] };
}

async function step(L: Lin, eps: Float64Array, grad: Float64Array) {
  L.gen++; const gen = L.gen; const trainEnd = MINUTES - SELECT_MIN;
  const frac = Math.min(1, elapsedMin() / trainEnd);
  const sigma = SIGMA_MIN + (SIGMA0 - SIGMA_MIN) * (1 - frac);
  const lr = LR_MIN + (LR0 - LR_MIN) * 0.5 * (1 + Math.cos(Math.PI * frac));
  const matches = genMatches(L);
  const tg = Date.now();
  await broadcast({ type: 'gen', gen, sizes: SIZES, theta: L.theta, sigma, matches, groupWeights: [0.45, 0.55] });
  const seeds = Array.from({ length: PAIRS }, (_, j) => RUN_SEED * 1e8 + L.k * 1e7 + gen * 1000 + j);
  const jobs: Promise<any>[] = [];
  for (let j = 0; j < PAIRS; j++) for (const sign of [1, -1]) jobs.push(run({ type: 'cand', cand: 2 * j + (sign === 1 ? 0 : 1), noiseSeed: seeds[j], sign }));
  const res = await Promise.all(jobs);
  const fit = new Float64Array(2 * PAIRS); const groupRaw = [0, 0];
  for (const r of res) { fit[r.cand] = r.fitness; groupRaw[0] += r.groupRaw[0]; groupRaw[1] += r.groupRaw[1]; }
  const order = Array.from(fit.keys()).sort((a, b) => fit[a] - fit[b]); const util = new Float64Array(2 * PAIRS);
  order.forEach((idx, rnk) => { util[idx] = rnk / (2 * PAIRS - 1) - 0.5; });
  grad.fill(0);
  for (let j = 0; j < PAIRS; j++) { const w = util[2 * j] - util[2 * j + 1]; if (w === 0) continue; gaussFill(seeds[j], eps); for (let i = 0; i < NF; i++) grad[i] += w * eps[i]; }
  L.adamT++; const b1 = 0.9, b2 = 0.999;
  for (let i = 0; i < NF; i++) {
    const g = grad[i] / (2 * PAIRS * sigma);
    L.m1[i] = b1 * L.m1[i] + (1 - b1) * g; L.m2[i] = b2 * L.m2[i] + (1 - b2) * g * g;
    const mh = L.m1[i] / (1 - b1 ** L.adamT), vh = L.m2[i] / (1 - b2 ** L.adamT);
    L.theta[i] += lr * mh / (Math.sqrt(vh) + 1e-8) - lr * WD * L.theta[i];
  }
  const meanFit = fit.reduce((a, b) => a + b, 0) / fit.length, maxFit = Math.max(...fit);
  const rec = { lin: L.k, gen, t: +elapsedMin().toFixed(3), sec: (Date.now() - tg) / 1000, sigma: +sigma.toFixed(4), lr: +lr.toFixed(4), meanFit: +meanFit.toFixed(4), maxFit: +maxFit.toFixed(4), practiceRaw: +(groupRaw[0] / fit.length).toFixed(3), hofRaw: +(groupRaw[1] / fit.length).toFixed(3), hof: hof.length };
  appendFileSync(GENLOG, JSON.stringify(rec) + '\n');
  if (gen % 10 === 0 || gen <= 2) log(`L${L.k} gen ${gen} ${rec.sec.toFixed(2)}s fit ${rec.meanFit}/${rec.maxFit} practiceRaw ${rec.practiceRaw} hofRaw ${rec.hofRaw} sigma ${rec.sigma} lr ${rec.lr}`);
  if (gen % SNAP_EVERY === 0) await registerSnap(L);
  if (gen % MON_EVERY === 0) await monitor(L);
}

// ---------------- main loop ----------------
async function main() {
  log(`start sizes=${SIZES.join('-')} free=${NF} full=${MLP.count(SIZES)} pairs=${PAIRS} workers=${WORKERS} minutes=${MINUTES} select=${SELECT_MIN} sigma=${SIGMA0} lr=${LR0} seed=${RUN_SEED} rand=${RAND} lineages=${LINEAGES} cull=${CULL.join(',')}`);
  writeFileSync(OUT + '/config.json', JSON.stringify({ SIZES, PAIRS, SIGMA0, SIGMA_MIN, LR0, LR_MIN, WD, SNAP_EVERY, MON_EVERY, RUN_SEED, WORKERS, MINUTES, SELECT_MIN, RAND, LINEAGES, CULL }, null, 1));
  for (const L of lins) await registerSnap(L); // generation-0 (random) snapshots seed the hall of fame
  const trainEnd = MINUTES - SELECT_MIN;
  const eps = new Float64Array(NF), grad = new Float64Array(NF);
  const cullTimes = [...CULL];
  while (elapsedMin() < trainEnd) {
    for (const L of lins) if (L.alive && elapsedMin() < trainEnd) await step(L, eps, grad);
    if (cullTimes.length && elapsedMin() >= cullTimes[0]) { cullTimes.shift(); await cull(); }
  }
  for (const L of lins.filter(l => l.alive)) if (!checkpoints.some(c => c.k === L.k && c.gen === L.gen)) await monitor(L);
  log(`training done: ${lins.map(l => `L${l.k} ${l.gen} gens${l.alive ? '' : ' (culled)'}`).join(', ')}`);
  const { ck, r } = await select();
  const text = JSON.stringify(new MLP(SIZES, expand(SIZES, ck.free)).toJSON());
  writeFileSync(OUT + '/bot.json', text);
  const sha = createHash('sha256').update(text).digest('hex');
  log(`SELECTED ${ck.id} (lineage ${ck.k}, gen ${ck.gen}) practice ${r.practice.toFixed(3)} pool ${r.pool.toFixed(3)} -> ${OUT}/bot.json sha256 ${sha}`);
  writeFileSync(OUT + '/summary.json', JSON.stringify({ generations: lins.map(l => ({ lineage: l.k, gens: l.gen, alive: l.alive })), minutes: elapsedMin(), selected: { ...r, lineage: ck.k, gen: ck.gen }, sha256: sha }, null, 1));
  for (const w of workers) await w.terminate();
  process.exit(0);
}
main().catch(e => { log('FATAL ' + e.stack); process.exit(1); });
