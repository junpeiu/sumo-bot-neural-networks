/**
 * Official training run: multi-species evolution strategies (OpenAI-ES, antithetic, centred ranks, Adam)
 * with league self-play. Starts from random weights, stops itself, then picks the final network on the
 * development seeds. Run:  caffeinate -is npx tsx competitors/claude-sonnet-5.5/train.ts --out <dir> [--minutes 90 --train-minutes 80 --workers 10]
 */
import { Worker } from 'node:worker_threads';
import { writeFileSync, mkdirSync, appendFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { random } from '../../src/simulation.ts';
import { initParams, noiseVec, toBotJson, PRACTICE, type MatchResult } from './engine.ts';

const arg = (k: string, d: string) => { const i = process.argv.indexOf('--' + k); return i >= 0 ? process.argv[i + 1] : d; };
const OUT = arg('out', new URL('./run', import.meta.url).pathname);
const WORKERS = +arg('workers', '10');
const TRAIN_MIN = +arg('train-minutes', '80');
const HARD_MIN = +arg('minutes', '90');
const SEED = +arg('seed', '1');
const START = Date.now();
mkdirSync(OUT + '/checkpoints', { recursive: true });
const LOG = OUT + '/train.log';
const log = (s: string) => { const line = `[${((Date.now() - START) / 60000).toFixed(2)}m] ${s}`; console.log(line); appendFileSync(LOG, line + '\n'); };
const elapsedMin = () => (Date.now() - START) / 60000;

// ---------------------------------------------------------------- worker pool
class Pool {
  slots: { w: Worker; resolve?: (v: any) => void; reject?: (e: any) => void }[] = [];
  constructor(n: number) {
    for (let i = 0; i < n; i++) {
      const slot: any = { w: new Worker(new URL('./worker.ts', import.meta.url)) };
      slot.w.on('message', (m: any) => { const r = slot.resolve; slot.resolve = undefined; r?.(m); });
      slot.w.on('error', (e: any) => { console.error('worker error', e); slot.reject?.(e); });
      this.slots.push(slot);
    }
  }
  call(slot: any, msg: any): Promise<any> { return new Promise((res, rej) => { slot.resolve = res; slot.reject = rej; slot.w.postMessage(msg); }); }
  broadcast(msg: any) { return Promise.all(this.slots.map(s => this.call(s, msg))); }
  async run(jobs: any[]): Promise<any[]> {
    const results = new Array(jobs.length); let next = 0;
    await Promise.all(this.slots.map(async s => { while (next < jobs.length) { const i = next++; results[i] = await this.call(s, jobs[i]); } }));
    return results;
  }
  close() { for (const s of this.slots) s.w.terminate(); }
}

type Spec = { kind: 'net'; sizes: number[]; params: Float64Array } | { kind: 'bot'; name: string };
async function runMatches(pool: Pool, agents: Spec[], list: number[][], chunk = 120) {
  await pool.broadcast({ type: 'agents', agents });
  const jobs = []; for (let i = 0; i < list.length; i += chunk) jobs.push({ type: 'matches', list: list.slice(i, i + chunk) });
  const res = await pool.run(jobs);
  const out: MatchResult[] = [];
  for (const r of res) for (let i = 0; i < r.out.length; i += 3) out.push({ winner: r.out[i] as -1 | 0 | 1, ticks: r.out[i + 1], adv: r.out[i + 2] });
  return out;
}

// ---------------------------------------------------------------- species
type Species = {
  name: string; sizes: number[]; theta: Float64Array; m: Float64Array; v: Float64Array; t: number;
  sigma: number; lr: number; pairs: number; gens: number; hof: { gen: number; theta: Float64Array }[];
};
const CONFIG = [
  { name: 'A', sizes: [15, 48, 32, 2], sigma: 0.05, lr: 0.02, pairs: 48 },
  { name: 'B', sizes: [15, 32, 32, 2], sigma: 0.06, lr: 0.02, pairs: 48 },
  { name: 'C', sizes: [15, 24, 24, 2], sigma: 0.07, lr: 0.02, pairs: 48 },
];
const species: Species[] = CONFIG.map((c, i) => {
  const theta = initParams(c.sizes, 1000 * SEED + 77 * i + 5);
  return { ...c, theta, m: new Float64Array(theta.length), v: new Float64Array(theta.length), t: 0, gens: 0, hof: [] };
});
const HOF_EVERY = 8, HOF_CAP = 48, BENCH_EVERY = 6;
const rng = random(424242 + SEED);
const trainSeed = () => 720000000 + Math.floor(rng() * 10_000_000);
const devSeed = (i: number, base = 0) => 2420000000 + base + i;
const netSpec = (sp: Species, theta: Float64Array): Spec => ({ kind: 'net', sizes: sp.sizes, params: Float64Array.from(theta) });

function pickHof(sp: Species): Float64Array {
  if (!sp.hof.length) return sp.theta;
  const u = rng(); return sp.hof[sp.hof.length - 1 - Math.floor(sp.hof.length * u * u)].theta;
}
function buildOpponents(sp: Species): Spec[] {
  const specs: Spec[] = [];
  for (let i = 0; i < 2; i++) { const u = rng(); specs.push({ kind: 'bot', name: u < 0.1 ? 'Dummy' : u < 0.4 ? 'Charger' : u < 0.7 ? 'Circler' : 'Guardian' }); }
  specs.push(netSpec(sp, sp.theta));
  specs.push(netSpec(sp, pickHof(sp)), netSpec(sp, pickHof(sp)));
  const others = species.filter(o => o !== sp);
  for (let i = 0; i < 3; i++) {
    const o = others[Math.floor(rng() * others.length)];
    specs.push(netSpec(o, rng() < 0.5 ? o.theta : pickHof(o)));
  }
  return specs;
}

async function esStep(pool: Pool, sp: Species) {
  const d = sp.theta.length, P = sp.pairs, opps = buildOpponents(sp);
  const seeds = opps.map(() => trainSeed()), noiseBase = Math.floor(rng() * 2 ** 31);
  await pool.broadcast({ type: 'setup', sizes: sp.sizes, theta: sp.theta, sigma: sp.sigma, noiseBase, opps, seeds, drawW: 0.35, speedW: 0.3 });
  const jobs = []; for (let p = 0; p < P; p += 2) jobs.push({ type: 'es', pairs: [p, p + 1].filter(x => x < P) });
  const res = await pool.run(jobs);
  const F = new Float64Array(2 * P);
  for (const r of res) r.pairs.forEach((p: number, i: number) => { F[2 * p] = r.fp[i]; F[2 * p + 1] = r.fm[i]; });
  // centred ranks
  const order = Array.from(F.keys()).sort((a, b) => F[a] - F[b]), u = new Float64Array(F.length);
  order.forEach((idx, rank) => { u[idx] = rank / (F.length - 1) - 0.5; });
  const grad = new Float64Array(d), eps = new Float64Array(d);
  for (let p = 0; p < P; p++) {
    const w = u[2 * p] - u[2 * p + 1]; noiseVec(noiseBase, p, eps);
    for (let i = 0; i < d; i++) grad[i] += w * eps[i];
  }
  const b1 = 0.9, b2 = 0.999; sp.t++;
  for (let i = 0; i < d; i++) {
    const g = grad[i] / (F.length * sp.sigma);
    sp.m[i] = b1 * sp.m[i] + (1 - b1) * g; sp.v[i] = b2 * sp.v[i] + (1 - b2) * g * g;
    sp.theta[i] += sp.lr * (sp.m[i] / (1 - b1 ** sp.t)) / (Math.sqrt(sp.v[i] / (1 - b2 ** sp.t)) + 1e-8);
  }
  sp.gens++;
  let mean = 0, max = -9; for (const f of F) { mean += f / F.length; max = Math.max(max, f); }
  return { mean, max };
}

const record = (sp: Species) => {
  sp.hof.push({ gen: sp.gens, theta: Float64Array.from(sp.theta) });
  writeFileSync(`${OUT}/checkpoints/${sp.name}_${String(sp.gens).padStart(5, '0')}.bin`, Buffer.from(sp.theta.buffer.slice(0)));
  if (sp.hof.length > HOF_CAP) { // thin the oldest half
    const keep = sp.hof.length - 16, thinned = sp.hof.slice(0, keep).filter((_, i) => i % 2 === 0);
    sp.hof = [...thinned, ...sp.hof.slice(keep)];
  }
};

async function bench(pool: Pool, sp: Species, nSeeds = 12) {
  const others = species.filter(o => o !== sp);
  const agents: Spec[] = [netSpec(sp, sp.theta), ...PRACTICE.map(name => ({ kind: 'bot', name }) as Spec), ...others.map(o => netSpec(o, o.theta))];
  const list: number[][] = [];
  for (let o = 1; o < agents.length; o++) for (let i = 0; i < nSeeds; i++) { list.push([0, o, devSeed(i)]); list.push([o, 0, devSeed(i)]); }
  const res = await runMatches(pool, agents, list, 40);
  const parts: string[] = []; let k = 0;
  for (let o = 1; o < agents.length; o++) {
    let w = 0, dr = 0, l = 0;
    for (let i = 0; i < nSeeds; i++) {
      const a = res[k++], b = res[k++];
      for (const [r, side] of [[a, 1], [b, -1]] as [MatchResult, 1 | -1][]) { if (r.winner === -1) dr++; else if ((r.winner === 0) === (side === 1)) w++; else l++; }
    }
    parts.push(`${o <= 4 ? PRACTICE[o - 1] : others[o - 5].name}:${w}/${dr}/${l}`);
  }
  return parts.join(' ');
}

// ---------------------------------------------------------------- final selection (development seeds only)
async function selectFinal(pool: Pool) {
  type Cand = { label: string; sizes: number[]; theta: Float64Array };
  const cands: Cand[] = [];
  for (const sp of species) {
    const pick = new Set<number>();
    for (let i = Math.max(0, sp.hof.length - 8); i < sp.hof.length; i++) pick.add(i);
    for (let i = 0; i < sp.hof.length - 8; i += Math.max(1, Math.floor((sp.hof.length - 8) / 6))) pick.add(i);
    for (const i of [...pick].sort((a, b) => a - b)) cands.push({ label: `${sp.name}@${sp.hof[i].gen}`, sizes: sp.sizes, theta: sp.hof[i].theta });
    cands.push({ label: `${sp.name}@${sp.gens}cur`, sizes: sp.sizes, theta: sp.theta });
  }
  log(`selection: ${cands.length} candidates`);
  const evaluate = async (pool_: Cand[], field: Cand[], seeds: number[], practiceSeeds: number[]) => {
    const agents: Spec[] = [...pool_, ...field].map(c => ({ kind: 'net', sizes: c.sizes, params: c.theta }) as Spec);
    PRACTICE.forEach(name => agents.push({ kind: 'bot', name }));
    const nP = pool_.length, nF = field.length, pr0 = nP + nF;
    const list: number[][] = [], meta: [number, number, 1 | -1][] = [];
    for (let i = 0; i < nP; i++) {
      for (let j = 0; j < nF; j++) {
        if (pool_[i] === field[j]) continue;
        for (const s of seeds) { list.push([i, nP + j, s]); meta.push([i, 1000 + j, 1]); list.push([nP + j, i, s]); meta.push([i, 1000 + j, -1]); }
      }
      for (let b = 0; b < 4; b++) for (const s of practiceSeeds) { list.push([i, pr0 + b, s]); meta.push([i, b, 1]); list.push([pr0 + b, i, s]); meta.push([i, b, -1]); }
    }
    const res = await runMatches(pool, agents, list, 150);
    const vsField = new Float64Array(nP), nField = new Float64Array(nP), vsPr = Array.from({ length: nP }, () => [0, 0, 0, 0]), nPr = Array.from({ length: nP }, () => [0, 0, 0, 0]);
    res.forEach((r, k) => {
      const [i, tag, side] = meta[k]; const pts = r.winner === -1 ? 0.5 : (r.winner === 0) === (side === 1) ? 1 : 0;
      if (tag >= 1000) { vsField[i] += pts; nField[i]++; } else { vsPr[i][tag] += pts; nPr[i][tag]++; }
    });
    return pool_.map((c, i) => {
      const a = nField[i] ? vsField[i] / nField[i] : 0.5, pb = vsPr[i].map((v, b) => v / nPr[i][b]);
      const bMean = pb.reduce((x, y) => x + y, 0) / 4, bMin = Math.min(...pb);
      return { c, a, pb, score: 0.55 * a + 0.30 * bMean + 0.15 * bMin };
    });
  };
  const s1 = await evaluate(cands, cands, Array.from({ length: 6 }, (_, i) => devSeed(i, 1000)), Array.from({ length: 12 }, (_, i) => devSeed(i, 1100)));
  s1.sort((x, y) => y.score - x.score);
  for (const r of s1.slice(0, 12)) log(`  stage1 ${r.c.label} score ${r.score.toFixed(3)} field ${r.a.toFixed(3)} practice ${r.pb.map(v => v.toFixed(2)).join('/')}`);
  const top = s1.slice(0, 6).map(r => r.c), field = s1.slice(0, 14).map(r => r.c);
  const s2 = await evaluate(top, field, Array.from({ length: 24 }, (_, i) => devSeed(i, 5000)), Array.from({ length: 40 }, (_, i) => devSeed(i, 5100)));
  s2.sort((x, y) => y.score - x.score);
  for (const r of s2) log(`  stage2 ${r.c.label} score ${r.score.toFixed(3)} field ${r.a.toFixed(3)} practice ${r.pb.map(v => v.toFixed(2)).join('/')}`);
  return s2[0].c;
}

// ---------------------------------------------------------------- main
async function main() {
  log(`start: out=${OUT} workers=${WORKERS} train-minutes=${TRAIN_MIN} hard-minutes=${HARD_MIN} seed=${SEED}`);
  log('species: ' + species.map(s => `${s.name}:${s.sizes.join('-')} d=${s.theta.length} sigma=${s.sigma} lr=${s.lr} pairs=${s.pairs}`).join(' | '));
  const pool = new Pool(WORKERS);
  let iter = 0;
  while (elapsedMin() < TRAIN_MIN) {
    const sp = species[iter % species.length], t0 = Date.now();
    const { mean, max } = await esStep(pool, sp);
    if (sp.gens % HOF_EVERY === 0) record(sp);
    let extra = '';
    if (sp.gens % BENCH_EVERY === 0) extra = ' | dev W/D/L ' + await bench(pool, sp);
    log(`iter ${iter} ${sp.name} gen ${sp.gens} fit mean ${mean.toFixed(3)} max ${max.toFixed(3)} (${((Date.now() - t0) / 1000).toFixed(2)}s)${extra}`);
    iter++;
  }
  log('training finished; selecting final network on development seeds');
  const best = await selectFinal(pool);
  const bot = toBotJson(best.sizes, best.theta);
  writeFileSync(`${OUT}/bot.json`, JSON.stringify(bot));
  const sha = createHash('sha256').update(JSON.stringify(bot)).digest('hex');
  writeFileSync(`${OUT}/selected.json`, JSON.stringify({ label: best.label, sizes: best.sizes, sha256_of_serialised_json: sha, trainingMinutes: +elapsedMin().toFixed(2), iterations: iter }, null, 1));
  log(`selected ${best.label} (${best.sizes.join('-')}) -> ${OUT}/bot.json sha256 ${sha}; total ${elapsedMin().toFixed(2)} min; iterations ${iter}`);
  pool.close();
  if (elapsedMin() > HARD_MIN) log('WARNING: exceeded hard limit');
  process.exit(0);
}
main().catch(e => { console.error(e); process.exit(1); });
