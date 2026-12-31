// Training driver for the claude-haiku entrant.
//
// Method: evolution strategies (antithetic sampling, centred-rank utilities, Adam ascent)
// on a dense tanh network. Each generation every perturbed candidate plays the four
// POLICIES bots plus two networks sampled from a hall of fame of this entrant's own past
// centre networks, on training-range seeds, from both seats. Matches are run in forked
// worker processes. Checkpoints are scored on development-range seeds, and the final bot
// is picked from the best checkpoints by development score and a round-robin among them.
//
// Usage (from the project root):
//   node --import tsx competitors/claude-haiku/train.ts --minutes 75 --out competitors/claude-haiku/official-run --bot competitors/claude-haiku/bot.json
import { fork, type ChildProcess } from 'node:child_process';
import { appendFileSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { random } from '../../src/simulation.ts';
import { paramCount, toBotJson, type Sizes } from './core.ts';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '..', '..');

function parseArgs(argv: string[]): Record<string, string> {
  const out: Record<string, string> = {};
  for (let i = 0; i < argv.length; i += 2) out[argv[i].replace(/^--/, '')] = argv[i + 1];
  return out;
}
const A = parseArgs(process.argv.slice(2));
const num = (k: string, d: number) => (A[k] !== undefined ? Number(A[k]) : d);

const minutes = num('minutes', 75);
const maxGens = num('maxGens', 1e9);
const N = num('pop', 64); // perturbed candidates per generation (N/2 antithetic pairs), plus one centre
const sigma = num('sigma', 0.05);
const lr = num('lr', 0.02);
const wd = num('wd', 0);
const hidden = (A.hidden ?? '32,32').split(',').map(Number);
const sizes: Sizes = [15, ...hidden, 2];
const W = num('workers', 10);
const seed = num('seed', 1);
const trainSeeds = num('trainSeeds', 4);
const devSeedCount = num('devSeeds', 40);
const devEvery = num('devEvery', 20);
const hofEvery = num('hofEvery', 20);
const outDir = path.resolve(A.out ?? path.join(here, 'official-run'));
const botPath = path.resolve(A.bot ?? path.join(outDir, 'bot.json'));

if (N % 2 !== 0) throw Error('--pop must be even');

// Only the training and development ranges are used here. The final and doNotUse ranges are never read.
const reservation = JSON.parse(readFileSync(path.join(root, 'reservation.json'), 'utf8')) as {
  training: [number, number];
  development: [number, number];
};
const TR = reservation.training;
const DV = reservation.development;

const POLICY_NAMES = ['Charger', 'Circler', 'Guardian', 'Dummy'];
const OPP_LABELS = [...POLICY_NAMES, 'hof-A', 'hof-B'];

mkdirSync(path.join(outDir, 'checkpoints'), { recursive: true });
const logFile = path.join(outDir, 'train.log');
const log = (s: string) => {
  console.log(s);
  appendFileSync(logFile, s + '\n');
};

type Cand = { key: number; theta: number[] };
type Opp = { name: string } | { theta: number[] };
type Match = [number, number, number, number]; // [candidate key, opponent index, seed, candidate seat]
type Out = [number, number]; // [shaped score, outcome for candidate]

const workers: ChildProcess[] = [];
for (let i = 0; i < W; i++) {
  workers.push(
    fork(path.join(here, 'worker.ts'), [], {
      cwd: root,
      execArgv: ['--import', 'tsx'],
      stdio: ['ignore', 'inherit', 'inherit', 'ipc'],
    }),
  );
}

function call(w: ChildProcess, payload: object): Promise<Out[]> {
  return new Promise((resolve, reject) => {
    const onMsg = (m: { res: Out[] }) => {
      w.off('error', onErr);
      resolve(m.res);
    };
    const onErr = (e: Error) => {
      w.off('message', onMsg);
      reject(e);
    };
    w.once('message', onMsg);
    w.once('error', onErr);
    w.send(payload);
  });
}

let totalMatches = 0;
async function runBatch(cands: Cand[], opps: Opp[], matches: Match[]): Promise<Out[]> {
  totalMatches += matches.length;
  const results: Out[] = new Array(matches.length);
  const order = matches.map((_, i) => i).sort((a, b) => matches[a][0] - matches[b][0] || a - b);
  const per = Math.ceil(order.length / workers.length);
  const jobs: Promise<void>[] = [];
  workers.forEach((w, wi) => {
    const idx = order.slice(wi * per, (wi + 1) * per);
    if (!idx.length) return;
    const keys = new Set(idx.map((i) => matches[i][0]));
    const cs = cands.filter((c) => keys.has(c.key));
    jobs.push(
      call(w, { sizes, cands: cs, opps, matches: idx.map((i) => matches[i]) }).then((res) => {
        idx.forEach((gi, k) => {
          results[gi] = res[k];
        });
      }),
    );
  });
  await Promise.all(jobs);
  return results;
}

// Random number streams. Noise, training seeds and hall-of-fame picks each get their own stream.
const erng = random(seed * 1000003 + 7);
const srng = random(seed * 7919 + 13);
const devRng = random(4242);
const devList: number[] = Array.from({ length: devSeedCount }, () => pickSeed(devRng, DV));

function pickSeed(rng: () => number, [a, b]: [number, number]): number {
  return a + Math.floor(rng() * (b - a + 1));
}
function gauss(rng: () => number): number {
  let u = rng();
  while (u <= 1e-12) u = rng();
  const v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

const P = paramCount(sizes);
const theta = new Float64Array(P);
{
  let off = 0;
  for (let l = 0; l + 1 < sizes.length; l++) {
    const nin = sizes[l];
    const nout = sizes[l + 1];
    const gain = l + 2 === sizes.length ? 0.5 : 1; // smaller output layer at start
    const std = gain / Math.sqrt(nin);
    for (let i = 0; i < nin * nout; i++) theta[off + i] = gauss(erng) * std;
    off += nin * nout + nout; // biases start at zero
  }
}

type Summary = {
  overall: number;
  policy: number;
  shaped: number;
  per: { label: string; n: number; w: number; d: number; l: number; outcome: number }[];
};
function summarize(matches: Match[], res: Out[], opps: Opp[], policyCount: number): Summary {
  const per = opps.map((_, o) => ({ label: o < OPP_LABELS.length ? OPP_LABELS[o] : `opp${o}`, n: 0, w: 0, d: 0, l: 0, outcome: 0 }));
  matches.forEach((m, i) => {
    const r = per[m[1]];
    const oc = res[i][1];
    r.n++;
    r.outcome += oc;
    if (oc === 1) r.w++;
    else if (oc === 0.5) r.d++;
    else r.l++;
  });
  per.forEach((r) => (r.outcome = r.n ? r.outcome / r.n : 0));
  const total = matches.length ? res.reduce((s, r) => s + r[1], 0) / matches.length : 0;
  const shaped = matches.length ? res.reduce((s, r) => s + r[0], 0) / matches.length : 0;
  const pol = per.slice(0, policyCount);
  const policy = pol.reduce((s, r) => s + r.outcome, 0) / Math.max(1, pol.length);
  return { overall: total, policy, shaped, per };
}

/** Plays one candidate against opponents on the given seeds, both seats. Returns outcome summary. */
async function evaluate(th: number[], opps: Opp[], seeds: number[], policyCount: number): Promise<Summary> {
  const cands: Cand[] = [{ key: 0, theta: th }];
  const matches: Match[] = [];
  for (let o = 0; o < opps.length; o++) for (const s of seeds) for (const seat of [0, 1]) matches.push([0, o, s, seat]);
  const res = await runBatch(cands, opps, matches);
  return summarize(matches, res, opps, policyCount);
}

const hof: number[][] = [Array.from(theta)];
const checkpoints: { gen: number; devScore: number; polScore: number; devShaped: number; theta: number[] }[] = [];

async function devCheckpoint(gen: number, center: number[]) {
  const opps: Opp[] = [...POLICY_NAMES.map((name) => ({ name })), ...hof.slice(-2).map((t) => ({ theta: t }))];
  const s = await evaluate(center, opps, devList, POLICY_NAMES.length);
  checkpoints.push({ gen, devScore: s.overall, polScore: s.policy, devShaped: s.shaped, theta: center });
  writeFileSync(
    path.join(outDir, 'checkpoints', `gen-${String(gen).padStart(6, '0')}.json`),
    JSON.stringify({ gen, devScore: s.overall, polScore: s.policy, devShaped: s.shaped, sizes, theta: center }),
  );
  log(`  dev gen ${gen}: overall=${s.overall.toFixed(3)} shaped=${s.shaped.toFixed(3)} vsPolicies=${s.policy.toFixed(3)} | ${s.per.map((r) => `${r.label} ${r.w}/${r.d}/${r.l}`).join(' ')}`);
}

const m = new Float64Array(P);
const v = new Float64Array(P);
let adamT = 0;
const K = N / 2;
const start = Date.now();
const deadline = start + minutes * 60_000;
log(`config sizes=${sizes.join('-')} params=${P} pop=${N}(+1 centre) sigma=${sigma} lr=${lr} wd=${wd} workers=${W} trainSeeds=${trainSeeds} devSeeds=${devSeedCount} minutes=${minutes} seed=${seed}`);

let gen = 0;
let lastGenMs = Date.now();
process.on('exit', () => workers.forEach((w) => w.kill()));
{
  for (gen = 0; gen < maxGens && Date.now() < deadline; gen++) {
    const center = Array.from(theta);
    const eps: Float64Array[] = [];
    const cands: Cand[] = [];
    for (let k = 0; k < K; k++) {
      const e = new Float64Array(P);
      for (let i = 0; i < P; i++) e[i] = gauss(erng);
      eps.push(e);
      const plus = new Array<number>(P);
      const minus = new Array<number>(P);
      for (let i = 0; i < P; i++) {
        plus[i] = theta[i] + sigma * e[i];
        minus[i] = theta[i] - sigma * e[i];
      }
      cands.push({ key: 2 * k, theta: plus }, { key: 2 * k + 1, theta: minus });
    }
    cands.push({ key: N, theta: center });

    const pickHof = () => hof[Math.floor(srng() * hof.length)];
    const opps: Opp[] = [...POLICY_NAMES.map((name) => ({ name })), { theta: pickHof() }, { theta: pickHof() }];
    const seeds = Array.from({ length: trainSeeds }, () => pickSeed(srng, TR));
    const matches: Match[] = [];
    for (const c of cands) for (let o = 0; o < opps.length; o++) for (const s of seeds) for (const seat of [0, 1]) matches.push([c.key, o, s, seat]);

    const res = await runBatch(cands, opps, matches);

    const sum = new Float64Array(N + 1);
    const cnt = new Float64Array(N + 1);
    const centreWDL = opps.map(() => ({ w: 0, d: 0, l: 0 }));
    matches.forEach((mm, i) => {
      sum[mm[0]] += res[i][0];
      cnt[mm[0]] += 1;
      if (mm[0] === N) {
        const r = centreWDL[mm[1]];
        if (res[i][1] === 1) r.w++;
        else if (res[i][1] === 0.5) r.d++;
        else r.l++;
      }
    });
    const F = Array.from(sum, (s, i) => s / cnt[i]);

    // Centred-rank utilities over the N perturbations.
    const order = Array.from({ length: N }, (_, i) => i).sort((a, b) => F[a] - F[b]);
    const util = new Float64Array(N);
    order.forEach((c, r) => (util[c] = r / (N - 1) - 0.5));
    const g = new Float64Array(P);
    for (let k = 0; k < K; k++) {
      const w = util[2 * k] - util[2 * k + 1];
      const e = eps[k];
      for (let i = 0; i < P; i++) g[i] += w * e[i];
    }
    adamT++;
    const b1 = 0.9;
    const b2 = 0.999;
    for (let i = 0; i < P; i++) {
      const gi = g[i] / (N * sigma) - wd * theta[i];
      m[i] = b1 * m[i] + (1 - b1) * gi;
      v[i] = b2 * v[i] + (1 - b2) * gi * gi;
      const mh = m[i] / (1 - b1 ** adamT);
      const vh = v[i] / (1 - b2 ** adamT);
      theta[i] += (lr * mh) / (Math.sqrt(vh) + 1e-8);
    }

    let popMean = 0;
    let popMax = -Infinity;
    for (let i = 0; i < N; i++) {
      popMean += F[i];
      if (F[i] > popMax) popMax = F[i];
    }
    popMean /= N;
    const elapsed = (Date.now() - start) / 60000;
    const wdl = centreWDL.map((r, o) => `${OPP_LABELS[o]} ${r.w}/${r.d}/${r.l}`).join(' ');
    const genSec = (Date.now() - lastGenMs) / 1000;
    lastGenMs = Date.now();
    log(`gen ${gen} t=${elapsed.toFixed(2)}min dt=${genSec.toFixed(1)}s centre=${F[N].toFixed(3)} popMean=${popMean.toFixed(3)} popMax=${popMax.toFixed(3)} hof=${hof.length} | centre W/D/L ${wdl}`);

    if (gen > 0 && gen % hofEvery === 0) hof.push(center);
    if (gen % devEvery === 0) await devCheckpoint(gen, center);
  }
  // Final checkpoint at the stopping point, from the current centre.
  await devCheckpoint(gen, Array.from(theta));
}

const trainingMinutes = (Date.now() - start) / 60000;
log(`training stopped after ${gen} generations, ${trainingMinutes.toFixed(2)} min, ${totalMatches} matches`);

// Selection: top checkpoints by development score, then a round-robin among them on development seeds.
const top = [...checkpoints].sort((a, b) => b.devScore + 1e-3 * b.devShaped - (a.devScore + 1e-3 * a.devShaped)).slice(0, 6);
const rrMatches: Match[] = [];
const rrCands: Cand[] = top.map((c, i) => ({ key: i, theta: c.theta }));
const rrOpps: Opp[] = top.map((c) => ({ theta: c.theta }));
for (let i = 0; i < top.length; i++)
  for (let j = 0; j < top.length; j++)
    if (i !== j) for (const s of devList) for (const seat of [0, 1]) rrMatches.push([i, j, s, seat]);
const rrRes = await runBatch(rrCands, rrOpps, rrMatches);
const rrOutcome = top.map(() => 0);
const rrShaped = top.map(() => 0);
const rrCount = top.map(() => 0);
rrMatches.forEach((mm, i) => {
  rrOutcome[mm[0]] += rrRes[i][1];
  rrShaped[mm[0]] += rrRes[i][0];
  rrCount[mm[0]] += 1;
});
const selection = top.map((c, i) => {
  const rr = rrOutcome[i] / rrCount[i];
  const rrS = rrShaped[i] / rrCount[i];
  // Outcome decides; the shaped score only breaks ties (weight 1e-3).
  const combined = 0.5 * c.devScore + 0.5 * rr;
  const tieBreak = 0.5 * c.devShaped + 0.5 * rrS;
  return { gen: c.gen, devScore: c.devScore, polScore: c.polScore, roundRobin: rr, combined, tieBreak, key: combined + 1e-3 * tieBreak };
});
selection.sort((a, b) => b.key - a.key);
const chosen = top.find((c) => c.gen === selection[0].gen)!;
writeFileSync(botPath, JSON.stringify(toBotJson(chosen.theta, sizes)));
writeFileSync(
  path.join(outDir, 'selection.json'),
  JSON.stringify({ chosenGen: chosen.gen, table: selection, checkpointsEvaluated: checkpoints.length }, null, 2),
);
writeFileSync(
  path.join(outDir, 'run-summary.json'),
  JSON.stringify(
    {
      sizes,
      params: P,
      generations: gen,
      trainingMinutes,
      totalMatches,
      workers: W,
      pop: N,
      sigma,
      lr,
      wd,
      trainSeeds,
      devSeeds: devSeedCount,
      chosenGen: chosen.gen,
      selection,
      botPath,
    },
    null,
    2,
  ),
);
log(`selected checkpoint gen ${chosen.gen}: dev=${selection[0].devScore.toFixed(3)} roundRobin=${selection[0].roundRobin.toFixed(3)} -> ${botPath}`);

workers.forEach((w) => w.kill());
