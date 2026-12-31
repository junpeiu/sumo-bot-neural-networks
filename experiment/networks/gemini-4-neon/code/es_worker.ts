// Worker thread for OpenAI-ES: evaluates (theta + sigma*eps, theta - sigma*eps)
// using a shared Gaussian noise table and Common Random Numbers (CRN).
import { parentPort, workerData } from 'node:worker_threads';
import {
  BUILTIN_POLICIES,
  type BuiltinName,
  DenseNet,
  type FastPolicy,
  FastSim,
  expandSymFlat,
} from './sim.ts';

interface InitData {
  sizes: number[];
  symmetric: boolean;
  noiseBuf: SharedArrayBuffer;
}

const init = workerData as InitData;
const sizes = init.sizes;
const symmetric = init.symmetric;
const noise = new Float32Array(init.noiseBuf);
const noiseLen = noise.length;

const sim = new FastSim();
const netPos = new DenseNet(sizes);
const netNeg = new DenseNet(sizes);
const paramDim = symmetric
  ? sizes.slice(1).reduce((acc, out, l) => acc + (out >> 1) * sizes[l] + (out >> 1), 0)
  : netPos.totalParams;
const flatPos = new Float64Array(paramDim);
const flatNeg = new Float64Array(paramDim);

const oppCache = new Map<string, DenseNet>();
const matchRes: { winner: number; ticks: number; r0: number; r1: number; radius: number; reason: number; maxOut0?: number; maxOut1?: number } = { winner: -1, ticks: 0, r0: 0, r1: 0, radius: 0, reason: 0 };

function loadIntoNet(flat: Float64Array, net: DenseNet): void {
  if (symmetric) expandSymFlat(sizes, flat, net);
  else net.loadFlat(flat);
}

function getOpponent(id: string): FastPolicy {
  if (id in BUILTIN_POLICIES) return BUILTIN_POLICIES[id as BuiltinName];
  const n = oppCache.get(id);
  if (!n) throw new Error(`Unknown opponent ${id}`);
  return n;
}

interface MatchSpec {
  seed: number;
  side: 0 | 1; // which side candidate plays
  oppId: string;
  weight: number;
}

export interface ShapingConfig {
  mode?: 'sparse' | 'mild' | 'bootstrap';
  winSpeed: number;
  lossSpeed: number;
  lossOppOut: number;
  lossMargin: number;
  drawBase: number;
  drawOppOut: number;
  drawMaxOppOut: number;
  drawMargin: number;
}

interface EvalMsg {
  type: 'eval';
  theta: Float64Array;
  sigma: number;
  noiseIndices: number[]; // one per antithetic pair
  matches: MatchSpec[];
  shapingMode?: 'sparse' | 'mild' | 'bootstrap';
  shaping?: ShapingConfig;
}

interface SyncOppsMsg {
  type: 'syncOpps';
  opps: { id: string; sizes: number[]; flat: Float64Array }[];
}

interface EvalNetsMsg {
  type: 'evalNets';
  jobs: { jobId: number; netA: { id?: string; sizes?: number[]; flat?: Float64Array }; netB: { id?: string; sizes?: number[]; flat?: Float64Array }; seeds: number[] }[];
}

function resolveShaping(mode?: 'sparse' | 'mild' | 'bootstrap', custom?: ShapingConfig): ShapingConfig {
  if (custom) return custom;
  if (mode === 'sparse') {
    return { winSpeed: 0.008, lossSpeed: 0.008, lossOppOut: 0, lossMargin: 0, drawBase: 0.5, drawOppOut: 0.01, drawMaxOppOut: 0, drawMargin: 0.01 };
  }
  if (mode === 'bootstrap') {
    return { winSpeed: 0.20, lossSpeed: 0.08, lossOppOut: 0.08, lossMargin: 0.06, drawBase: 0.30, drawOppOut: 0.28, drawMaxOppOut: 0.16, drawMargin: 0.10 };
  }
  return { winSpeed: 0.10, lossSpeed: 0.04, lossOppOut: 0.06, lossMargin: 0.04, drawBase: 0.35, drawOppOut: 0.26, drawMaxOppOut: 0.14, drawMargin: 0.08 };
}

function scoreMatch(
  side: 0 | 1,
  res: typeof matchRes,
  sc: ShapingConfig,
): number {
  const myR = side === 0 ? res.r0 : res.r1;
  const oppR = side === 0 ? res.r1 : res.r0;
  const rad = res.radius > 1e-6 ? res.radius : 1;
  const margin = Math.max(-1, Math.min(1, (oppR - myR) / rad));
  const oppOut = Math.max(0, Math.min(1, oppR / rad));
  const maxOppOut = Math.max(0, Math.min(1, (side === 0 ? res.maxOut1 : res.maxOut0) ?? oppOut));
  const speed = 1 - res.ticks / 2700;

  if (res.winner === side) {
    return 1.0 + sc.winSpeed * speed;
  }
  if (res.winner === (1 - side)) {
    return 0.0 - sc.lossSpeed * speed + sc.lossOppOut * oppOut + sc.lossMargin * margin;
  }
  return sc.drawBase + sc.drawOppOut * oppOut + sc.drawMaxOppOut * maxOppOut + sc.drawMargin * margin;
}

function evalCandidate(net: DenseNet, matches: MatchSpec[], sc: ShapingConfig): { fit: number; pts: number; ticks: number } {
  let fit = 0;
  let pts = 0;
  let ticks = 0;
  let wSum = 0;
  for (let m = 0; m < matches.length; m++) {
    const spec = matches[m];
    const opp = getOpponent(spec.oppId);
    if (spec.side === 0) sim.runMatch(spec.seed, net, opp, matchRes);
    else sim.runMatch(spec.seed, opp, net, matchRes);
    fit += spec.weight * scoreMatch(spec.side, matchRes, sc);
    pts += matchRes.winner === spec.side ? 1 : matchRes.winner === -1 ? 0.5 : 0;
    ticks += matchRes.ticks;
    wSum += spec.weight;
  }
  return { fit: fit / wSum, pts: pts / matches.length, ticks };
}

parentPort!.on('message', (msg: EvalMsg | SyncOppsMsg | EvalNetsMsg) => {
  if (msg.type === 'syncOpps') {
    for (const o of msg.opps) {
      let net = oppCache.get(o.id);
      if (!net || net.totalParams !== o.flat.length) {
        net = DenseNet.fromFlat(o.sizes, o.flat);
        oppCache.set(o.id, net);
      } else {
        net.loadFlat(o.flat);
      }
    }
    parentPort!.postMessage({ type: 'synced' });
    return;
  }

  if (msg.type === 'evalNets') {
    const results = [];
    for (const job of msg.jobs) {
      const a: FastPolicy = job.netA.id
        ? getOpponent(job.netA.id)
        : DenseNet.fromFlat(job.netA.sizes!, job.netA.flat!);
      const b: FastPolicy = job.netB.id
        ? getOpponent(job.netB.id)
        : DenseNet.fromFlat(job.netB.sizes!, job.netB.flat!);
      let wins = 0, draws = 0, losses = 0, ticks = 0;
      for (const seed of job.seeds) {
        sim.runMatch(seed, a, b, matchRes);
        if (matchRes.winner === 0) wins++;
        else if (matchRes.winner === 1) losses++;
        else draws++;
        ticks += matchRes.ticks;

        sim.runMatch(seed, b, a, matchRes);
        if (matchRes.winner === 1) wins++;
        else if (matchRes.winner === 0) losses++;
        else draws++;
        ticks += matchRes.ticks;
      }
      results.push({ jobId: job.jobId, wins, draws, losses, ticks });
    }
    parentPort!.postMessage({ type: 'evalNetsDone', results });
    return;
  }

  if (msg.type === 'eval') {
    const { theta, sigma, noiseIndices, matches, shapingMode, shaping } = msg;
    const sc = resolveShaping(shapingMode, shaping);
    const nPairs = noiseIndices.length;
    const fitPos = new Float64Array(nPairs);
    const fitNeg = new Float64Array(nPairs);
    let totalPts = 0;
    let totalTicks = 0;

    for (let k = 0; k < nPairs; k++) {
      let idx = noiseIndices[k];
      if (idx + paramDim <= noiseLen) {
        for (let i = 0; i < paramDim; i++) {
          const d = sigma * noise[idx + i];
          flatPos[i] = theta[i] + d;
          flatNeg[i] = theta[i] - d;
        }
      } else {
        for (let i = 0; i < paramDim; i++) {
          const d = sigma * noise[(idx + i) % noiseLen];
          flatPos[i] = theta[i] + d;
          flatNeg[i] = theta[i] - d;
        }
      }
      loadIntoNet(flatPos, netPos);
      loadIntoNet(flatNeg, netNeg);
      const rp = evalCandidate(netPos, matches, sc);
      const rn = evalCandidate(netNeg, matches, sc);
      fitPos[k] = rp.fit;
      fitNeg[k] = rn.fit;
      totalPts += rp.pts + rn.pts;
      totalTicks += rp.ticks + rn.ticks;
    }

    parentPort!.postMessage(
      {
        type: 'evalDone',
        noiseIndices,
        fitPos,
        fitNeg,
        totalPts,
        totalTicks,
        games: nPairs * 2 * matches.length,
      },
      [fitPos.buffer, fitNeg.buffer],
    );
  }
});
