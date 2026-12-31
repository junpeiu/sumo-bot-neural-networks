// Multi-worker ES pool with dynamic chunking (for heterogeneous P+E cores)
// and a shared precomputed Gaussian noise table (zero IPC weight overhead).
import { Worker } from 'node:worker_threads';
import { DenseNet, FastRng, expandSymFlat, symParamCount } from './sim.ts';
import type { ShapingConfig } from './es_worker.ts';

export interface MatchSpec {
  seed: number;
  side: 0 | 1;
  oppId: string;
  weight: number;
}

export interface EvalPairResult {
  noiseIndices: number[];
  fitPos: Float64Array;
  fitNeg: Float64Array;
  meanPts: number;
  totalTicks: number;
  totalGames: number;
}

export interface NetMatchResult {
  jobId: number;
  wins: number;
  draws: number;
  losses: number;
  ticks: number;
}

export class ESWorkerPool {
  readonly sizes: number[];
  readonly symmetric: boolean;
  readonly paramDim: number;
  readonly noiseBuf: SharedArrayBuffer;
  readonly noise: Float32Array;
  readonly workers: Worker[];
  private syncedOppIds = new Set<string>();

  constructor(
    numWorkers: number,
    sizes: number[],
    symmetric: boolean,
    noiseSeed: number,
    noiseSize = 8_000_000,
  ) {
    this.sizes = [...sizes];
    this.symmetric = symmetric;
    this.paramDim = symmetric ? symParamCount(sizes) : new DenseNet(sizes).totalParams;
    this.noiseBuf = new SharedArrayBuffer(noiseSize * 4);
    this.noise = new Float32Array(this.noiseBuf);
    const rng = new FastRng(noiseSeed);
    for (let i = 0; i < noiseSize; i++) this.noise[i] = rng.randn();

    const workerUrl = new URL('./es_worker.ts', import.meta.url);
    this.workers = [];
    for (let i = 0; i < numWorkers; i++) {
      const w = new Worker(workerUrl, {
        workerData: { sizes: this.sizes, symmetric, noiseBuf: this.noiseBuf },
      });
      w.on('error', (err) => {
        console.error(`[ESWorker ${i}] error:`, err);
      });
      this.workers.push(w);
    }
  }

  toDenseNet(theta: Float64Array, out?: DenseNet): DenseNet {
    if (this.symmetric) return expandSymFlat(this.sizes, theta, out);
    const net = out ?? new DenseNet(this.sizes);
    net.loadFlat(theta);
    return net;
  }

  async syncOpponents(opps: { id: string; sizes: number[]; flat: Float64Array }[]): Promise<void> {
    const fresh = opps.filter((o) => !this.syncedOppIds.has(o.id) || o.id === 'self_latest' || o.id === 'main_target');
    if (fresh.length === 0) return;
    await Promise.all(
      this.workers.map(
        (w) =>
          new Promise<void>((resolve) => {
            const onMsg = (m: { type: string }) => {
              if (m.type === 'synced') {
                w.off('message', onMsg);
                resolve();
              }
            };
            w.on('message', onMsg);
            w.postMessage({ type: 'syncOpps', opps: fresh });
          }),
      ),
    );
    for (const o of fresh) if (o.id !== 'self_latest' && o.id !== 'main_target') this.syncedOppIds.add(o.id);
  }

  async evalPairs(
    theta: Float64Array,
    sigma: number,
    noiseIndices: number[],
    matches: MatchSpec[],
    shapingOrMode: 'sparse' | 'mild' | 'bootstrap' | ShapingConfig,
    chunkSize = 4,
  ): Promise<EvalPairResult> {
    const nPairs = noiseIndices.length;
    const fitPos = new Float64Array(nPairs);
    const fitNeg = new Float64Array(nPairs);
    let cursor = 0;
    let totalPts = 0;
    let totalTicks = 0;
    let totalGames = 0;

    await Promise.all(
      this.workers.map(
        (w) =>
          new Promise<void>((resolve) => {
            const dispatch = () => {
              if (cursor >= nPairs) {
                w.off('message', onMsg);
                resolve();
                return;
              }
              const start = cursor;
              const end = Math.min(nPairs, start + chunkSize);
              cursor = end;
              const slice = noiseIndices.slice(start, end);
              const payload: Record<string, unknown> = {
                type: 'eval',
                theta,
                sigma,
                noiseIndices: slice,
                matches,
              };
              if (typeof shapingOrMode === 'string') payload.shapingMode = shapingOrMode;
              else payload.shaping = shapingOrMode;
              w.postMessage(payload);
              pendingStart = start;
            };
            let pendingStart = 0;
            const onMsg = (m: {
              type: string;
              fitPos: Float64Array;
              fitNeg: Float64Array;
              totalPts: number;
              totalTicks: number;
              games: number;
            }) => {
              if (m.type !== 'evalDone') return;
              for (let k = 0; k < m.fitPos.length; k++) {
                fitPos[pendingStart + k] = m.fitPos[k];
                fitNeg[pendingStart + k] = m.fitNeg[k];
              }
              totalPts += m.totalPts;
              totalTicks += m.totalTicks;
              totalGames += m.games;
              dispatch();
            };
            w.on('message', onMsg);
            dispatch();
          }),
      ),
    );

    return {
      noiseIndices,
      fitPos,
      fitNeg,
      meanPts: totalPts / (nPairs * 2),
      totalTicks,
      totalGames,
    };
  }

  async evalNetJobs(
    jobs: {
      jobId: number;
      netA: { id?: string; sizes?: number[]; flat?: Float64Array };
      netB: { id?: string; sizes?: number[]; flat?: Float64Array };
      seeds: number[];
    }[],
    chunkSize = 2,
  ): Promise<NetMatchResult[]> {
    const out: NetMatchResult[] = new Array(jobs.length);
    let cursor = 0;
    await Promise.all(
      this.workers.map(
        (w) =>
          new Promise<void>((resolve) => {
            const dispatch = () => {
              if (cursor >= jobs.length) {
                w.off('message', onMsg);
                resolve();
                return;
              }
              const batch = jobs.slice(cursor, cursor + chunkSize);
              cursor += batch.length;
              w.postMessage({ type: 'evalNets', jobs: batch });
            };
            const onMsg = (m: { type: string; results: NetMatchResult[] }) => {
              if (m.type !== 'evalNetsDone') return;
              for (const r of m.results) out[r.jobId] = r;
              dispatch();
            };
            w.on('message', onMsg);
            dispatch();
          }),
      ),
    );
    return out;
  }

  async close(): Promise<void> {
    await Promise.all(this.workers.map((w) => w.terminate()));
  }
}

export class Adam {
  readonly m: Float64Array;
  readonly v: Float64Array;
  t = 0;
  readonly beta1: number;
  readonly beta2: number;
  readonly eps: number;

  constructor(dim: number, beta1 = 0.9, beta2 = 0.999, eps = 1e-8) {
    this.m = new Float64Array(dim);
    this.v = new Float64Array(dim);
    this.beta1 = beta1;
    this.beta2 = beta2;
    this.eps = eps;
  }

  /** Maximizes objective (adds step along grad). */
  stepAscent(theta: Float64Array, grad: Float64Array, lr: number, weightDecay = 0): void {
    this.t++;
    const b1 = this.beta1;
    const b2 = this.beta2;
    const bc1 = 1 - b1 ** this.t;
    const bc2 = 1 - b2 ** this.t;
    const stepSize = lr * (Math.sqrt(bc2) / bc1);
    const m = this.m;
    const v = this.v;
    const eps = this.eps;
    for (let i = 0; i < theta.length; i++) {
      const g = grad[i];
      const mi = b1 * m[i] + (1 - b1) * g;
      const vi = b2 * v[i] + (1 - b2) * g * g;
      m[i] = mi;
      v[i] = vi;
      if (weightDecay > 0) theta[i] *= 1 - lr * weightDecay;
      theta[i] += stepSize * (mi / (Math.sqrt(vi) + eps));
    }
  }
}
