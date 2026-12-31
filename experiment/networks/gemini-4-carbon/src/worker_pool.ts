import { Worker } from 'node:worker_threads';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import type {
  WorkerRequest,
  WorkerResponse,
  RolloutRequest,
  RolloutResponse,
  SetPpoShardRequest,
  PpoGradRequest,
  PpoGradResponse,
  EvalMatchesRequest,
  EvalMatchesResponse,
  EvalFitnessRequest,
  EvalFitnessResponse,
  CandidateFitnessSummary,
  HofSyncEntry,
} from './protocol.ts';

const __dirname = dirname(fileURLToPath(import.meta.url));
const WORKER_SCRIPT = resolve(__dirname, './worker.ts');

export class WorkerPool {
  readonly numWorkers: number;
  private readonly workers: Worker[] = [];
  private readonly syncedHofIds = new Set<string>();
  private readonly pendingHofQueue: HofSyncEntry[] = [];

  constructor(numWorkers = 10) {
    if (numWorkers < 1 || numWorkers > 10) {
      throw new Error(`Rule 4 compliance: numWorkers must be between 1 and 10, got ${numWorkers}`);
    }
    this.numWorkers = numWorkers;
    for (let i = 0; i < numWorkers; i++) {
      const worker = new Worker(WORKER_SCRIPT, {
        execArgv: process.execArgv,
      });
      this.workers.push(worker);
    }
  }

  registerHofEntry(entry: HofSyncEntry): void {
    if (this.syncedHofIds.has(entry.hofId)) return;
    this.syncedHofIds.add(entry.hofId);
    this.pendingHofQueue.push(entry);
  }

  private flushPendingHof(): HofSyncEntry[] {
    if (this.pendingHofQueue.length === 0) return [];
    const out = [...this.pendingHofQueue];
    this.pendingHofQueue.length = 0;
    return out;
  }

  private sendToWorker<T extends WorkerResponse>(workerIdx: number, req: WorkerRequest): Promise<T> {
    const worker = this.workers[workerIdx];
    return new Promise<T>((resolvePromise, rejectPromise) => {
      const onMsg = (msg: T) => {
        cleanup();
        resolvePromise(msg);
      };
      const onErr = (err: Error) => {
        cleanup();
        rejectPromise(err);
      };
      const cleanup = () => {
        worker.off('message', onMsg);
        worker.off('error', onErr);
      };
      worker.on('message', onMsg);
      worker.on('error', onErr);
      worker.postMessage(req);
    });
  }

  async runRollouts(
    perWorkerMatches: RolloutRequest['matches'][],
    agents: RolloutRequest['agents'],
    gamma: number,
    gaeLambda: number,
  ): Promise<RolloutResponse[]> {
    const newHof = this.flushPendingHof();
    return Promise.all(
      this.workers.map((_, w) =>
        this.sendToWorker<RolloutResponse>(w, {
          type: 'rollout',
          agents,
          newHofEntries: newHof,
          matches: perWorkerMatches[w] ?? [],
          gamma,
          gaeLambda,
        }),
      ),
    );
  }

  async setPpoShards(shards: SetPpoShardRequest[]): Promise<void> {
    await Promise.all(this.workers.map((_, w) => this.sendToWorker(w, shards[w])));
  }

  async computePpoGrads(reqs: PpoGradRequest[]): Promise<PpoGradResponse[]> {
    return Promise.all(this.workers.map((_, w) => this.sendToWorker<PpoGradResponse>(w, reqs[w])));
  }

  async evalMatchesParallel(
    candidateSizes: number[],
    candidates: Float64Array[],
    tasks: EvalMatchesRequest['tasks'],
    customOpponents?: EvalMatchesRequest['customOpponents'],
  ): Promise<EvalMatchesResponse['results']> {
    const newHof = this.flushPendingHof();
    const perWorkerTasks: EvalMatchesRequest['tasks'][] = Array.from({ length: this.numWorkers }, () => []);
    for (let i = 0; i < tasks.length; i++) {
      perWorkerTasks[i % this.numWorkers].push(tasks[i]);
    }
    const responses = await Promise.all(
      this.workers.map((_, w) =>
        this.sendToWorker<EvalMatchesResponse>(w, {
          type: 'evalMatches',
          candidateSizes,
          candidates,
          newHofEntries: newHof,
          customOpponents,
          tasks: perWorkerTasks[w],
        }),
      ),
    );
    return responses.flatMap((r) => r.results);
  }

  async evalFitnessParallel(
    candidateSizes: number[],
    candidates: Float64Array[],
    species: 0 | 1 | 2,
    matchups: EvalFitnessRequest['matchups'],
    customOpponents?: EvalFitnessRequest['customOpponents'],
  ): Promise<CandidateFitnessSummary[]> {
    const newHof = this.flushPendingHof();
    const N = candidates.length;
    const W = this.numWorkers;
    const responses = await Promise.all(
      this.workers.map((_, w) => {
        const s0 = Math.floor((w * N) / W);
        const s1 = Math.floor(((w + 1) * N) / W);
        return this.sendToWorker<EvalFitnessResponse>(w, {
          type: 'evalFitness',
          candidateSizes,
          candidates: candidates.slice(s0, s1),
          species,
          newHofEntries: newHof,
          customOpponents,
          matchups,
        });
      }),
    );
    return responses.flatMap((r) => r.summaries);
  }

  async close(): Promise<void> {
    await Promise.all(this.workers.map((w) => w.terminate()));
  }
}
