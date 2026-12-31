import { Worker } from 'node:worker_threads';
import type { EvalJob, EvalResult } from './evaljob.ts';

export class EvalPool {
  private workers: Worker[] = [];
  private idle: Worker[] = [];
  private queue: { job: EvalJob; resolve: (r: EvalResult) => void; reject: (e: unknown) => void }[] = [];

  constructor(size: number, workerUrl: URL) {
    for (let i = 0; i < size; i++) {
      const worker = new Worker(workerUrl, { execArgv: process.execArgv });
      worker.on('message', (msg: { ok: boolean; result?: EvalResult; error?: string }) => {
        const pending = (worker as Worker & { pending?: { resolve: (r: EvalResult) => void; reject: (e: unknown) => void } }).pending;
        (worker as Worker & { pending?: unknown }).pending = undefined;
        if (!pending) return;
        if (msg.ok && msg.result) pending.resolve(msg.result);
        else pending.reject(new Error(msg.error ?? 'worker failed'));
        this.idle.push(worker);
        this.pump();
      });
      worker.on('error', (err) => {
        const pending = (worker as Worker & { pending?: { reject: (e: unknown) => void } }).pending;
        pending?.reject(err);
      });
      this.workers.push(worker);
      this.idle.push(worker);
    }
  }

  run(job: EvalJob): Promise<EvalResult> {
    return new Promise((resolve, reject) => {
      this.queue.push({ job, resolve, reject });
      this.pump();
    });
  }

  async map(jobs: EvalJob[]): Promise<EvalResult[]> {
    return Promise.all(jobs.map(job => this.run(job)));
  }

  async close() {
    await Promise.all(this.workers.map(w => w.terminate()));
  }

  private pump() {
    while (this.idle.length && this.queue.length) {
      const worker = this.idle.pop()!;
      const item = this.queue.shift()!;
      (worker as Worker & { pending?: typeof item }).pending = item;
      worker.postMessage(item.job);
    }
  }
}
