import { parentPort } from 'node:worker_threads';
import { evaluateJob, type EvalJob } from './evaljob.ts';

if (!parentPort) throw Error('worker needs parentPort');

parentPort.on('message', (job: EvalJob) => {
  try {
    parentPort!.postMessage({ ok: true, result: evaluateJob(job) });
  } catch (err) {
    parentPort!.postMessage({ ok: false, error: String(err) });
  }
});
