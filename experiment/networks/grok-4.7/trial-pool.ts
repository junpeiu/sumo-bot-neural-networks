import { FastNet, mulberry32 } from './fastnn.ts';
import { EvalPool } from './pool.ts';

const net = new FastNet([15, 96, 96, 48, 2]);
net.randomize(mulberry32(1));
const pool = new EvalPool(4, new URL('./worker.ts', import.meta.url));
const t0 = Date.now();
const jobs = Array.from({ length: 8 }, () => ({
  net: net.toJSON(),
  practiceSeeds: [830000200, 830000201],
  hofSeeds: [830000202],
  hof: [net.toJSON()],
  practiceWeight: 1,
  hofWeight: 1,
}));
const results = await pool.map(jobs);
await pool.close();
console.log(JSON.stringify({ ms: Date.now() - t0, n: results.length, sample: results[0] }));
