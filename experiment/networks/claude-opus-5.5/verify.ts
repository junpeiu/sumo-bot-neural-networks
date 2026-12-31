// Checks that FastSim + MLP reproduce the official Simulation + networkPolicy bit-for-bit, and benchmarks speed.
import { Simulation, POLICIES, networkPolicy, type Policy } from '../../src/simulation.ts';
import { FastSim, MLP, expand, freeCount, gaussFill, PRACTICE, MIRROR, type Pol } from './lib.ts';

const sizes = [15, 32, 32, 2];
function randomNet(seed: number, scale = 0.6) {
  const free = gaussFill(seed, new Float64Array(freeCount(sizes))).map(v => v * scale);
  return new MLP(sizes, expand(sizes, free));
}

let mismatches = 0, total = 0;
const names = Object.keys(POLICIES);
for (let t = 0; t < 120; t++) {
  const seed = 710000000 + t * 7919;
  const netA = randomNet(1000 + t), netB = randomNet(5000 + t);
  const kindA = t % 3, kindB = (t >> 1) % 3;
  const offA: Policy = kindA === 0 ? networkPolicy(netA.toJSON()) : POLICIES[names[t % 4]];
  const offB: Policy = kindB === 0 ? networkPolicy(netB.toJSON()) : POLICIES[names[(t + 1) % 4]];
  const fastA: Pol = kindA === 0 ? netA.policy() : PRACTICE[names[t % 4]];
  const fastB: Pol = kindB === 0 ? netB.policy() : PRACTICE[names[(t + 1) % 4]];
  const off = new Simulation(seed, 2), fast = new FastSim(seed);
  while (!off.done) { off.step([offA, offB]); fast.step(fastA, fastB); }
  const ok = fast.done && off.tick === fast.tick && (off.winner ?? -1) === fast.winner &&
    off.bots[0].x === fast.x[0] && off.bots[1].y === fast.y[1] && off.bots[0].omega === fast.om[0];
  total++; if (!ok) { mismatches++; console.log('MISMATCH', t, off.tick, fast.tick, off.winner, fast.winner); }
}
console.log(`equivalence: ${total - mismatches}/${total} identical`);

// mirror symmetry check: f(Mx) == swap(f(x))
{
  const net = randomNet(42, 1); const x = gaussFill(7, new Float64Array(15)).map(v => Math.tanh(v));
  const a = [...net.forward(x)]; const mx = x.map((v, i) => v * MIRROR[i]); const b = [...net.forward(mx)];
  console.log('mirror check', Math.abs(a[0] - b[1]) < 1e-12 && Math.abs(a[1] - b[0]) < 1e-12, a, b);
}

for (const sz of [[15, 32, 32, 2], [15, 48, 48, 2], [15, 64, 64, 2]]) {
  const fr = gaussFill(3, new Float64Array(freeCount(sz))).map(v => v * 0.5);
  const n1 = new MLP(sz, expand(sz, fr)), n2 = new MLP(sz, expand(sz, fr.map(v => -v)));
  let ticks = 0; const t0 = performance.now(); const N = 200;
  for (let i = 0; i < N; i++) { const s = new FastSim(710000000 + i); while (!s.done) s.step(n1.policy(), PRACTICE.Charger); ticks += s.tick; }
  const t1 = performance.now();
  for (let i = 0; i < N; i++) { const s = new FastSim(710000000 + i); while (!s.done) s.step(n1.policy(), n2.policy()); ticks += s.tick; }
  const t2 = performance.now();
  console.log(sz.join('-'), 'free', freeCount(sz), 'full', MLP.count(sz), `vsCharger ${((t1 - t0) / N).toFixed(2)}ms/match`, `netVsNet ${((t2 - t1) / N).toFixed(2)}ms/match`, 'avg ticks', (ticks / 2 / N).toFixed(0));
}
{ // full-length match timing (Dummy vs Dummy)
  const t0 = performance.now(); for (let i = 0; i < 200; i++) { const s = new FastSim(i); while (!s.done) s.step(PRACTICE.Dummy, PRACTICE.Dummy); }
  console.log('physics only full match', ((performance.now() - t0) / 200).toFixed(3), 'ms');
}
