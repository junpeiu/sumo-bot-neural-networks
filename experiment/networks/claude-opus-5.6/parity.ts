/** Proves fastsim.ts reproduces the official arena, and the SIMD kernels match plain maths. Run: npx tsx parity.ts */
import { Simulation, POLICIES } from '../../src/simulation.ts';
import * as F from './fastsim.ts';
import { kernels, makeMemory } from './kernels.ts';
const names = ['Dummy', 'Charger', 'Circler', 'Guardian']; let worst = 0, worstObs = 0, bad = 0, n = 0;
const S = new Float64Array(F.STATE), ob = new Float64Array(16), a = new Float32Array(4);
for (let g = 0; g < 200; g++) {
  const seed = 2540000000 + g, sim = new Simulation(seed), r = F.mulberry(g); F.resetOfficial(S, 0, seed); let res = 0;
  while (!sim.done) {
    const acts = [0, 1].map(i => { const o = sim.observe(i); F.observe(S, 0, i, ob); for (let k = 0; k < 15; k++) worstObs = Math.max(worstObs, Math.abs(o[k] - ob[k])); F.practice((g >> (2 * i)) & 3, ob, a, 0); const p = POLICIES[names[(g >> (2 * i)) & 3]](o); worstObs = Math.max(worstObs, Math.abs(p[0] - a[0]), Math.abs(p[1] - a[1])); return g % 3 ? p : [r() * 2 - 1, r() * 2 - 1] as const; });
    for (let k = 0; k < 3 && !sim.done; k++) sim.step([], acts as any);
    res = F.step(S, 0, acts[0][0], acts[0][1], acts[1][0], acts[1][1]); n++;
    sim.bots.forEach((b, i) => { [b.x, b.y, b.vx, b.vy, b.angle, b.omega].forEach((v, k) => worst = Math.max(worst, Math.abs(v - S[i * 6 + k]))); });
  }
  if ((sim.winner === null ? 3 : sim.winner + 1) !== res) bad++;
}
console.log({ steps: n, worstState: worst, worstObs, wrongResults: bad });
const M = makeMemory(64), K = kernels(M, 64), f = new Float32Array(M.buffer);
const m = 7, k = 9, nn = 20; for (let i = 0; i < 1000; i++) f[i] = Math.sin(i * 7.7);
K.gemm(m, k, nn, 0, k * 4, 4, 400, nn * 4, 8000, nn * 4, 0); let e = 0;
for (let i = 0; i < m; i++) for (let j = 0; j < nn; j++) { let s = 0; for (let p = 0; p < k; p++) s += f[i * k + p] * f[100 + p * nn + j]; e = Math.max(e, Math.abs(s - f[2000 + i * nn + j])); }
let te = 0; for (let i = 0; i < 4000; i++) f[4000 + i] = (i - 2000) / 200; K.tanh(16000, 40000, 4000); for (let i = 0; i < 4000; i++) te = Math.max(te, Math.abs(Math.tanh((i - 2000) / 200) - f[10000 + i]));
console.log({ gemmErr: e, tanhErr: te });
const t0 = performance.now(); for (let i = 0; i < 2000; i++) K.gemm(256, 128, 128, 0, 512, 4, 200000, 512, 400000, 512, 0); const t = performance.now() - t0; console.log('GMAC/s', (2000 * 256 * 128 * 128 / t / 1e6).toFixed(1));
const t1 = performance.now(); let c = 0; for (let i = 0; i < 300000; i++) { if (i % 200 === 0) F.resetOfficial(S, 0, i); c += F.step(S, 0, .3, .5, .5, .2); F.observe(S, 0, 0, ob); F.observe(S, 0, 1, ob); } console.log('us/env step', ((performance.now() - t1) / 300).toFixed(2), c > 0);
