/** Finite-difference check of Net.backward, plus exact mirror symmetry of the actor. node gradcheck.ts */
import { kernels, makeMemory } from './kernels.ts'; import { Net, ROW, SIGN } from './net.ts'; import { mulberry } from './fastsim.ts';
const M = makeMemory(200), K = kernels(M, 200), f = new Float32Array(M.buffer), r = mulberry(5), g = () => Math.sqrt(-2 * Math.log(r() + 1e-9)) * Math.cos(6.283185 * r());
for (const [name, net] of [['actor', new Net([15, 32, 48, 2], true)], ['critic', new Net([24, 32, 32, 1], false)]] as const) {
  const th = 64, tr = 20000, G = 40000, X = 60000, W1 = 100000, W2 = 200000, n = 32, outs = net.sizes[net.L]; f.fill(0);
  net.init(f, th, g, 1); net.transpose(f, th, tr); for (let i = 0; i < n * ROW; i++) f[X + i] = g();
  const tg = Array.from({ length: n * outs }, g), loss = () => { const o = net.forward(K, f, th, X, ROW, n, W1); let s = 0; for (let i = 0; i < n; i++) for (let k = 0; k < outs; k++) s += .5 * (f[o + i * 4 + k] - tg[i * outs + k]) ** 2; return s; };
  const o = net.forward(K, f, th, X, ROW, n, W1), d = W2 + o - W1; for (let i = 0; i < n; i++) for (let k = 0; k < outs; k++) f[d + i * 4 + k] = f[o + i * 4 + k] - tg[i * outs + k];
  net.backward(K, tr, G, X, ROW, n, W1, W2); let worst = 0;
  for (let l = 0; l < net.L; l++) for (const p of [net.W[l] + 1, net.W[l] + net.outs[l] * 3, net.B[l]]) { const h = 3e-3, v = f[th + p]; f[th + p] = v + h; const a = loss(); f[th + p] = v - h; const b = loss(); f[th + p] = v; const num = (a - b) / 2 / h; worst = Math.max(worst, Math.abs(num - f[G + p]) / (1 + Math.abs(num))); }
  const a = net.forward(K, f, th, X, ROW, 1, W1), y = [f[a], f[a + 1]]; for (let j = 0; j < net.sizes[0]; j++) f[X + j] *= SIGN[j]; const b = net.forward(K, f, th, X, ROW, 1, W1);
  console.log(name, 'worst relative grad error', worst.toExponential(2), 'mirror', y, [f[b], f[b + 1]]);
}
