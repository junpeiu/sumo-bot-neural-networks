/** Dense tanh net living in shared WASM memory. Hidden units come in mirror pairs (i, i^1), so left/right symmetry is exact. */
import type { Kernels } from './kernels.ts';
export const OBS = 15, COBS = 24, ROW = 32;
export const OFF = [0, 0, 0, .4, 0, 0, .25, 0, 0, 0, 0, 0, 0, .7, .5, 0], SC = [1.5, 4, 2, 3, 1, 1, 6, 1, 1, 3, 3, 1, 1, 3, 2, 2];
export const SIGN = [1, -1, -1, 1, -1, 1, 1, -1, 1, 1, -1, -1, 1, 1, 1, -1, 1, 1, 1, 1, 1, 1, 1, 1];
const pad4 = (n: number) => (n + 3) & ~3;
export class Net {
  L: number; W: number[] = []; B: number[] = []; T: number[] = []; size = 0; tsize = 0; outs: number[];
  sizes: number[]; swapOut: boolean;
  constructor(sizes: number[], swapOut: boolean) {
    this.sizes = sizes; this.swapOut = swapOut; this.L = sizes.length - 1; this.outs = sizes.slice(1).map(pad4);
    for (let l = 0; l < this.L; l++) { this.W.push(this.size); this.size += pad4(sizes[l] * this.outs[l]); this.B.push(this.size); this.size += this.outs[l]; this.T.push(this.tsize); this.tsize += pad4(sizes[l]) * this.outs[l]; }
  }
  actFloats(n: number) { return this.outs.reduce((a, b) => a + b, 0) * n; }
  partner(l: number, i: number) { return l === this.L - 1 ? (this.swapOut && i < 2 ? i ^ 1 : i) : i ^ 1; }
  symmetrize(f: Float32Array, th: number, scale: number) {
    for (let l = 0; l < this.L; l++) {
      const I = this.sizes[l], O = this.outs[l], w = th + this.W[l], b = th + this.B[l];
      for (let j = 0; j < I; j++) {
        const pj = l === 0 ? j : j ^ 1, sg = l === 0 ? SIGN[j] : 1; if (pj < j) continue;
        for (let i = 0; i < O; i++) { const pi = this.partner(l, i); if (pj === j && pi < i) continue; const p = w + j * O + i, q = w + pj * O + pi, v = (f[p] + sg * f[q]) * scale; f[p] = v; f[q] = sg * v; }
      }
      for (let i = 0; i < O; i++) { const pi = this.partner(l, i); if (pi < i) continue; const v = (f[b + i] + f[b + pi]) * scale; f[b + i] = v; f[b + pi] = v; }
    }
  }
  init(f: Float32Array, th: number, gauss: () => number, last: number) {
    f.fill(0, th, th + this.size);
    for (let l = 0; l < this.L; l++) { const I = this.sizes[l], O = this.outs[l], real = this.sizes[l + 1], g = (l === this.L - 1 ? last : 1.2) / Math.sqrt(I); for (let j = 0; j < I; j++) for (let i = 0; i < real; i++) f[th + this.W[l] + j * O + i] = gauss() * g; }
    this.symmetrize(f, th, Math.SQRT1_2);
    // odd/even inputs on self-paired rows would otherwise double up on the critic output
    if (!this.swapOut) { const l = this.L - 1, O = this.outs[l]; for (let j = 0; j < this.sizes[l]; j++) f[th + this.W[l] + j * O] *= Math.SQRT1_2; }
  }
  transpose(f: Float32Array, th: number, t: number) {
    for (let l = 1; l < this.L; l++) { const I = this.sizes[l], O = this.outs[l], w = th + this.W[l], d = t + this.T[l]; for (let j = 0; j < I; j++) for (let i = 0; i < O; i++) f[d + i * I + j] = f[w + j * O + i]; }
  }
  /** x: float index, rs: row stride in floats. Returns float index of the linear output (stride outs[L-1]). */
  forward(K: Kernels, f: Float32Array, th: number, x: number, rs: number, n: number, ws: number): number {
    let a = ws;
    for (let l = 0; l < this.L; l++) {
      const O = this.outs[l], b = th + this.B[l];
      for (let r = 0; r < n; r++) f.copyWithin(a + r * O, b, b + O);
      K.gemm(n, this.sizes[l], O, x * 4, rs * 4, 4, (th + this.W[l]) * 4, O * 4, a * 4, O * 4, 1);
      if (l === this.L - 1) return a;
      K.tanh(a * 4, a * 4, n * O); x = a; rs = O; a += n * O;
    }
    return a;
  }
  /** ws: activations from forward; ds: deltas laid out the same way with the last layer already filled. Accumulates into g. */
  backward(K: Kernels, tr: number, g: number, x: number, rs: number, n: number, ws: number, ds: number) {
    const at: number[] = []; let o = 0; for (let l = 0; l < this.L; l++) { at.push(o); o += this.outs[l] * n; }
    for (let l = this.L - 1; l >= 0; l--) {
      const O = this.outs[l], I = this.sizes[l], d = ds + at[l], inp = l ? ws + at[l - 1] : x, irs = l ? I : rs;
      K.gemm(I, n, O, inp * 4, 4, irs * 4, d * 4, O * 4, (g + this.W[l]) * 4, O * 4, 1);
      for (let r = 0; r < n; r++) K.add((g + this.B[l]) * 4, (d + r * O) * 4, O);
      if (l) { K.gemm(n, O, I, d * 4, O * 4, 4, (tr + this.T[l]) * 4, I * 4, (ds + at[l - 1]) * 4, I * 4, 0); K.deriv((ds + at[l - 1]) * 4, (ws + at[l - 1]) * 4, n * I); }
    }
  }
  /** Export one or more same-shaped actors as a single plain dense network (several = average of their pre-tanh outputs). */
  export(f: Float32Array, ths: number[]) {
    const M = ths.length, layers: { weights: number[][]; biases: number[] }[] = [];
    for (let l = 0; l < this.L; l++) {
      const last = l === this.L - 1, I = this.sizes[l], O = this.sizes[l + 1], P = this.outs[l]; const weights: number[][] = [], biases: number[] = [];
      for (let m = 0; m < (last ? 1 : M); m++) for (let i = 0; i < O; i++) {
        const row = new Array(l === 0 ? I : I * M).fill(0); let b = 0;
        for (let q = last ? 0 : m; q < (last ? M : m + 1); q++) {
          const w = ths[q] + this.W[l], s = last ? 1 / M : 1; b += f[ths[q] + this.B[l] + i] * s;
          for (let j = 0; j < I; j++) { const v = f[w + j * P + i] * s; if (l === 0) { row[j] = v * SC[j]; b -= v * SC[j] * OFF[j]; } else row[q * I + j] = v; }
        }
        weights.push(row); biases.push(b);
      }
      layers.push({ weights, biases });
    }
    return { layers };
  }
}
