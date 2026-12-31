// Fast Float64 tanh MLP with linear output layer for PPO actor/critic backprop.
// Parameter layout matches DenseNet.toFlat() exactly, so applying tanh to the
// actor's output matches src/simulation.ts networkPolicy bit-for-bit.
import { ODD_SIGN } from './sim.ts';

export class TrainableMLP {
  readonly sizes: number[];
  readonly nLayers: number;
  readonly weights: Float64Array[];
  readonly biases: Float64Array[];
  readonly totalParams: number;

  // Per-layer activations (acts[0] = input, acts[l+1] = post-act of layer l)
  readonly acts: Float64Array[];
  readonly deltas: Float64Array[];

  constructor(sizes: number[]) {
    this.sizes = [...sizes];
    this.nLayers = sizes.length - 1;
    this.weights = [];
    this.biases = [];
    this.acts = sizes.map((s) => new Float64Array(s));
    this.deltas = sizes.slice(1).map((s) => new Float64Array(s));
    let total = 0;
    for (let l = 0; l < this.nLayers; l++) {
      const inp = sizes[l];
      const out = sizes[l + 1];
      this.weights.push(new Float64Array(out * inp));
      this.biases.push(new Float64Array(out));
      total += out * inp + out;
    }
    this.totalParams = total;
  }

  loadFlat(flat: Float64Array): void {
    let p = 0;
    for (let l = 0; l < this.nLayers; l++) {
      const w = this.weights[l];
      const b = this.biases[l];
      for (let i = 0; i < w.length; i++) w[i] = flat[p++];
      for (let i = 0; i < b.length; i++) b[i] = flat[p++];
    }
  }

  toFlat(): Float64Array {
    const flat = new Float64Array(this.totalParams);
    let p = 0;
    for (let l = 0; l < this.nLayers; l++) {
      const w = this.weights[l];
      const b = this.biases[l];
      for (let i = 0; i < w.length; i++) flat[p++] = w[i];
      for (let i = 0; i < b.length; i++) flat[p++] = b[i];
    }
    return flat;
  }

  /** Forward pass storing activations. Returns acts[nLayers] (linear output). */
  forward(input: Float64Array | Float32Array, offset = 0): Float64Array {
    const a0 = this.acts[0];
    const inSz = this.sizes[0];
    for (let i = 0; i < inSz; i++) a0[i] = input[offset + i];

    for (let l = 0; l < this.nLayers; l++) {
      const inp = this.sizes[l];
      const out = this.sizes[l + 1];
      const src = this.acts[l];
      const dst = this.acts[l + 1];
      const w = this.weights[l];
      const b = this.biases[l];
      const isLast = l === this.nLayers - 1;
      for (let i = 0; i < out; i++) {
        let sum = b[i];
        const row = i * inp;
        let j = 0;
        const inp4 = inp - 3;
        for (; j < inp4; j += 4) {
          sum +=
            w[row + j] * src[j] +
            w[row + j + 1] * src[j + 1] +
            w[row + j + 2] * src[j + 2] +
            w[row + j + 3] * src[j + 3];
        }
        for (; j < inp; j++) sum += w[row + j] * src[j];
        dst[i] = isLast ? sum : Math.tanh(sum);
      }
    }
    return this.acts[this.nLayers];
  }

  /**
   * Backward pass accumulating dLoss/dParams into flatGrad.
   * dOut is dLoss/d(acts[nLayers]).
   */
  backward(dOut: Float64Array, flatGrad: Float64Array): void {
    const last = this.nLayers - 1;
    const dLast = this.deltas[last];
    for (let i = 0; i < dOut.length; i++) dLast[i] = dOut[i];

    // Compute layer offsets in flatGrad
    let pEnd = this.totalParams;
    for (let l = last; l >= 0; l--) {
      const inp = this.sizes[l];
      const out = this.sizes[l + 1];
      const bOff = pEnd - out;
      const wOff = bOff - out * inp;
      pEnd = wOff;

      const delta = this.deltas[l];
      const src = this.acts[l];
      const w = this.weights[l];

      // Accumulate gradients for biases and weights
      for (let i = 0; i < out; i++) {
        const di = delta[i];
        flatGrad[bOff + i] += di;
        const gRow = wOff + i * inp;
        let j = 0;
        const inp4 = inp - 3;
        for (; j < inp4; j += 4) {
          flatGrad[gRow + j] += di * src[j];
          flatGrad[gRow + j + 1] += di * src[j + 1];
          flatGrad[gRow + j + 2] += di * src[j + 2];
          flatGrad[gRow + j + 3] += di * src[j + 3];
        }
        for (; j < inp; j++) flatGrad[gRow + j] += di * src[j];
      }

      if (l > 0) {
        const prevDelta = this.deltas[l - 1];
        prevDelta.fill(0);
        for (let i = 0; i < out; i++) {
          const di = delta[i];
          const wRow = i * inp;
          let j = 0;
          const inp4 = inp - 3;
          for (; j < inp4; j += 4) {
            prevDelta[j] += di * w[wRow + j];
            prevDelta[j + 1] += di * w[wRow + j + 1];
            prevDelta[j + 2] += di * w[wRow + j + 2];
            prevDelta[j + 3] += di * w[wRow + j + 3];
          }
          for (; j < inp; j++) prevDelta[j] += di * w[wRow + j];
        }
        // Multiply by tanh'(z) = 1 - src^2
        for (let j = 0; j < inp; j++) {
          const y = src[j];
          prevDelta[j] *= 1 - y * y;
        }
      }
    }
  }
}

/**
 * Symmetrize a full flat gradient (or weight) array in-place for a Z2-equivariant network.
 * Averages (sums for grad) each paired unit so Adam on full flat stays exact Z2-equivariant.
 */
export function foldSymGrad(sizes: number[], fullGrad: Float64Array, outSymGrad: Float64Array): void {
  let pFull = 0;
  let pSym = 0;
  for (let l = 0; l < sizes.length - 1; l++) {
    const inp = sizes[l];
    const out = sizes[l + 1];
    const half = out >> 1;
    const wSize = out * inp;
    const bFull = pFull + wSize;
    if (l === 0) {
      for (let i = 0; i < half; i++) {
        const r0 = pFull + i * inp;
        const r1 = pFull + (i + half) * inp;
        for (let j = 0; j < inp; j++) {
          outSymGrad[pSym++] = fullGrad[r0 + j] + fullGrad[r1 + j] * ODD_SIGN[j];
        }
      }
    } else {
      const halfIn = inp >> 1;
      for (let i = 0; i < half; i++) {
        const r0 = pFull + i * inp;
        const r1 = pFull + (i + half) * inp;
        for (let j = 0; j < halfIn; j++) {
          outSymGrad[pSym++] = fullGrad[r0 + j] + fullGrad[r1 + j + halfIn];
        }
        for (let j = 0; j < halfIn; j++) {
          outSymGrad[pSym++] = fullGrad[r0 + j + halfIn] + fullGrad[r1 + j];
        }
      }
    }
    for (let i = 0; i < half; i++) {
      outSymGrad[pSym++] = fullGrad[bFull + i] + fullGrad[bFull + i + half];
    }
    pFull = bFull + out;
  }
}
