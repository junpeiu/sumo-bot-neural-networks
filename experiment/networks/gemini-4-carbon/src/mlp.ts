import type { Action, Network, Policy } from '../../../src/simulation.ts';

export function createRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function randn(rng: () => number): number {
  let u = 0;
  let v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

/**
 * Orthogonal matrix initialization via modified Gram-Schmidt.
 * Produces rows x cols matrix stored row-major [outDim * inDim], scaled by `gain`.
 */
function orthogonalInit(rows: number, cols: number, gain: number, rng: () => number): Float64Array {
  const transpose = rows < cols;
  const m = Math.max(rows, cols);
  const n = Math.min(rows, cols);
  // Build m x n orthonormal columns (stored column-major as n vectors of length m)
  const vecs: Float64Array[] = [];
  for (let j = 0; j < n; j++) {
    const v = new Float64Array(m);
    for (let i = 0; i < m; i++) v[i] = randn(rng);
    for (let k = 0; k < j; k++) {
      const u = vecs[k];
      let dot = 0;
      for (let i = 0; i < m; i++) dot += v[i] * u[i];
      for (let i = 0; i < m; i++) v[i] -= dot * u[i];
    }
    let norm = 0;
    for (let i = 0; i < m; i++) norm += v[i] * v[i];
    norm = Math.sqrt(norm);
    if (norm > 1e-12) {
      for (let i = 0; i < m; i++) v[i] /= norm;
    }
    vecs.push(v);
  }
  const out = new Float64Array(rows * cols);
  if (!transpose) {
    // rows >= cols: rows = m, cols = n
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        out[r * cols + c] = vecs[c][r] * gain;
      }
    }
  } else {
    // rows < cols: rows = n, cols = m
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        out[r * cols + c] = vecs[r][c] * gain;
      }
    }
  }
  return out;
}

/**
 * Fast flat Float64Array MLP.
 * When `tanhFinal = true` (required for all Actor networks exported to bot.json),
 * every layer applies Math.tanh, producing bit-identical results to `networkPolicy` in src/simulation.ts.
 * When `tanhFinal = false` (used for Critic V(s) during training only), hidden layers use Math.tanh
 * and the final layer is linear.
 */
export class FastMLP {
  readonly sizes: readonly number[];
  readonly numLayers: number;
  readonly tanhFinal: boolean;
  readonly weights: Float64Array[];
  readonly biases: Float64Array[];
  readonly totalWeights: number;
  readonly totalParams: number;

  // Scratch buffers for zero-allocation single-step inference
  private readonly scratchActs: Float64Array[];

  constructor(sizes: readonly number[], tanhFinal = true, rng?: () => number, finalGain = 0.1) {
    if (sizes.length < 2) throw new Error('Expected at least input and output sizes');
    this.sizes = [...sizes];
    this.numLayers = sizes.length - 1;
    this.tanhFinal = tanhFinal;
    this.weights = [];
    this.biases = [];
    this.scratchActs = sizes.map((s) => new Float64Array(s));

    let wCount = 0;
    let pCount = 0;
    const initRng = rng ?? createRng(12345);
    for (let l = 0; l < this.numLayers; l++) {
      const inDim = sizes[l];
      const outDim = sizes[l + 1];
      const isLast = l === this.numLayers - 1;
      const gain = isLast ? finalGain : Math.SQRT2;
      this.weights.push(rng ? orthogonalInit(outDim, inDim, gain, initRng) : new Float64Array(outDim * inDim));
      this.biases.push(new Float64Array(outDim));
      wCount += outDim * inDim;
      pCount += outDim * inDim + outDim;
    }
    this.totalWeights = wCount;
    this.totalParams = pCount;
  }

  /** Zero-allocation inference for rollout; returns reference to internal output buffer (copy if storing). */
  forward(obs: ArrayLike<number>): Float64Array {
    const a0 = this.scratchActs[0];
    const in0 = this.sizes[0];
    for (let i = 0; i < in0; i++) a0[i] = obs[i];

    for (let l = 0; l < this.numLayers; l++) {
      const prev = this.scratchActs[l];
      const next = this.scratchActs[l + 1];
      const w = this.weights[l];
      const b = this.biases[l];
      const inDim = this.sizes[l];
      const outDim = this.sizes[l + 1];
      const applyTanh = l < this.numLayers - 1 || this.tanhFinal;

      let rowOffset = 0;
      for (let i = 0; i < outDim; i++) {
        let sum = b[i];
        for (let j = 0; j < inDim; j++) {
          sum += w[rowOffset + j] * prev[j];
        }
        next[i] = applyTanh ? Math.tanh(sum) : sum;
        rowOffset += inDim;
      }
    }
    return this.scratchActs[this.numLayers];
  }

  /** Forward pass that records all layer activations into provided buffers (for backprop). */
  forwardTrace(obs: ArrayLike<number>, obsOffset: number, acts: Float64Array[]): Float64Array {
    const a0 = acts[0];
    const in0 = this.sizes[0];
    for (let i = 0; i < in0; i++) a0[i] = obs[obsOffset + i];

    for (let l = 0; l < this.numLayers; l++) {
      const prev = acts[l];
      const next = acts[l + 1];
      const w = this.weights[l];
      const b = this.biases[l];
      const inDim = this.sizes[l];
      const outDim = this.sizes[l + 1];
      const applyTanh = l < this.numLayers - 1 || this.tanhFinal;

      let rowOffset = 0;
      for (let i = 0; i < outDim; i++) {
        let sum = b[i];
        for (let j = 0; j < inDim; j++) {
          sum += w[rowOffset + j] * prev[j];
        }
        next[i] = applyTanh ? Math.tanh(sum) : sum;
        rowOffset += inDim;
      }
    }
    return acts[this.numLayers];
  }

  /**
   * High-throughput 4-way register-blocked batch forward pass for `count` samples.
   * `batchActs[l]` must have length >= `count * sizes[l]`.
   * Input observations must already be placed in `batchActs[0][0 .. count * sizes[0] - 1]`.
   */
  forwardBatch(count: number, batchActs: Float64Array[]): Float64Array {
    for (let l = 0; l < this.numLayers; l++) {
      const prev = batchActs[l];
      const next = batchActs[l + 1];
      const w = this.weights[l];
      const b = this.biases[l];
      const inDim = this.sizes[l];
      const outDim = this.sizes[l + 1];
      const applyTanh = l < this.numLayers - 1 || this.tanhFinal;

      let s = 0;
      const limit4 = count - 3;
      for (; s < limit4; s += 4) {
        const p0 = s * inDim;
        const p1 = p0 + inDim;
        const p2 = p1 + inDim;
        const p3 = p2 + inDim;
        const n0 = s * outDim;
        const n1 = n0 + outDim;
        const n2 = n1 + outDim;
        const n3 = n2 + outDim;

        let ro = 0;
        for (let i = 0; i < outDim; i++) {
          const bi = b[i];
          let sum0 = bi;
          let sum1 = bi;
          let sum2 = bi;
          let sum3 = bi;
          for (let j = 0; j < inDim; j++) {
            const wij = w[ro + j];
            sum0 += wij * prev[p0 + j];
            sum1 += wij * prev[p1 + j];
            sum2 += wij * prev[p2 + j];
            sum3 += wij * prev[p3 + j];
          }
          if (applyTanh) {
            next[n0 + i] = Math.tanh(sum0);
            next[n1 + i] = Math.tanh(sum1);
            next[n2 + i] = Math.tanh(sum2);
            next[n3 + i] = Math.tanh(sum3);
          } else {
            next[n0 + i] = sum0;
            next[n1 + i] = sum1;
            next[n2 + i] = sum2;
            next[n3 + i] = sum3;
          }
          ro += inDim;
        }
      }
      for (; s < count; s++) {
        const p0 = s * inDim;
        const n0 = s * outDim;
        let ro = 0;
        for (let i = 0; i < outDim; i++) {
          let sum0 = b[i];
          for (let j = 0; j < inDim; j++) {
            sum0 += w[ro + j] * prev[p0 + j];
          }
          next[n0 + i] = applyTanh ? Math.tanh(sum0) : sum0;
          ro += inDim;
        }
      }
    }
    return batchActs[this.numLayers];
  }

  /**
   * High-throughput 4-way register-blocked batch backward pass for `count` samples.
   * `dOutBatch` has length >= `count * outDimLast`, storing dL / d(outAct[s]).
   */
  backwardBatchAccum(
    count: number,
    batchActs: Float64Array[],
    dOutBatch: Float64Array,
    gradW: Float64Array[],
    gradB: Float64Array[],
    batchDeltas: Float64Array[],
  ): void {
    const last = this.numLayers - 1;
    const outDimLast = this.sizes[last + 1];
    const outAct = batchActs[this.numLayers];
    const deltaLast = batchDeltas[last];
    const totalOut = count * outDimLast;

    if (this.tanhFinal) {
      for (let idx = 0; idx < totalOut; idx++) {
        const y = outAct[idx];
        deltaLast[idx] = dOutBatch[idx] * (1 - y * y);
      }
    } else {
      for (let idx = 0; idx < totalOut; idx++) {
        deltaLast[idx] = dOutBatch[idx];
      }
    }

    for (let l = last; l >= 0; l--) {
      const inDim = this.sizes[l];
      const outDim = this.sizes[l + 1];
      const delta = batchDeltas[l];
      const prevAct = batchActs[l];
      const gw = gradW[l];
      const gb = gradB[l];
      const w = this.weights[l];

      let s = 0;
      const limit4 = count - 3;
      for (; s < limit4; s += 4) {
        const p0 = s * inDim;
        const p1 = p0 + inDim;
        const p2 = p1 + inDim;
        const p3 = p2 + inDim;
        const d0 = s * outDim;
        const d1 = d0 + outDim;
        const d2 = d1 + outDim;
        const d3 = d2 + outDim;

        if (l > 0) {
          const prevDelta = batchDeltas[l - 1];
          for (let j = 0; j < 4 * inDim; j++) prevDelta[p0 + j] = 0;
          let ro = 0;
          for (let i = 0; i < outDim; i++) {
            const di0 = delta[d0 + i];
            const di1 = delta[d1 + i];
            const di2 = delta[d2 + i];
            const di3 = delta[d3 + i];
            gb[i] += di0 + di1 + di2 + di3;
            for (let j = 0; j < inDim; j++) {
              const wij = w[ro + j];
              gw[ro + j] +=
                di0 * prevAct[p0 + j] +
                di1 * prevAct[p1 + j] +
                di2 * prevAct[p2 + j] +
                di3 * prevAct[p3 + j];
              prevDelta[p0 + j] += wij * di0;
              prevDelta[p1 + j] += wij * di1;
              prevDelta[p2 + j] += wij * di2;
              prevDelta[p3 + j] += wij * di3;
            }
            ro += inDim;
          }
          for (let j = 0; j < 4 * inDim; j++) {
            const y = prevAct[p0 + j];
            prevDelta[p0 + j] *= 1 - y * y;
          }
        } else {
          let ro = 0;
          for (let i = 0; i < outDim; i++) {
            const di0 = delta[d0 + i];
            const di1 = delta[d1 + i];
            const di2 = delta[d2 + i];
            const di3 = delta[d3 + i];
            gb[i] += di0 + di1 + di2 + di3;
            for (let j = 0; j < inDim; j++) {
              gw[ro + j] +=
                di0 * prevAct[p0 + j] +
                di1 * prevAct[p1 + j] +
                di2 * prevAct[p2 + j] +
                di3 * prevAct[p3 + j];
            }
            ro += inDim;
          }
        }
      }

      for (; s < count; s++) {
        const p0 = s * inDim;
        const d0 = s * outDim;
        if (l > 0) {
          const prevDelta = batchDeltas[l - 1];
          for (let j = 0; j < inDim; j++) prevDelta[p0 + j] = 0;
          let ro = 0;
          for (let i = 0; i < outDim; i++) {
            const di0 = delta[d0 + i];
            gb[i] += di0;
            for (let j = 0; j < inDim; j++) {
              gw[ro + j] += di0 * prevAct[p0 + j];
              prevDelta[p0 + j] += w[ro + j] * di0;
            }
            ro += inDim;
          }
          for (let j = 0; j < inDim; j++) {
            const y = prevAct[p0 + j];
            prevDelta[p0 + j] *= 1 - y * y;
          }
        } else {
          let ro = 0;
          for (let i = 0; i < outDim; i++) {
            const di0 = delta[d0 + i];
            gb[i] += di0;
            for (let j = 0; j < inDim; j++) {
              gw[ro + j] += di0 * prevAct[p0 + j];
            }
            ro += inDim;
          }
        }
      }
    }
  }

  /**
   * Backpropagates gradient w.r.t. final layer OUTPUT `dOut` (i.e. dL / d(acts[numLayers])),
   * accumulating parameter gradients into `gradW` and `gradB`.
   */
  backwardAccum(
    acts: Float64Array[],
    dOut: ArrayLike<number>,
    gradW: Float64Array[],
    gradB: Float64Array[],
    deltas: Float64Array[],
  ): void {
    const last = this.numLayers - 1;
    const outDimLast = this.sizes[last + 1];
    const outAct = acts[this.numLayers];
    const deltaLast = deltas[last];
    if (this.tanhFinal) {
      for (let i = 0; i < outDimLast; i++) {
        const y = outAct[i];
        deltaLast[i] = dOut[i] * (1 - y * y);
      }
    } else {
      for (let i = 0; i < outDimLast; i++) {
        deltaLast[i] = dOut[i];
      }
    }

    for (let l = last; l >= 0; l--) {
      const inDim = this.sizes[l];
      const outDim = this.sizes[l + 1];
      const delta = deltas[l];
      const prevAct = acts[l];
      const gw = gradW[l];
      const gb = gradB[l];

      let rowOffset = 0;
      for (let i = 0; i < outDim; i++) {
        const di = delta[i];
        gb[i] += di;
        for (let j = 0; j < inDim; j++) {
          gw[rowOffset + j] += di * prevAct[j];
        }
        rowOffset += inDim;
      }

      if (l > 0) {
        const prevDelta = deltas[l - 1];
        const w = this.weights[l];
        for (let j = 0; j < inDim; j++) prevDelta[j] = 0;
        let ro = 0;
        for (let i = 0; i < outDim; i++) {
          const di = delta[i];
          for (let j = 0; j < inDim; j++) {
            prevDelta[j] += w[ro + j] * di;
          }
          ro += inDim;
        }
        for (let j = 0; j < inDim; j++) {
          const y = prevAct[j];
          prevDelta[j] *= 1 - y * y;
        }
      }
    }
  }

  asPolicy(): Policy {
    return (obs: readonly number[]): Action => {
      const out = this.forward(obs);
      return [out[0], out[1]];
    };
  }

  getParams(): Float64Array {
    const flat = new Float64Array(this.totalParams);
    let offset = 0;
    for (let l = 0; l < this.numLayers; l++) {
      flat.set(this.weights[l], offset);
      offset += this.weights[l].length;
      flat.set(this.biases[l], offset);
      offset += this.biases[l].length;
    }
    return flat;
  }

  setParams(flat: ArrayLike<number>): void {
    if (flat.length !== this.totalParams) {
      throw new Error(`Expected ${this.totalParams} params, got ${flat.length}`);
    }
    let offset = 0;
    for (let l = 0; l < this.numLayers; l++) {
      const w = this.weights[l];
      for (let i = 0; i < w.length; i++) w[i] = flat[offset + i];
      offset += w.length;
      const b = this.biases[l];
      for (let i = 0; i < b.length; i++) b[i] = flat[offset + i];
      offset += b.length;
    }
  }

  clone(): FastMLP {
    const copy = new FastMLP(this.sizes, this.tanhFinal);
    copy.setParams(this.getParams());
    return copy;
  }

  toNetworkJson(): Network {
    if (!this.tanhFinal) throw new Error('Only tanhFinal=true networks can be exported to bot.json');
    const layers: { weights: number[][]; biases: number[] }[] = [];
    for (let l = 0; l < this.numLayers; l++) {
      const inDim = this.sizes[l];
      const outDim = this.sizes[l + 1];
      const w = this.weights[l];
      const b = this.biases[l];
      const weights2d: number[][] = [];
      for (let i = 0; i < outDim; i++) {
        const row: number[] = new Array(inDim);
        const ro = i * inDim;
        for (let j = 0; j < inDim; j++) row[j] = w[ro + j];
        weights2d.push(row);
      }
      layers.push({
        weights: weights2d,
        biases: Array.from(b),
      });
    }
    return { layers };
  }

  static fromNetworkJson(net: Network): FastMLP {
    if (!net.layers || net.layers.length === 0) throw new Error('Invalid network JSON');
    const sizes: number[] = [net.layers[0].weights[0].length];
    for (const layer of net.layers) sizes.push(layer.biases.length);
    const mlp = new FastMLP(sizes, true);
    for (let l = 0; l < net.layers.length; l++) {
      const src = net.layers[l];
      const w = mlp.weights[l];
      const b = mlp.biases[l];
      const inDim = sizes[l];
      for (let i = 0; i < src.biases.length; i++) {
        b[i] = src.biases[i];
        const row = src.weights[i];
        for (let j = 0; j < inDim; j++) {
          w[i * inDim + j] = row[j];
        }
      }
    }
    return mlp;
  }
}

export class AdamOptimizer {
  readonly mW: Float64Array[];
  readonly vW: Float64Array[];
  readonly mB: Float64Array[];
  readonly vB: Float64Array[];
  stepCount = 0;

  constructor(
    readonly mlp: FastMLP,
    public lr = 3e-4,
    readonly beta1 = 0.9,
    readonly beta2 = 0.999,
    readonly eps = 1e-8,
    readonly weightDecay = 0,
  ) {
    this.mW = mlp.weights.map((w) => new Float64Array(w.length));
    this.vW = mlp.weights.map((w) => new Float64Array(w.length));
    this.mB = mlp.biases.map((b) => new Float64Array(b.length));
    this.vB = mlp.biases.map((b) => new Float64Array(b.length));
  }

  step(gradW: Float64Array[], gradB: Float64Array[], scale: number, maxGradNorm = 0.5): number {
    let normSq = 0;
    for (let l = 0; l < this.mlp.numLayers; l++) {
      const gw = gradW[l];
      const gb = gradB[l];
      for (let i = 0; i < gw.length; i++) {
        const g = gw[i] * scale;
        gw[i] = g;
        normSq += g * g;
      }
      for (let i = 0; i < gb.length; i++) {
        const g = gb[i] * scale;
        gb[i] = g;
        normSq += g * g;
      }
    }
    const gradNorm = Math.sqrt(normSq);
    const clip = maxGradNorm > 0 && gradNorm > maxGradNorm ? maxGradNorm / (gradNorm + 1e-12) : 1.0;

    this.stepCount++;
    const bc1 = 1 - Math.pow(this.beta1, this.stepCount);
    const bc2 = 1 - Math.pow(this.beta2, this.stepCount);
    const stepSize = this.lr / bc1;

    for (let l = 0; l < this.mlp.numLayers; l++) {
      const w = this.mlp.weights[l];
      const b = this.mlp.biases[l];
      const gw = gradW[l];
      const gb = gradB[l];
      const mw = this.mW[l];
      const vw = this.vW[l];
      const mb = this.mB[l];
      const vb = this.vB[l];

      for (let i = 0; i < w.length; i++) {
        const g = gw[i] * clip;
        mw[i] = this.beta1 * mw[i] + (1 - this.beta1) * g;
        vw[i] = this.beta2 * vw[i] + (1 - this.beta2) * g * g;
        if (this.weightDecay > 0) w[i] *= 1 - this.lr * this.weightDecay;
        w[i] -= stepSize * (mw[i] / (Math.sqrt(vw[i] / bc2) + this.eps));
        gw[i] = 0;
      }
      for (let i = 0; i < b.length; i++) {
        const g = gb[i] * clip;
        mb[i] = this.beta1 * mb[i] + (1 - this.beta1) * g;
        vb[i] = this.beta2 * vb[i] + (1 - this.beta2) * g * g;
        b[i] -= stepSize * (mb[i] / (Math.sqrt(vb[i] / bc2) + this.eps));
        gb[i] = 0;
      }
    }
    return gradNorm;
  }
}

/**
 * Bilateral (left-right) reflection of a 15-sensor observation:
 * Odd sensors under reflection: [1, 2, 4, 7, 10, 11].
 */
export const ODD_SENSOR_INDICES = [1, 2, 4, 7, 10, 11] as const;

export function mirrorObservationInto(src: ArrayLike<number>, srcOffset: number, dst: Float64Array, dstOffset: number): void {
  for (let i = 0; i < 15; i++) dst[dstOffset + i] = src[srcOffset + i];
  dst[dstOffset + 1] = -dst[dstOffset + 1];
  dst[dstOffset + 2] = -dst[dstOffset + 2];
  dst[dstOffset + 4] = -dst[dstOffset + 4];
  dst[dstOffset + 7] = -dst[dstOffset + 7];
  dst[dstOffset + 10] = -dst[dstOffset + 10];
  dst[dstOffset + 11] = -dst[dstOffset + 11];
}
