import type { Network } from '../../src/simulation.ts';

export type LayerSpec = number[];

export class FastNet {
  readonly sizes: number[];
  readonly weights: Float64Array[];
  readonly biases: Float64Array[];
  readonly acts: Float64Array[];

  constructor(sizes: number[]) {
    if (sizes.length < 2) throw Error('Need input and output sizes');
    this.sizes = sizes.slice();
    this.weights = [];
    this.biases = [];
    this.acts = sizes.map(n => new Float64Array(n));
    for (let i = 1; i < sizes.length; i++) {
      this.weights.push(new Float64Array(sizes[i] * sizes[i - 1]));
      this.biases.push(new Float64Array(sizes[i]));
    }
  }

  paramCount(): number {
    let n = 0;
    for (let i = 0; i < this.weights.length; i++) n += this.weights[i].length + this.biases[i].length;
    return n;
  }

  clone(): FastNet {
    const c = new FastNet(this.sizes);
    for (let i = 0; i < this.weights.length; i++) {
      c.weights[i].set(this.weights[i]);
      c.biases[i].set(this.biases[i]);
    }
    return c;
  }

  copyFrom(other: FastNet) {
    for (let i = 0; i < this.weights.length; i++) {
      this.weights[i].set(other.weights[i]);
      this.biases[i].set(other.biases[i]);
    }
  }

  randomize(rng: () => number) {
    for (let l = 0; l < this.weights.length; l++) {
      const inn = this.sizes[l], out = this.sizes[l + 1];
      const scale = Math.sqrt(2 / inn);
      const w = this.weights[l];
      for (let i = 0; i < w.length; i++) w[i] = (rng() * 2 - 1) * scale;
      this.biases[l].fill(0);
      void out;
    }
  }

  forward(obs: readonly number[]): Float64Array {
    const a0 = this.acts[0];
    for (let i = 0; i < a0.length; i++) a0[i] = obs[i];
    for (let l = 0; l < this.weights.length; l++) {
      const inn = this.sizes[l], out = this.sizes[l + 1];
      const src = this.acts[l], dst = this.acts[l + 1];
      const w = this.weights[l], b = this.biases[l];
      for (let o = 0; o < out; o++) {
        let sum = b[o];
        const row = o * inn;
        for (let i = 0; i < inn; i++) sum += w[row + i] * src[i];
        dst[o] = Math.tanh(sum);
      }
    }
    return this.acts[this.acts.length - 1];
  }

  act(obs: readonly number[]): [number, number] {
    const y = this.forward(obs);
    return [y[0], y[1]];
  }

  toJSON(): Network {
    const layers = [];
    for (let l = 0; l < this.weights.length; l++) {
      const inn = this.sizes[l], out = this.sizes[l + 1];
      const weights: number[][] = [];
      for (let o = 0; o < out; o++) {
        const row: number[] = [];
        const base = o * inn;
        for (let i = 0; i < inn; i++) row.push(this.weights[l][base + i]);
        weights.push(row);
      }
      layers.push({ weights, biases: Array.from(this.biases[l]) });
    }
    return { layers };
  }

  static fromJSON(model: Network): FastNet {
    const sizes = [model.layers[0].weights[0].length];
    for (const layer of model.layers) sizes.push(layer.biases.length);
    const net = new FastNet(sizes);
    for (let l = 0; l < model.layers.length; l++) {
      const layer = model.layers[l];
      const inn = sizes[l], out = sizes[l + 1];
      for (let o = 0; o < out; o++) {
        net.biases[l][o] = layer.biases[o];
        for (let i = 0; i < inn; i++) net.weights[l][o * inn + i] = layer.weights[o][i];
      }
    }
    return net;
  }

  getFlat(): Float64Array {
    const flat = new Float64Array(this.paramCount());
    let k = 0;
    for (let l = 0; l < this.weights.length; l++) {
      flat.set(this.weights[l], k); k += this.weights[l].length;
      flat.set(this.biases[l], k); k += this.biases[l].length;
    }
    return flat;
  }

  setFlat(flat: Float64Array) {
    let k = 0;
    for (let l = 0; l < this.weights.length; l++) {
      this.weights[l].set(flat.subarray(k, k + this.weights[l].length)); k += this.weights[l].length;
      this.biases[l].set(flat.subarray(k, k + this.biases[l].length)); k += this.biases[l].length;
    }
  }
}

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a += 0x6D2B79F5;
    let t = a;
    t = Math.imul(t ^ t >>> 15, t | 1);
    t ^= t + Math.imul(t ^ t >>> 7, t | 61);
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  };
}

export function gaussian(rng: () => number): number {
  let u = 0, v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}
