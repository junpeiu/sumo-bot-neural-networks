import type { Network, Policy } from '../../src/simulation.ts';
import { conditionalNetwork } from './conditional.ts';
import { withEndgame } from './endgame.ts';
import { blend, dense } from './composition.ts';

// All entries decode to ordinary dense tanh layers. A hidden pair sees the
// original observation and its left/right reflection. Its independently
// trainable turn bias also lets the policy choose a side on a centred start.
export const scale = [2, 5, 4, 1.5, 1.5, 1.2, 2, 2, 1.2, 2, 4, 1.5, 1.2, 1, 1];
const mirror = [1, -1, -1, 1, -1, 1, 1, -1, 1, 1, -1, -1, 1, 1, 1];
export const width = 19;
export type Genome = { pairs: number; genes: number[]; base?: Genome; guest?: Genome; shape?: number[] };

export class Rng {
  next: () => number;
  private spare: number | null = null;
  constructor(seed: number) {
    let state=seed>>>0;
    this.next=()=>{
      // Keep the generator in 32 bits over many millions of ES mutations.
      state=(state+0x6d2b79f5)>>>0;
      let t=Math.imul(state^(state>>>15),state|1);
      t^=t+Math.imul(t^(t>>>7),t|61);
      return ((t^(t>>>14))>>>0)/4294967296;
    };
  }
  int(n: number) { return Math.floor(this.next() * n); }
  between(a: number, b: number) { return a + (b - a) * this.next(); }
  normal(): number {
    if (this.spare !== null) {
      const n = this.spare;
      this.spare = null;
      return n;
    }
    const a = 2 * Math.PI * this.next();
    const r = Math.sqrt(-2 * Math.log(1 - this.next()));
    this.spare = r * Math.sin(a);
    return r * Math.cos(a);
  }
  pick<T>(list: readonly T[]): T { return list[this.int(list.length)]; }
  shuffle<T>(list: T[]): T[] {
    for (let i = list.length - 1; i > 0; i--) {
      const j = this.int(i + 1);
      [list[i], list[j]] = [list[j], list[i]];
    }
    return list;
  }
}

export function initial(pairs: number, rng: Rng): Genome {
  const n = pairs === 0 ? 17 : pairs * width + 2;
  return { pairs, genes: Array.from({ length: n }, (_, i) =>
    rng.normal() * (pairs > 0 && i < n - 2 && i % width < 16 ? 0.38 : 0.7)) };
}

export function decode(genome: Genome): Network {
  const {pairs,genes:g}=genome;
  if (pairs === -3) return conditionalNetwork(genome);
  if (pairs === -4 && genome.base) return withEndgame(decode(genome.base),genome);
  if (pairs === -5) return dense(genome);
  if (pairs === -6) return blend(decode(genome.base!),decode(genome.guest!),genome);
  if (pairs < 0) throw Error('Expected a materialised network');
  if (!pairs) {
    const left = scale.map((v, j) => v * g[j]);
    return { layers: [{ weights: [left, left.map((v, j) => v * mirror[j])],
      biases: [g[15] + g[16], g[15] - g[16]] }] };
  }
  const weights: number[][] = [], biases: number[] = [], left: number[] = [], right: number[] = [];
  for (let i = 0; i < pairs; i++) {
    const k = i * width;
    const row = scale.map((v, j) => v * g[k + j]);
    weights.push(row, row.map((v, j) => v * mirror[j]));
    biases.push(g[k + 15], g[k + 15]);
    const d = g[k + 16], t = g[k + 17], c = g[k + 18];
    left.push((d + c + t) / 2, (d + c - t) / 2);
    right.push((d - c - t) / 2, (d - c + t) / 2);
  }
  const d = g[pairs * width], t = g[pairs * width + 1];
  return { layers: [{ weights, biases }, { weights: [left, right], biases: [d + t, d - t] }] };
}

// Same summation order and tanh as traceNetwork. The fixed input size lets
// V8 avoid a bounds check and a reducer callback for each first-layer weight.
function dot15(w: number[], x: readonly number[], b: number) {
  return b + w[0]*x[0] + w[1]*x[1] + w[2]*x[2] + w[3]*x[3] + w[4]*x[4] +
    w[5]*x[5] + w[6]*x[6] + w[7]*x[7] + w[8]*x[8] + w[9]*x[9] + w[10]*x[10] +
    w[11]*x[11] + w[12]*x[12] + w[13]*x[13] + w[14]*x[14];
}
export function fastPolicy(genome: Genome): Policy {
  const model = decode(genome), first = model.layers[0];
  if (model.layers.length === 1) return x => [
    Math.tanh(dot15(first.weights[0], x, first.biases[0])),
    Math.tanh(dot15(first.weights[1], x, first.biases[1])),
  ];
  if (model.layers.length===3) {
    const middle=model.layers[1],out=model.layers[2],hidden=new Float64Array(first.biases.length);
    const active=middle.weights.map(w=>w.map((v,i)=>v!==0?i:-1).filter(i=>i>=0));
    return x=>{
      for (let i=0;i<hidden.length;i++) hidden[i]=Math.tanh(dot15(first.weights[i],x,first.biases[i]));
      let l=out.biases[0],r=out.biases[1];
      for (let i=0;i<middle.biases.length;i++) {
        let sum=middle.biases[i];
        for (let k=0;k<active[i].length;k++) {
          const j=active[i][k];sum+=middle.weights[i][j]*hidden[j];
        }
        const h=Math.tanh(sum);l+=out.weights[0][i]*h;r+=out.weights[1][i]*h;
      }
      return [Math.tanh(l),Math.tanh(r)];
    };
  }
  if (model.layers.length>3) {
    const rest=model.layers.slice(1).map(layer=>({layer,
      active:layer.weights.map(row=>row.map((w,j)=>w!==0?j:-1).filter(j=>j>=0)),
      buffer:new Float64Array(layer.biases.length)}));
    const firstOut=new Float64Array(first.biases.length);
    return x=>{
      for (let i=0;i<firstOut.length;i++) firstOut[i]=Math.tanh(dot15(first.weights[i],x,first.biases[i]));
      let prev=firstOut;
      for (const {layer,active,buffer} of rest) {
        for (let i=0;i<buffer.length;i++) {
          let sum=layer.biases[i];
          for (const j of active[i]) sum+=layer.weights[i][j]*prev[j];
          buffer[i]=Math.tanh(sum);
        }
        prev=buffer;
      }
      return [prev[0],prev[1]];
    };
  }
  const out = model.layers[1];
  return x => {
    let l = out.biases[0], r = out.biases[1];
    for (let i = 0; i < first.weights.length; i++) {
      const h = Math.tanh(dot15(first.weights[i], x, first.biases[i]));
      l += out.weights[0][i] * h;
      r += out.weights[1][i] * h;
    }
    return [Math.tanh(l), Math.tanh(r)];
  };
}

// A permanently diverse pool of our own random linear networks. Sample the
// tracking, damping and centre-seeking coefficients over broad ranges.
export function randomSparring(rng: Rng, mode: number): Genome {
  const net = initial(0, rng), g = net.genes;
  for (let i = 0; i < g.length; i++) g[i] *= 0.24;
  const tracking = rng.between(2, 45);
  g[7] = -tracking / scale[7];
  g[2] = tracking * rng.between(0.02, 0.27) * 10 / scale[2];
  g[8] += rng.between(0.6, 7) / scale[8];
  g[15] += rng.between(-1.2, 4.5);
  g[10] -= tracking * rng.between(-0.12, 0.32);
  g[16] += rng.normal() * 0.9;
  if (mode === 1) {
    g[4] -= rng.between(1, 10);
    g[5] += rng.between(0.4, 3);
  } else if (mode === 2) {
    g[16] += tracking * rng.between(-0.48, 0.48);
    g[6] += rng.between(-5, 4);
  } else if (mode === 3) {
    g[7] *= 0.06;
    g[2] *= 0.05;
    g[10] *= 0.05;
    g[15] += rng.between(2, 7);
  }
  return net;
}

export { mirror };
