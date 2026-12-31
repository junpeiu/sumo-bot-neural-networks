import { Simulation, POLICIES, type Policy } from '../../src/simulation.ts';
import { FastNet, gaussian, mulberry32 } from './fastnn.ts';
import { mirrorAct, mirrorObs } from './teacher.ts';

export type Sample = { obs: Float64Array; act: Float64Array };

export function collectTeacherData(
  teacher: Policy,
  seeds: number[],
  opponents: Policy[],
  stride = 2,
): Sample[] {
  const data: Sample[] = [];
  const record = (obs: number[], act: readonly [number, number] | number[]) => {
    data.push({ obs: Float64Array.from(obs), act: Float64Array.from([act[0], act[1]]) });
    const mo = mirrorObs(obs);
    const ma = mirrorAct([act[0], act[1]]);
    data.push({ obs: Float64Array.from(mo), act: Float64Array.from([ma[0], ma[1]]) });
  };

  for (const seed of seeds) {
    for (const opp of opponents) {
      for (const swap of [false, true]) {
        const sim = new Simulation(seed);
        const policies: Policy[] = swap
          ? [opp, (obs) => { const a = teacher(obs); if (sim.tick % stride === 0) record(obs, a); return a; }]
          : [(obs) => { const a = teacher(obs); if (sim.tick % stride === 0) record(obs, a); return a; }, opp];
        while (!sim.done) sim.step(policies);
      }
    }
  }
  return data;
}

export function collectDagger(
  net: FastNet,
  teacher: Policy,
  seeds: number[],
  opponents: Policy[],
  stride = 2,
): Sample[] {
  const data: Sample[] = [];
  const runner: Policy = (obs) => {
    const y = net.act(obs);
    return y;
  };
  for (const seed of seeds) {
    for (const opp of opponents) {
      for (const swap of [false, true]) {
        const sim = new Simulation(seed);
        const me: Policy = (obs) => {
          if (sim.tick % stride === 0) {
            const label = teacher(obs);
            data.push({ obs: Float64Array.from(obs), act: Float64Array.from([label[0], label[1]]) });
            const mo = mirrorObs(obs);
            const ma = mirrorAct(label);
            data.push({ obs: Float64Array.from(mo), act: Float64Array.from([ma[0], ma[1]]) });
          }
          return runner(obs);
        };
        const policies: Policy[] = swap ? [opp, me] : [me, opp];
        while (!sim.done) sim.step(policies);
      }
    }
  }
  return data;
}

type AdamState = { mW: Float64Array[]; vW: Float64Array[]; mB: Float64Array[]; vB: Float64Array[]; t: number };

function zerosLike(net: FastNet): AdamState {
  return {
    mW: net.weights.map(w => new Float64Array(w.length)),
    vW: net.weights.map(w => new Float64Array(w.length)),
    mB: net.biases.map(b => new Float64Array(b.length)),
    vB: net.biases.map(b => new Float64Array(b.length)),
    t: 0,
  };
}

export function trainSupervised(
  net: FastNet,
  data: Sample[],
  opts: { epochs: number; batch: number; lr: number; rng: () => number; l2?: number },
): number {
  const adam = zerosLike(net);
  const l2 = opts.l2 ?? 1e-6;
  const beta1 = 0.9, beta2 = 0.999, eps = 1e-8;
  const zs = net.sizes.slice(1).map(n => new Float64Array(n));
  const acts = net.sizes.map(n => new Float64Array(n));
  const dActs = net.sizes.map(n => new Float64Array(n));
  const gW = net.weights.map(w => new Float64Array(w.length));
  const gB = net.biases.map(b => new Float64Array(b.length));
  let lastLoss = 0;

  const idx = data.map((_, i) => i);

  for (let epoch = 0; epoch < opts.epochs; epoch++) {
    for (let i = idx.length - 1; i > 0; i--) {
      const j = Math.floor(opts.rng() * (i + 1));
      const tmp = idx[i]; idx[i] = idx[j]; idx[j] = tmp;
    }
    let lossSum = 0, seen = 0;
    for (let start = 0; start < idx.length; start += opts.batch) {
      const end = Math.min(idx.length, start + opts.batch);
      for (let l = 0; l < gW.length; l++) { gW[l].fill(0); gB[l].fill(0); }
      const nBatch = end - start;
      for (let k = start; k < end; k++) {
        const sample = data[idx[k]];
        acts[0].set(sample.obs);
        for (let l = 0; l < net.weights.length; l++) {
          const inn = net.sizes[l], out = net.sizes[l + 1];
          const w = net.weights[l], b = net.biases[l];
          for (let o = 0; o < out; o++) {
            let sum = b[o];
            const row = o * inn;
            for (let i = 0; i < inn; i++) sum += w[row + i] * acts[l][i];
            zs[l][o] = sum;
            acts[l + 1][o] = Math.tanh(sum);
          }
        }
        const outL = net.weights.length;
        const y = acts[outL];
        for (let o = 0; o < 2; o++) {
          const err = y[o] - sample.act[o];
          lossSum += err * err;
          dActs[outL][o] = (2 * err) / 2;
        }
        seen++;
        for (let l = net.weights.length - 1; l >= 0; l--) {
          const inn = net.sizes[l], out = net.sizes[l + 1];
          const w = net.weights[l];
          dActs[l].fill(0);
          for (let o = 0; o < out; o++) {
            const a = acts[l + 1][o];
            const dz = dActs[l + 1][o] * (1 - a * a);
            gB[l][o] += dz;
            const row = o * inn;
            for (let i = 0; i < inn; i++) {
              gW[l][row + i] += dz * acts[l][i];
              dActs[l][i] += w[row + i] * dz;
            }
          }
        }
      }
      adam.t++;
      const bc1 = 1 - beta1 ** adam.t;
      const bc2 = 1 - beta2 ** adam.t;
      for (let l = 0; l < net.weights.length; l++) {
        for (let i = 0; i < net.weights[l].length; i++) {
          const g = gW[l][i] / nBatch + l2 * net.weights[l][i];
          adam.mW[l][i] = beta1 * adam.mW[l][i] + (1 - beta1) * g;
          adam.vW[l][i] = beta2 * adam.vW[l][i] + (1 - beta2) * g * g;
          net.weights[l][i] -= opts.lr * (adam.mW[l][i] / bc1) / (Math.sqrt(adam.vW[l][i] / bc2) + eps);
        }
        for (let i = 0; i < net.biases[l].length; i++) {
          const g = gB[l][i] / nBatch;
          adam.mB[l][i] = beta1 * adam.mB[l][i] + (1 - beta1) * g;
          adam.vB[l][i] = beta2 * adam.vB[l][i] + (1 - beta2) * g * g;
          net.biases[l][i] -= opts.lr * (adam.mB[l][i] / bc1) / (Math.sqrt(adam.vB[l][i] / bc2) + eps);
        }
      }
    }
    lastLoss = lossSum / Math.max(1, seen);
  }
  return lastLoss;
}

export function mutateNet(src: FastNet, rng: () => number, sigma: number, prob = 1): FastNet {
  const c = src.clone();
  for (let l = 0; l < c.weights.length; l++) {
    for (let i = 0; i < c.weights[l].length; i++) {
      if (rng() < prob) c.weights[l][i] += gaussian(rng) * sigma;
    }
    for (let i = 0; i < c.biases[l].length; i++) {
      if (rng() < prob) c.biases[l][i] += gaussian(rng) * sigma * 0.5;
    }
  }
  return c;
}

export function practiceOpponents(): Policy[] {
  return [POLICIES.Dummy, POLICIES.Charger, POLICIES.Circler, POLICIES.Guardian];
}

export { mulberry32 };
