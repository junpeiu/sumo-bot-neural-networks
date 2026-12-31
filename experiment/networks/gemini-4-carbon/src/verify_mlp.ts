import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { fileURLToPath } from 'node:url';
import { Simulation, POLICIES, networkPolicy } from '../../../src/simulation.ts';
import { FastMLP, createRng } from './mlp.ts';

if (!isMainThread) {
  const { params, sizes, numMatches, startSeed } = workerData as {
    params: Float64Array;
    sizes: number[];
    numMatches: number;
    startSeed: number;
  };
  const mlp = new FastMLP(sizes, true);
  mlp.setParams(params);
  const policy = mlp.asPolicy();
  let totalTicks = 0;
  for (let i = 0; i < numMatches; i++) {
    const sim = new Simulation(startSeed + i, 2);
    const opp = i % 2 === 0 ? POLICIES.Guardian : POLICIES.Circler;
    const pols = i % 2 === 0 ? [policy, opp] : [opp, policy];
    while (!sim.done) sim.step(pols);
    totalTicks += sim.tick;
  }
  parentPort!.postMessage({ totalTicks, numMatches });
  process.exit(0);
}

async function main() {
  const rng = createRng(790000001);

  // 1. Bit-exact equivalence check with networkPolicy
  const actor = new FastMLP([15, 128, 128, 64, 2], true, rng, 0.5);
  const jsonStr = JSON.stringify(actor.toNetworkJson());
  const parsed = JSON.parse(jsonStr);
  const officialPolicy = networkPolicy(parsed);
  const reloaded = FastMLP.fromNetworkJson(parsed);

  const simTest = new Simulation(790000042, 2);
  let maxDiff = 0;
  for (let t = 0; t < 60; t++) {
    const obs = simTest.observe(0);
    const aRef = officialPolicy(obs);
    const aFast = reloaded.asPolicy()(obs);
    maxDiff = Math.max(maxDiff, Math.abs(aRef[0] - aFast[0]), Math.abs(aRef[1] - aFast[1]));
    simTest.step([officialPolicy, POLICIES.Charger]);
  }
  console.log(`[Check 1] Max diff vs networkPolicy: ${maxDiff} (exact zero: ${maxDiff === 0})`);
  if (maxDiff > 1e-15) throw new Error(`Mismatch with networkPolicy: ${maxDiff}`);

  // 2. Finite-difference gradient check for tanhFinal=true and tanhFinal=false
  for (const tanhFinal of [true, false]) {
    const net = new FastMLP([15, 16, 12, 2], tanhFinal, rng, 0.8);
    const obs = Float64Array.from({ length: 15 }, () => rng() * 2 - 1);
    const target = [0.35, -0.62];
    const acts = net.sizes.map((s) => new Float64Array(s));
    const deltas = net.sizes.slice(1).map((s) => new Float64Array(s));
    const gradW = net.weights.map((w) => new Float64Array(w.length));
    const gradB = net.biases.map((b) => new Float64Array(b.length));

    const out = net.forwardTrace(obs, 0, acts);
    // L = 0.5 * sum_i (out[i] - target[i])^2 => dL/dout[i] = out[i] - target[i]
    const dOut = [out[0] - target[0], out[1] - target[1]];
    net.backwardAccum(acts, dOut, gradW, gradB, deltas);

    const eps = 1e-6;
    let maxGradErr = 0;
    for (let l = 0; l < net.numLayers; l++) {
      for (let i = 0; i < net.weights[l].length; i++) {
        const orig = net.weights[l][i];
        net.weights[l][i] = orig + eps;
        const oPlus = net.forward(obs);
        const lPlus = 0.5 * ((oPlus[0] - target[0]) ** 2 + (oPlus[1] - target[1]) ** 2);
        net.weights[l][i] = orig - eps;
        const oMinus = net.forward(obs);
        const lMinus = 0.5 * ((oMinus[0] - target[0]) ** 2 + (oMinus[1] - target[1]) ** 2);
        net.weights[l][i] = orig;
        const numGrad = (lPlus - lMinus) / (2 * eps);
        maxGradErr = Math.max(maxGradErr, Math.abs(numGrad - gradW[l][i]));
      }
      for (let i = 0; i < net.biases[l].length; i++) {
        const orig = net.biases[l][i];
        net.biases[l][i] = orig + eps;
        const oPlus = net.forward(obs);
        const lPlus = 0.5 * ((oPlus[0] - target[0]) ** 2 + (oPlus[1] - target[1]) ** 2);
        net.biases[l][i] = orig - eps;
        const oMinus = net.forward(obs);
        const lMinus = 0.5 * ((oMinus[0] - target[0]) ** 2 + (oMinus[1] - target[1]) ** 2);
        net.biases[l][i] = orig;
        const numGrad = (lPlus - lMinus) / (2 * eps);
        maxGradErr = Math.max(maxGradErr, Math.abs(numGrad - gradB[l][i]));
      }
    }
    console.log(`[Check 2] Grad check (tanhFinal=${tanhFinal}): maxErr=${maxGradErr.toExponential(3)}`);
    if (maxGradErr > 1e-8) throw new Error(`Gradient check failed: ${maxGradErr}`);
  }

  // 3. Benchmark backprop speed & rollout speed across architectures
  for (const arch of [
    [15, 128, 128, 64, 2],
    [15, 192, 192, 96, 2],
    [15, 256, 256, 128, 2],
  ]) {
    const net = new FastMLP(arch, true, rng, 0.3);
    const acts = net.sizes.map((s) => new Float64Array(s));
    const deltas = net.sizes.slice(1).map((s) => new Float64Array(s));
    const gradW = net.weights.map((w) => new Float64Array(w.length));
    const gradB = net.biases.map((b) => new Float64Array(b.length));
    const batch = 8192;
    const obsBuf = Float64Array.from({ length: batch * 15 }, () => rng() * 2 - 1);
    const dOut = [0.1, -0.2];

    const t0 = performance.now();
    for (let i = 0; i < batch; i++) {
      net.forwardTrace(obsBuf, i * 15, acts);
      net.backwardAccum(acts, dOut, gradW, gradB, deltas);
    }
    const dtBp = (performance.now() - t0) / 1000;

    // 10-worker rollout benchmark (200 matches per worker = 2000 matches)
    const numWorkers = 10;
    const matchesPerWorker = 200;
    const params = net.getParams();
    const tW0 = performance.now();
    const results = await Promise.all(
      Array.from({ length: numWorkers }, (_, w) => {
        return new Promise<{ totalTicks: number; numMatches: number }>((resolve, reject) => {
          const worker = new Worker(fileURLToPath(import.meta.url), {
            execArgv: process.execArgv,
            workerData: {
              params,
              sizes: arch,
              numMatches: matchesPerWorker,
              startSeed: 790010000 + w * 10000,
            },
          });
          worker.on('message', resolve);
          worker.on('error', reject);
        });
      }),
    );
    const dtW = (performance.now() - tW0) / 1000;
    const totalMatches = results.reduce((s, r) => s + r.numMatches, 0);
    const totalTicks = results.reduce((s, r) => s + r.totalTicks, 0);
    console.log(
      `[Bench ${arch.join('-')}] weights=${net.totalWeights} | backprop=${Math.round(batch / dtBp).toLocaleString()} samples/s | 10-worker rollout=${Math.round(totalMatches / dtW).toLocaleString()} matches/s (${Math.round(totalTicks / 3 / dtW).toLocaleString()} decisions/s)`,
    );
  }
}

main();
