import { Simulation, POLICIES, networkPolicy } from '../../../src/simulation';
import {
  BUILTIN_NAMES,
  BUILTIN_POLICIES,
  DenseNet,
  FastRng,
  FastSim,
  expandSymFlat,
  initXavierFlat,
  mirrorObs,
  symParamCount,
} from './sim.ts';

function verifyExact(): void {
  const rng = new FastRng(12345);
  const sizes = [15, 32, 32, 2];
  const netA = DenseNet.fromFlat(sizes, initXavierFlat(sizes, false, rng, 1.0));
  const netB = DenseNet.fromFlat(sizes, initXavierFlat(sizes, false, rng, 1.0));
  const polA = networkPolicy(netA.toJSON());
  const polB = networkPolicy(netB.toJSON());
  const fastExactA = { act: (o: Float64Array, out: Float64Array, off: number) => netA.actExact(o, out, off) };
  const fastExactB = { act: (o: Float64Array, out: Float64Array, off: number) => netB.actExact(o, out, off) };

  const fsim = new FastSim();
  let maxStateDiff = 0;
  let mismatches = 0;
  let totalTicks = 0;

  // Test netA vs netB across 40 training seeds
  for (let i = 0; i < 40; i++) {
    const seed = 820000000 + i * 17;
    const ref = new Simulation(seed, 2);
    fsim.reset(seed);
    while (!ref.done && !fsim.done) {
      if (ref.tick % 3 === 0) {
        fsim.observeBoth();
        const ro0 = ref.observe(0);
        const ro1 = ref.observe(1);
        for (let k = 0; k < 15; k++) {
          const d0 = Math.abs(ro0[k] - fsim.obs0[k]);
          const d1 = Math.abs(ro1[k] - fsim.obs1[k]);
          if (d0 > maxStateDiff) maxStateDiff = d0;
          if (d1 > maxStateDiff) maxStateDiff = d1;
        }
        fastExactA.act(fsim.obs0, fsim.actBuf, 0);
        fastExactB.act(fsim.obs1, fsim.actBuf, 2);
        fsim.act0L = fsim.actBuf[0];
        fsim.act0R = fsim.actBuf[1];
        fsim.act1L = fsim.actBuf[2];
        fsim.act1R = fsim.actBuf[3];
      }
      ref.step([polA, polB]);
      fsim.stepPhysicsTick();
      totalTicks++;
      const diffs = [
        Math.abs(ref.bots[0].x - fsim.x0),
        Math.abs(ref.bots[0].y - fsim.y0),
        Math.abs(ref.bots[0].vx - fsim.vx0),
        Math.abs(ref.bots[0].vy - fsim.vy0),
        Math.abs(ref.bots[0].angle - fsim.a0),
        Math.abs(ref.bots[1].x - fsim.x1),
        Math.abs(ref.bots[1].y - fsim.y1),
        Math.abs(ref.radius - fsim.radius),
      ];
      for (const d of diffs) if (d > maxStateDiff) maxStateDiff = d;
    }
    const refW = ref.winner ?? -1;
    if (ref.done !== fsim.done || ref.tick !== fsim.tick || refW !== fsim.winner) {
      mismatches++;
      console.error(`Mismatch seed=${seed}: ref=(${refW},${ref.tick}) fast=(${fsim.winner},${fsim.tick})`);
    }
  }

  // Test all builtin policies pairwise
  for (const n0 of BUILTIN_NAMES) {
    for (const n1 of BUILTIN_NAMES) {
      const seed = 820001000;
      const ref = new Simulation(seed, 2);
      while (!ref.done) ref.step([POLICIES[n0], POLICIES[n1]]);
      const res = fsim.runMatch(seed, BUILTIN_POLICIES[n0], BUILTIN_POLICIES[n1]);
      if ((ref.winner ?? -1) !== res.winner || ref.tick !== res.ticks) {
        mismatches++;
        console.error(`Builtin mismatch ${n0} vs ${n1}: ref=(${ref.winner},${ref.tick}) fast=(${res.winner},${res.ticks})`);
      }
    }
  }

  console.log(`Exact check: ticks=${totalTicks}, maxDiff=${maxStateDiff.toExponential(3)}, mismatches=${mismatches}`);
  if (mismatches > 0 || maxStateDiff > 1e-6) process.exit(1);

  // Verify Z2 symmetry
  const symSizes = [15, 48, 32, 2];
  const symFlat = initXavierFlat(symSizes, true, rng, 1.0);
  const symNet = expandSymFlat(symSizes, symFlat);
  const symPol = networkPolicy(symNet.toJSON()); // validate with official loader
  const obs = new Float64Array(15);
  const mobs = new Float64Array(15);
  const out1 = new Float64Array(2);
  const out2 = new Float64Array(2);
  let maxSymErr = 0;
  for (let t = 0; t < 200; t++) {
    for (let k = 0; k < 15; k++) obs[k] = rng.next() * 2 - 1;
    mirrorObs(obs, mobs);
    symNet.act(obs, out1, 0);
    symNet.act(mobs, out2, 0);
    const e = Math.max(Math.abs(out1[0] - out2[1]), Math.abs(out1[1] - out2[0]));
    if (e > maxSymErr) maxSymErr = e;
    const pOut = symPol(Array.from(obs));
    const pe = Math.max(Math.abs(pOut[0] - out1[0]), Math.abs(pOut[1] - out1[1]));
    if (pe > 1e-12) {
      console.error(`networkPolicy mismatch: ${pe}`);
      process.exit(1);
    }
  }
  console.log(`Z2 symmetry check: sizes=${symSizes.join('-')}, symParams=${symParamCount(symSizes)}, fullParams=${symNet.totalParams}, maxSymErr=${maxSymErr.toExponential(3)}`);
  if (maxSymErr > 1e-12) process.exit(1);
}

function benchmark(): void {
  const rng = new FastRng(99);
  const fsim = new FastSim();
  const res = { winner: -1, ticks: 0, r0: 0, r1: 0, radius: 0, reason: 0 };

  for (const sizes of [
    [15, 32, 32, 2],
    [15, 48, 48, 2],
    [15, 64, 64, 2],
    [15, 96, 96, 2],
    [15, 64, 64, 64, 2],
  ]) {
    const net0 = DenseNet.fromFlat(sizes, initXavierFlat(sizes, false, rng, 0.5));
    const net1 = DenseNet.fromFlat(sizes, initXavierFlat(sizes, false, rng, 0.5));
    // Warmup
    for (let i = 0; i < 20; i++) fsim.runMatch(820002000 + i, net0, net1, res);
    const t0 = performance.now();
    let ticks = 0;
    const N = 200;
    for (let i = 0; i < N; i++) {
      fsim.runMatch(820003000 + i, net0, net1, res);
      ticks += res.ticks;
    }
    const dt = (performance.now() - t0) / 1000;
    console.log(
      `Arch ${sizes.join('-')} (${net0.totalWeights}w): ${(N / dt).toFixed(0)} games/s, ${(ticks / 1e6 / dt).toFixed(2)}M ticks/s, ${(ticks / 3 / dt).toFixed(0)} dec/s (1 core, net vs net)`,
    );
  }
}

verifyExact();
benchmark();
