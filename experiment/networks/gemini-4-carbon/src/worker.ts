import { parentPort } from 'node:worker_threads';
import { Simulation, POLICIES, RULES, clamp, ringRadius, type Action, type Policy } from '../../../src/simulation.ts';
import { FastMLP, createRng, randn, mirrorObservationInto } from './mlp.ts';
import {
  CRITIC_DIM,
  buildCriticFeaturesInto,
  mirrorCriticFeaturesInto,
  computePotential,
  computeStepAuxiliaryReward,
  computeTerminalReward,
  type ArchetypeId,
} from './features.ts';
import { assertTrainingSeed, assertNotForbidden } from './seeds.ts';
import type {
  WorkerRequest,
  RolloutRequest,
  RolloutResponse,
  SetPpoShardRequest,
  PpoGradRequest,
  PpoGradResponse,
  EvalMatchesRequest,
  EvalMatchesResponse,
  EvalFitnessRequest,
  EvalFitnessResponse,
  CandidateFitnessSummary,
  AgentRolloutChunk,
  MatchStatRecord,
  EvalTaskResult,
} from './protocol.ts';

const LOG_2PI = Math.log(2.0 * Math.PI);
const DUMMY_POLICIES: Policy[] = [() => [0, 0], () => [0, 0]];

interface WorkerAgentCache {
  actor: FastMLP;
  critic: FastMLP;
  logStd: [number, number];
  archetype: ArchetypeId;
}

const agentCache = new Map<number, WorkerAgentCache>();
const hofCache = new Map<string, FastMLP>();

// Cached PPO shard on this worker for multi-epoch minibatch gradient passes
let ppoShard: {
  actor: FastMLP;
  critic: FastMLP;
  steps: number;
  obs: Float64Array;
  criticObs: Float64Array;
  actRaw: Float64Array;
  oldLogProb: Float64Array;
  adv: Float64Array;
  ret: Float64Array;
  actorGradW: Float64Array[];
  actorGradB: Float64Array[];
  criticGradW: Float64Array[];
  criticGradB: Float64Array[];
} | null = null;

function gaussianLogProb2D(
  a0: number,
  a1: number,
  m0: number,
  m1: number,
  logStd0: number,
  logStd1: number,
  invVar0: number,
  invVar1: number,
): number {
  const d0 = a0 - m0;
  const d1 = a1 - m1;
  return -0.5 * (d0 * d0 * invVar0 + d1 * d1 * invVar1) - logStd0 - logStd1 - LOG_2PI;
}

class TrajectoryGrowBuffer {
  steps = 0;
  capacity = 2048;
  obs = new Float64Array(2048 * 15);
  criticObs = new Float64Array(2048 * CRITIC_DIM);
  actRaw = new Float64Array(2048 * 2);
  oldLogProb = new Float64Array(2048);
  adv = new Float64Array(2048);
  ret = new Float64Array(2048);

  reset(): void {
    this.steps = 0;
  }

  private ensureCapacity(extra: number): void {
    if (this.steps + extra <= this.capacity) return;
    let nextCap = this.capacity * 2;
    while (nextCap < this.steps + extra) nextCap *= 2;
    const grow = (old: Float64Array, stride: number) => {
      const next = new Float64Array(nextCap * stride);
      next.set(old.subarray(0, this.steps * stride));
      return next;
    };
    this.obs = grow(this.obs, 15);
    this.criticObs = grow(this.criticObs, CRITIC_DIM);
    this.actRaw = grow(this.actRaw, 2);
    this.oldLogProb = grow(this.oldLogProb, 1);
    this.adv = grow(this.adv, 1);
    this.ret = grow(this.ret, 1);
    this.capacity = nextCap;
  }

  appendEpisode(
    epSteps: number,
    epObs: Float64Array,
    epCriticObs: Float64Array,
    epActRaw: Float64Array,
    epLogProb: Float64Array,
    epValues: Float64Array,
    epPotentials: Float64Array,
    epAuxRewards: Float64Array,
    terminalReward: number,
    gamma: number,
    gaeLambda: number,
  ): void {
    if (epSteps === 0) return;
    this.ensureCapacity(epSteps);
    const base = this.steps;

    this.obs.set(epObs.subarray(0, epSteps * 15), base * 15);
    this.criticObs.set(epCriticObs.subarray(0, epSteps * CRITIC_DIM), base * CRITIC_DIM);
    this.actRaw.set(epActRaw.subarray(0, epSteps * 2), base * 2);
    this.oldLogProb.set(epLogProb.subarray(0, epSteps), base);

    let gae = 0;
    for (let t = epSteps - 1; t >= 0; t--) {
      const isLast = t === epSteps - 1;
      const nextPhi = isLast ? 0 : epPotentials[t + 1];
      const nextVal = isLast ? 0 : epValues[t + 1];
      const r =
        epAuxRewards[t] +
        (isLast ? terminalReward : 0) +
        gamma * nextPhi -
        epPotentials[t];
      const delta = r + gamma * nextVal - epValues[t];
      gae = delta + gamma * gaeLambda * (isLast ? 0 : gae);
      this.adv[base + t] = gae;
      this.ret[base + t] = gae + epValues[t];
    }
    this.steps += epSteps;
  }

  exportChunk(agentIdx: number): AgentRolloutChunk {
    const n = this.steps;
    return {
      agentIdx,
      steps: n,
      obs: this.obs.slice(0, n * 15),
      criticObs: this.criticObs.slice(0, n * CRITIC_DIM),
      actRaw: this.actRaw.slice(0, n * 2),
      oldLogProb: this.oldLogProb.slice(0, n),
      adv: this.adv.slice(0, n),
      ret: this.ret.slice(0, n),
    };
  }
}

const agentBuffers = new Map<number, TrajectoryGrowBuffer>();

// Reusable single-episode scratch buffers (max 905 decisions per 45s match)
const MAX_EP_STEPS = 920;
const epScratch = [0, 1].map(() => ({
  obs: new Float64Array(MAX_EP_STEPS * 15),
  criticObs: new Float64Array(MAX_EP_STEPS * CRITIC_DIM),
  actRaw: new Float64Array(MAX_EP_STEPS * 2),
  logProb: new Float64Array(MAX_EP_STEPS),
  values: new Float64Array(MAX_EP_STEPS),
  potentials: new Float64Array(MAX_EP_STEPS),
  auxRewards: new Float64Array(MAX_EP_STEPS),
}));

function applyEndgameCurriculum(sim: Simulation, rng: () => number): void {
  // Multiple of 3 in [1560, 2127] => t in [26.0s, 35.45s]
  const startTick = 3 * (520 + Math.floor(rng() * 190));
  sim.tick = startTick;
  sim.radius = ringRadius(sim.time);
  const R = sim.radius;

  if (rng() < 0.42) {
    // Close scramble / radial clinch setup
    const midAngle = rng() * Math.PI * 2;
    const midR = (0.12 + 0.50 * rng()) * R;
    const mx = Math.cos(midAngle) * midR;
    const my = Math.sin(midAngle) * midR;
    const sep = 0.88 + 0.45 * rng();
    const axisAngle = midAngle + (rng() - 0.5) * 1.4;
    const dx = Math.cos(axisAngle) * (sep * 0.5);
    const dy = Math.sin(axisAngle) * (sep * 0.5);

    const b0 = sim.bots[0];
    const b1 = sim.bots[1];
    b0.x = mx - dx;
    b0.y = my - dy;
    b1.x = mx + dx;
    b1.y = my + dy;
    // Clamp safely inside ring
    for (const b of sim.bots) {
      const d = Math.hypot(b.x, b.y);
      if (d > R - 0.35) {
        const scale = (R - 0.35) / d;
        b.x *= scale;
        b.y *= scale;
      }
    }
    const to1 = Math.atan2(b1.y - b0.y, b1.x - b0.x);
    b0.angle = to1 + (rng() - 0.5) * 0.7;
    b1.angle = to1 + Math.PI + (rng() - 0.5) * 0.7;
    b0.vx = (rng() - 0.5) * 1.2;
    b0.vy = (rng() - 0.5) * 1.2;
    b1.vx = (rng() - 0.5) * 1.2;
    b1.vy = (rng() - 0.5) * 1.2;
    b0.omega = (rng() - 0.5) * 2.0;
    b1.omega = (rng() - 0.5) * 2.0;
  } else {
    // General late-game separated setup
    const baseAngle = rng() * Math.PI * 2;
    const r0 = (0.18 + 0.54 * rng()) * R;
    const r1 = (0.18 + 0.54 * rng()) * R;
    const sepAngle = Math.PI * (0.55 + 0.9 * rng());
    const b0 = sim.bots[0];
    const b1 = sim.bots[1];
    b0.x = Math.cos(baseAngle) * r0;
    b0.y = Math.sin(baseAngle) * r0;
    b1.x = Math.cos(baseAngle + sepAngle) * r1;
    b1.y = Math.sin(baseAngle + sepAngle) * r1;
    if (Math.hypot(b1.x - b0.x, b1.y - b0.y) < 0.92) {
      b1.x = -b0.x;
      b1.y = -b0.y;
    }
    b0.angle = Math.atan2(b1.y - b0.y, b1.x - b0.x) + (rng() - 0.5) * 1.2;
    b1.angle = Math.atan2(b0.y - b1.y, b0.x - b1.x) + (rng() - 0.5) * 1.2;
    b0.vx = (rng() - 0.5) * 2.4;
    b0.vy = (rng() - 0.5) * 2.4;
    b1.vx = (rng() - 0.5) * 2.4;
    b1.vy = (rng() - 0.5) * 2.4;
    b0.omega = (rng() - 0.5) * 3.0;
    b1.omega = (rng() - 0.5) * 3.0;
  }
}

function handleRollout(req: RolloutRequest): RolloutResponse {
  for (const ag of req.agents) {
    let cached = agentCache.get(ag.agentIdx);
    if (!cached || cached.actor.totalParams !== ag.actorParams.length) {
      cached = {
        actor: new FastMLP(ag.actorSizes, true),
        critic: new FastMLP(ag.criticSizes, false),
        logStd: [ag.logStd[0], ag.logStd[1]],
        archetype: ag.archetype,
      };
      agentCache.set(ag.agentIdx, cached);
    }
    cached.actor.setParams(ag.actorParams);
    cached.critic.setParams(ag.criticParams);
    cached.logStd = [ag.logStd[0], ag.logStd[1]];
    cached.archetype = ag.archetype;

    let buf = agentBuffers.get(ag.agentIdx);
    if (!buf) {
      buf = new TrajectoryGrowBuffer();
      agentBuffers.set(ag.agentIdx, buf);
    }
    buf.reset();
  }

  for (const hof of req.newHofEntries) {
    const mlp = new FastMLP(hof.sizes, true);
    mlp.setParams(hof.params);
    hofCache.set(hof.hofId, mlp);
  }

  const stats: MatchStatRecord[] = [];
  let totalTicks = 0;
  const overrideActions: Action[] = [
    [0, 0],
    [0, 0],
  ];

  for (const spec of req.matches) {
    assertTrainingSeed(spec.seed);
    const rng = createRng(spec.rngSeed);
    const sim = new Simulation(spec.seed, 2);
    if (spec.endgameCurriculum) {
      applyEndgameCurriculum(sim, rng);
    }

    const sideA = spec.agentSide;
    const sideB = (1 - sideA) as 0 | 1;
    const agA = agentCache.get(spec.agentIdx)!;
    const stdA0 = Math.exp(agA.logStd[0]);
    const stdA1 = Math.exp(agA.logStd[1]);
    const invVarA0 = 1.0 / (stdA0 * stdA0);
    const invVarA1 = 1.0 / (stdA1 * stdA1);

    let agB: WorkerAgentCache | null = null;
    let stdB0 = 0;
    let stdB1 = 0;
    let invVarB0 = 0;
    let invVarB1 = 0;
    let oppPolicyFn: Policy | null = null;
    let oppMlp: FastMLP | null = null;

    if (spec.opponentKind === 'policy') {
      oppPolicyFn = POLICIES[spec.opponentId];
    } else if (spec.opponentKind === 'hof') {
      oppMlp = hofCache.get(spec.opponentId)!;
    } else {
      const oppIdx = Number(spec.opponentId);
      const cachedOpp = agentCache.get(oppIdx)!;
      if (spec.trainBothSides) {
        agB = cachedOpp;
        stdB0 = Math.exp(agB.logStd[0]);
        stdB1 = Math.exp(agB.logStd[1]);
        invVarB0 = 1.0 / (stdB0 * stdB0);
        invVarB1 = 1.0 / (stdB1 * stdB1);
      } else {
        oppMlp = cachedOpp.actor;
      }
    }

    const recA = epScratch[0];
    const recB = epScratch[1];
    let steps = 0;

    while (!sim.done && steps < MAX_EP_STEPS) {
      const obsA = sim.observe(sideA);
      const obsB = sim.observe(sideB);

      // Record & sample sideA
      for (let i = 0; i < 15; i++) recA.obs[steps * 15 + i] = obsA[i];
      const geomA = buildCriticFeaturesInto(obsA, recA.criticObs, steps * CRITIC_DIM);
      recA.potentials[steps] = computePotential(geomA, agA.archetype);
      recA.auxRewards[steps] = computeStepAuxiliaryReward(geomA, agA.archetype);
      recA.values[steps] = agA.critic.forward(recA.criticObs.subarray(steps * CRITIC_DIM, (steps + 1) * CRITIC_DIM))[0];

      const meanA = agA.actor.forward(obsA);
      const mA0 = meanA[0];
      const mA1 = meanA[1];
      const rawA0 = mA0 + stdA0 * randn(rng);
      const rawA1 = mA1 + stdA1 * randn(rng);
      recA.actRaw[steps * 2] = rawA0;
      recA.actRaw[steps * 2 + 1] = rawA1;
      recA.logProb[steps] = gaussianLogProb2D(rawA0, rawA1, mA0, mA1, agA.logStd[0], agA.logStd[1], invVarA0, invVarA1);
      overrideActions[sideA] = [clamp(rawA0), clamp(rawA1)];

      // SideB action
      if (agB) {
        for (let i = 0; i < 15; i++) recB.obs[steps * 15 + i] = obsB[i];
        const geomB = buildCriticFeaturesInto(obsB, recB.criticObs, steps * CRITIC_DIM);
        recB.potentials[steps] = computePotential(geomB, agB.archetype);
        recB.auxRewards[steps] = computeStepAuxiliaryReward(geomB, agB.archetype);
        recB.values[steps] = agB.critic.forward(recB.criticObs.subarray(steps * CRITIC_DIM, (steps + 1) * CRITIC_DIM))[0];

        const meanB = agB.actor.forward(obsB);
        const mB0 = meanB[0];
        const mB1 = meanB[1];
        const rawB0 = mB0 + stdB0 * randn(rng);
        const rawB1 = mB1 + stdB1 * randn(rng);
        recB.actRaw[steps * 2] = rawB0;
        recB.actRaw[steps * 2 + 1] = rawB1;
        recB.logProb[steps] = gaussianLogProb2D(rawB0, rawB1, mB0, mB1, agB.logStd[0], agB.logStd[1], invVarB0, invVarB1);
        overrideActions[sideB] = [clamp(rawB0), clamp(rawB1)];
      } else if (oppPolicyFn) {
        overrideActions[sideB] = oppPolicyFn(obsB);
      } else if (oppMlp) {
        const out = oppMlp.forward(obsB);
        overrideActions[sideB] = [out[0], out[1]];
      }

      steps++;
      // Step 3 physics ticks for this 20Hz decision
      sim.step(DUMMY_POLICIES, overrideActions);
      if (!sim.done) sim.step(DUMMY_POLICIES);
      if (!sim.done) sim.step(DUMMY_POLICIES);
    }

    totalTicks += sim.tick;
    const timeRemFrac = clamp(1.0 - sim.time / RULES.duration, 0, 1);

    const wonA = sim.winner === sideA;
    const lostA = sim.winner !== null && sim.winner !== sideA;
    const termA = computeTerminalReward(wonA, lostA, timeRemFrac, agA.archetype);
    agentBuffers.get(spec.agentIdx)!.appendEpisode(
      steps,
      recA.obs,
      recA.criticObs,
      recA.actRaw,
      recA.logProb,
      recA.values,
      recA.potentials,
      recA.auxRewards,
      termA,
      req.gamma,
      req.gaeLambda,
    );

    const scoreA = wonA ? 1.0 : sim.winner === null ? 0.5 : 0.0;
    stats.push({
      agentIdx: spec.agentIdx,
      opponentKey: `${spec.opponentKind}:${spec.opponentId}`,
      score: scoreA,
      ticks: sim.tick,
    });

    if (agB) {
      const oppIdx = Number(spec.opponentId);
      const wonB = sim.winner === sideB;
      const lostB = sim.winner !== null && sim.winner !== sideB;
      const termB = computeTerminalReward(wonB, lostB, timeRemFrac, agB.archetype);
      agentBuffers.get(oppIdx)!.appendEpisode(
        steps,
        recB.obs,
        recB.criticObs,
        recB.actRaw,
        recB.logProb,
        recB.values,
        recB.potentials,
        recB.auxRewards,
        termB,
        req.gamma,
        req.gaeLambda,
      );
      stats.push({
        agentIdx: oppIdx,
        opponentKey: `agent:${spec.agentIdx}`,
        score: 1.0 - scoreA,
        ticks: sim.tick,
      });
    }
  }

  const chunks: AgentRolloutChunk[] = [];
  for (const ag of req.agents) {
    const buf = agentBuffers.get(ag.agentIdx);
    if (buf && buf.steps > 0) {
      chunks.push(buf.exportChunk(ag.agentIdx));
    }
  }

  return {
    type: 'rolloutResult',
    chunks,
    stats,
    totalTicks,
  };
}

function handleSetPpoShard(req: SetPpoShardRequest): void {
  const actor = new FastMLP(req.actorSizes, true);
  const critic = new FastMLP(req.criticSizes, false);
  ppoShard = {
    actor,
    critic,
    steps: req.steps,
    obs: req.obs,
    criticObs: req.criticObs,
    actRaw: req.actRaw,
    oldLogProb: req.oldLogProb,
    adv: req.adv,
    ret: req.ret,
    actorGradW: actor.weights.map((w) => new Float64Array(w.length)),
    actorGradB: actor.biases.map((b) => new Float64Array(b.length)),
    criticGradW: critic.weights.map((w) => new Float64Array(w.length)),
    criticGradB: critic.biases.map((b) => new Float64Array(b.length)),
  };
}

// Reusable batch activation buffers for handlePpoGrad
let batchCap = 0;
let actorBatchActs: Float64Array[] = [];
let actorBatchDeltas: Float64Array[] = [];
let actorDOut: Float64Array = new Float64Array(0);
let criticBatchActs: Float64Array[] = [];
let criticBatchDeltas: Float64Array[] = [];
let criticDOut: Float64Array = new Float64Array(0);

function ensureGradBatchBuffers(actor: FastMLP, critic: FastMLP, count: number): void {
  const sameActor =
    actorBatchActs.length === actor.sizes.length &&
    actor.sizes.every((s, idx) => actorBatchActs[idx].length >= count * s);
  const sameCritic =
    criticBatchActs.length === critic.sizes.length &&
    critic.sizes.every((s, idx) => criticBatchActs[idx].length >= count * s);
  if (count <= batchCap && sameActor && sameCritic) return;

  batchCap = Math.max(count, batchCap * 2, 512);
  actorBatchActs = actor.sizes.map((s) => new Float64Array(batchCap * s));
  actorBatchDeltas = actor.sizes.slice(1).map((s) => new Float64Array(batchCap * s));
  actorDOut = new Float64Array(batchCap * 2);
  criticBatchActs = critic.sizes.map((s) => new Float64Array(batchCap * s));
  criticBatchDeltas = critic.sizes.slice(1).map((s) => new Float64Array(batchCap * s));
  criticDOut = new Float64Array(batchCap);
}

function flattenGrads(gradW: Float64Array[], gradB: Float64Array[], totalParams: number): Float64Array {
  const flat = new Float64Array(totalParams);
  let offset = 0;
  for (let l = 0; l < gradW.length; l++) {
    flat.set(gradW[l], offset);
    offset += gradW[l].length;
    gradW[l].fill(0);
    flat.set(gradB[l], offset);
    offset += gradB[l].length;
    gradB[l].fill(0);
  }
  return flat;
}

function handlePpoGrad(req: PpoGradRequest): PpoGradResponse {
  if (!ppoShard) throw new Error('PPO shard not initialized on worker');
  const { actor, critic, obs, criticObs, actRaw, oldLogProb, adv, ret } = ppoShard;
  actor.setParams(req.actorParams);
  critic.setParams(req.criticParams);

  const K = req.indices.length;
  if (K === 0) {
    return {
      type: 'ppoGradResult',
      actorGradParams: new Float64Array(actor.totalParams),
      criticGradParams: new Float64Array(critic.totalParams),
      logStdGrad: [0, 0],
      approxKlSum: 0,
      clipCount: 0,
      vfLossSum: 0,
      sampleCount: 0,
    };
  }

  const totalCount = req.mirrorAugment ? 2 * K : K;
  ensureGradBatchBuffers(actor, critic, totalCount);

  // Populate batch inputs: [0 .. K-1] = genuine samples, [K .. 2K-1] = bilateral mirrors
  const actIn = actorBatchActs[0];
  const critIn = criticBatchActs[0];
  for (let i = 0; i < K; i++) {
    const idx = req.indices[i];
    const oOff = idx * 15;
    const cOff = idx * CRITIC_DIM;
    for (let j = 0; j < 15; j++) actIn[i * 15 + j] = obs[oOff + j];
    for (let j = 0; j < CRITIC_DIM; j++) critIn[i * CRITIC_DIM + j] = criticObs[cOff + j];
    if (req.mirrorAugment) {
      mirrorObservationInto(obs, oOff, actIn, (K + i) * 15);
      mirrorCriticFeaturesInto(criticObs, cOff, critIn, (K + i) * CRITIC_DIM);
    }
  }

  const actorOut = actor.forwardBatch(totalCount, actorBatchActs);
  const criticOut = critic.forwardBatch(totalCount, criticBatchActs);

  const logStd0 = req.logStd[0];
  const logStd1 = req.logStd[1];
  const std0 = Math.exp(logStd0);
  const std1 = Math.exp(logStd1);
  const invVar0 = 1.0 / (std0 * std0);
  const invVar1 = 1.0 / (std1 * std1);
  const clipLow = 1.0 - req.clipEps;
  const clipHigh = 1.0 + req.clipEps;
  const symCoef = 0.08;

  let logStdGrad0 = 0;
  let logStdGrad1 = 0;
  let approxKlSum = 0;
  let clipCount = 0;
  let vfLossSum = 0;

  for (let i = 0; i < K; i++) {
    const idx = req.indices[i];
    const a0 = actRaw[idx * 2];
    const a1 = actRaw[idx * 2 + 1];
    const m0 = actorOut[i * 2];
    const m1 = actorOut[i * 2 + 1];
    const oldLp = oldLogProb[idx];
    const advantage = adv[idx];

    const newLp = gaussianLogProb2D(a0, a1, m0, m1, logStd0, logStd1, invVar0, invVar1);
    const logRatio = newLp - oldLp;
    const ratio = Math.exp(logRatio);
    approxKlSum += oldLp - newLp + (ratio - 1.0);
    if (Math.abs(ratio - 1.0) > req.clipEps) clipCount++;

    const active = (advantage > 0 && ratio < clipHigh) || (advantage < 0 && ratio > clipLow);
    let dm0 = 0;
    let dm1 = 0;
    if (active) {
      const dLossDLogP = -(ratio * advantage);
      const d0 = a0 - m0;
      const d1 = a1 - m1;
      dm0 = dLossDLogP * (d0 * invVar0);
      dm1 = dLossDLogP * (d1 * invVar1);
      logStdGrad0 += dLossDLogP * (d0 * d0 * invVar0 - 1.0);
      logStdGrad1 += dLossDLogP * (d1 * d1 * invVar1 - 1.0);
    }
    // Entropy bonus: -entCoef * (logStd0 + logStd1 + const)
    logStdGrad0 -= req.entCoef;
    logStdGrad1 -= req.entCoef;

    if (req.mirrorAugment) {
      // Bilateral consistency loss between m(s) = [m0, m1] and m(mirror(s)) = [mm0, mm1] <-> [m1, m0]
      const mm0 = actorOut[(K + i) * 2];
      const mm1 = actorOut[(K + i) * 2 + 1];
      dm0 += symCoef * (m0 - mm1);
      dm1 += symCoef * (m1 - mm0);
      actorDOut[(K + i) * 2] = symCoef * (mm0 - m1);
      actorDOut[(K + i) * 2 + 1] = symCoef * (mm1 - m0);
    }

    actorDOut[i * 2] = dm0;
    actorDOut[i * 2 + 1] = dm1;

    // Critic loss on both genuine and mirrored states (value is strictly reflection-invariant)
    const target = ret[idx];
    const err = criticOut[i] - target;
    vfLossSum += 0.5 * err * err;
    const vfScale = req.mirrorAugment ? 0.5 * req.vfCoef : req.vfCoef;
    criticDOut[i] = vfScale * err;
    if (req.mirrorAugment) {
      const errMir = criticOut[K + i] - target;
      vfLossSum += 0.5 * errMir * errMir;
      criticDOut[K + i] = vfScale * errMir;
    }
  }

  actor.backwardBatchAccum(
    totalCount,
    actorBatchActs,
    actorDOut,
    ppoShard.actorGradW,
    ppoShard.actorGradB,
    actorBatchDeltas,
  );
  critic.backwardBatchAccum(
    totalCount,
    criticBatchActs,
    criticDOut,
    ppoShard.criticGradW,
    ppoShard.criticGradB,
    criticBatchDeltas,
  );

  return {
    type: 'ppoGradResult',
    actorGradParams: flattenGrads(ppoShard.actorGradW, ppoShard.actorGradB, actor.totalParams),
    criticGradParams: flattenGrads(ppoShard.criticGradW, ppoShard.criticGradB, critic.totalParams),
    logStdGrad: [logStdGrad0, logStdGrad1],
    approxKlSum,
    clipCount,
    vfLossSum: req.mirrorAugment ? 0.5 * vfLossSum : vfLossSum,
    sampleCount: K,
  };
}

function handleEvalMatches(req: EvalMatchesRequest): EvalMatchesResponse {
  if (req.newHofEntries) {
    for (const hof of req.newHofEntries) {
      const mlp = new FastMLP(hof.sizes, true);
      mlp.setParams(hof.params);
      hofCache.set(hof.hofId, mlp);
    }
  }
  const customMap = new Map<string, FastMLP>();
  if (req.customOpponents) {
    for (const op of req.customOpponents) {
      const mlp = new FastMLP(op.sizes, true);
      mlp.setParams(op.params);
      customMap.set(op.id, mlp);
    }
  }

  const candidateMlps = req.candidates.map((params) => {
    const mlp = new FastMLP(req.candidateSizes, true);
    mlp.setParams(params);
    return mlp;
  });

  const results: EvalTaskResult[] = [];
  for (const task of req.tasks) {
    const candMlp = candidateMlps[task.candidateIdx];
    const oppPolicyFn = task.opponentKind === 'policy' ? POLICIES[task.opponentId] : null;
    const oppMlp =
      task.opponentKind === 'hof'
        ? hofCache.get(task.opponentId)!
        : task.opponentKind === 'custom'
          ? customMap.get(task.opponentId)!
          : null;

    let wins = 0;
    let draws = 0;
    let losses = 0;
    let totalTicks = 0;
    const ov: Action[] = [
      [0, 0],
      [0, 0],
    ];
    for (const seed of task.seeds) {
      assertNotForbidden(seed);
      for (const side of [0, 1] as const) {
        const oppSide = (1 - side) as 0 | 1;
        const sim = new Simulation(seed, 2);
        while (!sim.done) {
          const obsC = sim.observe(side);
          const obsO = sim.observe(oppSide);
          const outC = candMlp.forward(obsC);
          ov[side] = [outC[0], outC[1]];
          if (oppPolicyFn) {
            ov[oppSide] = oppPolicyFn(obsO);
          } else {
            const outO = oppMlp!.forward(obsO);
            ov[oppSide] = [outO[0], outO[1]];
          }
          sim.step(DUMMY_POLICIES, ov);
          if (!sim.done) sim.step(DUMMY_POLICIES);
          if (!sim.done) sim.step(DUMMY_POLICIES);
        }
        totalTicks += sim.tick;
        if (sim.winner === side) wins++;
        else if (sim.winner === null) draws++;
        else losses++;
      }
    }
    results.push({
      candidateIdx: task.candidateIdx,
      opponentId: `${task.opponentKind}:${task.opponentId}`,
      games: task.seeds.length * 2,
      wins,
      draws,
      losses,
      points: wins + 0.5 * draws,
      totalTicks,
    });
  }

  return {
    type: 'evalMatchesResult',
    results,
  };
}

function handleEvalFitness(req: EvalFitnessRequest): EvalFitnessResponse {
  if (req.newHofEntries) {
    for (const hof of req.newHofEntries) {
      const mlp = new FastMLP(hof.sizes, true);
      mlp.setParams(hof.params);
      hofCache.set(hof.hofId, mlp);
    }
  }
  const customMap = new Map<string, FastMLP>();
  if (req.customOpponents) {
    for (const op of req.customOpponents) {
      const mlp = new FastMLP(op.sizes, true);
      mlp.setParams(op.params);
      customMap.set(op.id, mlp);
    }
  }

  const candidateMlps = req.candidates.map((params) => {
    const mlp = new FastMLP(req.candidateSizes, true);
    mlp.setParams(params);
    return mlp;
  });

  const resolvedOpponents = req.matchups.map((m) => ({
    spec: m,
    policyFn: m.opponentKind === 'policy' ? POLICIES[m.opponentId] : null,
    mlp:
      m.opponentKind === 'hof'
        ? hofCache.get(m.opponentId)!
        : m.opponentKind === 'custom'
          ? customMap.get(m.opponentId)!
          : null,
  }));

  const ov: Action[] = [
    [0, 0],
    [0, 0],
  ];
  const summaries: CandidateFitnessSummary[] = [];

  for (let c = 0; c < candidateMlps.length; c++) {
    const candMlp = candidateMlps[c];
    let weightedFitnessSum = 0;
    let totalWeight = 0;
    let totalPts = 0;
    let totalGms = 0;
    let totalTicks = 0;
    const oppPoints = new Array<number>(resolvedOpponents.length).fill(0);
    const oppGames = new Array<number>(resolvedOpponents.length).fill(0);

    for (let mIdx = 0; mIdx < resolvedOpponents.length; mIdx++) {
      const { spec, policyFn, mlp: oppMlp } = resolvedOpponents[mIdx];
      let mFitnessSum = 0;
      let mCount = 0;

      for (const seed of spec.seeds) {
        assertTrainingSeed(seed);
        for (const side of [0, 1] as const) {
          const oppSide = (1 - side) as 0 | 1;
          const sim = new Simulation(seed, 2);
          if (spec.endgameCurriculum) {
            const egRng = createRng((seed ^ (side * 0x9e3779b9)) >>> 0);
            applyEndgameCurriculum(sim, egRng);
          }

          let maxContactEnemyR = 0;
          let lastContactTick = -999;
          let radialAdvSum = 0;
          let radialSamples = 0;
          let contactSteps = 0;
          let flankPushAccum = 0;

          while (!sim.done) {
            const obsC = sim.observe(side);
            const obsO = sim.observe(oppSide);

            const bSelf = sim.bots[side];
            const bOpp = sim.bots[oppSide];
            const R = sim.radius;
            const dSelf = Math.hypot(bSelf.x, bSelf.y);
            const dEnemy = Math.hypot(bOpp.x, bOpp.y);

            if (obsC[6] < 0.096) {
              lastContactTick = sim.tick;
              contactSteps++;
              const vEnemyOut = dEnemy > 1e-6 ? (bOpp.vx * bOpp.x + bOpp.vy * bOpp.y) / dEnemy : 0;
              const enemyFacingUs = -(obsC[8] * obsC[12] + obsC[7] * obsC[11]);
              flankPushAccum += clamp(vEnemyOut / 4.0, -0.5, 1.0) + 0.35 * (1.0 - enemyFacingUs);
            }

            // Track enemy boundary proximity during contact or within 1.0s knockback window after contact!
            if (sim.tick - lastContactTick <= 60) {
              const eNorm = dEnemy / R;
              if (eNorm > maxContactEnemyR) maxContactEnemyR = eNorm;
            }
            if (sim.tick >= 90) {
              radialAdvSum += (dEnemy - dSelf) / R;
              radialSamples++;
            }

            const outC = candMlp.forward(obsC);
            ov[side] = [outC[0], outC[1]];
            if (policyFn) {
              ov[oppSide] = policyFn(obsO);
            } else {
              const outO = oppMlp!.forward(obsO);
              ov[oppSide] = [outO[0], outO[1]];
            }

            sim.step(DUMMY_POLICIES, ov);
            if (!sim.done) sim.step(DUMMY_POLICIES);
            if (!sim.done) sim.step(DUMMY_POLICIES);
          }

          totalTicks += sim.tick;
          const timeFrac = clamp(sim.time / RULES.duration, 0, 1);
          const flankAvg = contactSteps > 0 ? clamp(flankPushAccum / contactSteps, -0.5, 1.5) : 0;
          const endSelfR = Math.hypot(sim.bots[side].x, sim.bots[side].y) / sim.radius;
          const endEnemyR = Math.min(1.0, Math.hypot(sim.bots[oppSide].x, sim.bots[oppSide].y) / sim.radius);
          const endRadialAdv = clamp(endEnemyR - endSelfR, -1, 1);
          const meanRadialAdv = radialSamples > 0 ? clamp(radialAdvSum / radialSamples, -1, 1) : endRadialAdv;
          const contactPeakR = Math.min(1.0, maxContactEnemyR);
          // Reward pushing opponent close to R(end) WHEN we hold inside position (endEnemyR > endSelfR)!
          const endPinProgress = endEnemyR > endSelfR ? endEnemyR : 0.2 * endEnemyR;

          const won = sim.winner === side;
          const draw = sim.winner === null;
          const pts = won ? 1.0 : draw ? 0.5 : 0.0;

          totalPts += pts;
          totalGms += 1;
          oppPoints[mIdx] += pts;
          oppGames[mIdx] += 1;

          let gameFit = 0;
          if (req.species === 0) {
            // Apex: Master Tournament Generalist
            if (won) {
              gameFit = 100.0 + 38.0 * (1.0 - timeFrac);
            } else if (draw) {
              gameFit =
                -30.0 +
                24.0 * contactPeakR +
                22.0 * endPinProgress +
                16.0 * endRadialAdv +
                8.0 * meanRadialAdv +
                6.0 * flankAvg;
            } else {
              gameFit = -100.0 + 16.0 * timeFrac + 22.0 * contactPeakR;
            }
          } else if (req.species === 1) {
            // Vanguard: Aggressive Flanker, J-Hooker & Fast Knockout Specialist
            if (won) {
              gameFit = 100.0 + 54.0 * (1.0 - timeFrac) + 6.0 * flankAvg;
            } else if (draw) {
              gameFit =
                -50.0 +
                32.0 * contactPeakR +
                24.0 * endPinProgress +
                14.0 * endRadialAdv +
                12.0 * flankAvg;
            } else {
              gameFit = -100.0 + 10.0 * timeFrac + 28.0 * contactPeakR;
            }
          } else {
            // Sentinel: Counter-Puncher, Inside-Ring Pin & Shrink-Ring Master
            if (won) {
              gameFit = 100.0 + 30.0 * (1.0 - timeFrac);
            } else if (draw) {
              gameFit =
                -20.0 +
                20.0 * contactPeakR +
                28.0 * endPinProgress +
                22.0 * endRadialAdv +
                12.0 * meanRadialAdv +
                6.0 * flankAvg;
            } else {
              gameFit = -105.0 + 22.0 * timeFrac + 18.0 * contactPeakR;
            }
          }

          mFitnessSum += gameFit;
          mCount++;
        }
      }

      if (mCount > 0) {
        weightedFitnessSum += spec.weight * (mFitnessSum / mCount);
        totalWeight += spec.weight;
      }
    }

    summaries.push({
      fitness: totalWeight > 0 ? weightedFitnessSum / totalWeight : 0,
      points: totalPts,
      games: totalGms,
      totalTicks,
      oppPoints,
      oppGames,
    });
  }

  return {
    type: 'evalFitnessResult',
    summaries,
  };
}

parentPort!.on('message', (msg: WorkerRequest) => {
  switch (msg.type) {
    case 'rollout':
      parentPort!.postMessage(handleRollout(msg));
      break;
    case 'setPpoShard':
      handleSetPpoShard(msg);
      parentPort!.postMessage({ type: 'ppoShardReady' });
      break;
    case 'ppoGrad':
      parentPort!.postMessage(handlePpoGrad(msg));
      break;
    case 'evalMatches':
      parentPort!.postMessage(handleEvalMatches(msg));
      break;
    case 'evalFitness':
      parentPort!.postMessage(handleEvalFitness(msg));
      break;
  }
});
