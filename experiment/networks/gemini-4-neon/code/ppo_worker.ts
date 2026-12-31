// Data-parallel PPO worker: keeps its own rollout buffer in memory so
// all workers run BOTH rollout collection AND minibatch backprop in parallel.
import { parentPort, workerData } from 'node:worker_threads';
import {
  BUILTIN_POLICIES,
  type BuiltinName,
  DenseNet,
  type FastPolicy,
  FastRng,
  FastSim,
  ODD_SIGN,
  RULES,
} from './sim.ts';
import { TrainableMLP } from './mlp.ts';

interface InitData {
  workerId: number;
  actorSizes: number[];
  criticSizes: number[];
  seed: number;
}

const init = workerData as InitData;
const actor = new TrainableMLP(init.actorSizes);
const critic = new TrainableMLP(init.criticSizes);
const rng = new FastRng(init.seed);
const sim = new FastSim();
const oppCache = new Map<string, DenseNet>();

// Stored rollout buffer (grown on demand)
let bufCap = 0;
let bufLen = 0;
let bObs = new Float32Array(0);    // cap * 15
let bCobs = new Float32Array(0);   // cap * 30
let bU = new Float32Array(0);      // cap * 2
let bLogp = new Float32Array(0);   // cap
let bVal = new Float32Array(0);    // cap
let bAdv = new Float32Array(0);    // cap
let bRet = new Float32Array(0);    // cap

function ensureCap(n: number): void {
  if (n <= bufCap) return;
  const next = Math.max(n, bufCap * 2, 16384);
  const grow = (old: Float32Array, stride: number) => {
    const arr = new Float32Array(next * stride);
    arr.set(old);
    return arr;
  };
  bObs = grow(bObs, 15);
  bCobs = grow(bCobs, 30);
  bU = grow(bU, 2);
  bLogp = grow(bLogp, 1);
  bVal = grow(bVal, 1);
  bAdv = grow(bAdv, 1);
  bRet = grow(bRet, 1);
  bufCap = next;
}

// Per-episode scratch (max 900 decision steps)
const MAX_EP = 905;
const epRew = new Float64Array(MAX_EP);
const epVal = new Float64Array(MAX_EP);

const cobsTmp = new Float64Array(30);
const mObsTmp = new Float64Array(15);
const mCobsTmp = new Float64Array(30);
const dActorOut = new Float64Array(2);
const dCriticOut = new Float64Array(1);
const dActor = new Float64Array(actor.totalParams);
const dCritic = new Float64Array(critic.totalParams);
const oppAct = new Float64Array(2);

function getOpponent(id: string): FastPolicy {
  if (id in BUILTIN_POLICIES) return BUILTIN_POLICIES[id as BuiltinName];
  const n = oppCache.get(id);
  if (!n) throw new Error(`Unknown opponent ${id}`);
  return n;
}

function fillCobs(myObs: Float64Array, oppObs: Float64Array, dst: Float64Array): void {
  for (let i = 0; i < 15; i++) dst[i] = myObs[i];
  for (let i = 0; i < 15; i++) dst[15 + i] = oppObs[i];
}

function resetRandomized(seed: number): void {
  const mode = rng.next();
  if (mode < 0.35) {
    // Late-game / shrinking ring random duel
    const startTick = 1200 + rng.int(1200);
    const R = RULES.radius - (RULES.radius - RULES.finalRadius) * Math.max(0, (startTick / 60 - 30) / 15);
    const maxR = Math.max(0.6, R - 0.55);
    const r0 = Math.sqrt(rng.next()) * maxR;
    const t0 = rng.next() * Math.PI * 2;
    let r1 = Math.sqrt(rng.next()) * maxR;
    let t1 = rng.next() * Math.PI * 2;
    let x0 = Math.cos(t0) * r0, y0 = Math.sin(t0) * r0;
    let x1 = Math.cos(t1) * r1, y1 = Math.sin(t1) * r1;
    if (Math.hypot(x1 - x0, y1 - y0) < 0.95) {
      x1 = -x0; y1 = -y0;
      if (Math.hypot(x1 - x0, y1 - y0) < 0.95) { x0 = -0.5; y0 = 0; x1 = 0.5; y1 = 0; }
    }
    sim.resetCustom(
      x0, y0, (rng.next() - 0.5) * 4, (rng.next() - 0.5) * 4, rng.next() * Math.PI * 2, (rng.next() - 0.5) * 8,
      x1, y1, (rng.next() - 0.5) * 4, (rng.next() - 0.5) * 4, rng.next() * Math.PI * 2, (rng.next() - 0.5) * 8,
      startTick - (startTick % 3),
    );
    return;
  }
  if (mode < 0.70) {
    // Close-range / deadlock / flanking start (teaches stalemate breaking & edge recovery!)
    const startTick = rng.int(2100);
    const R = RULES.radius - (RULES.radius - RULES.finalRadius) * Math.max(0, (startTick / 60 - 30) / 15);
    const cx = (rng.next() - 0.5) * Math.max(0.5, R * 1.1);
    const cy = (rng.next() - 0.5) * Math.max(0.5, R * 1.1);
    const axis = rng.next() * Math.PI * 2;
    const sep = 0.9 + rng.next() * 1.0;
    const x0 = cx - Math.cos(axis) * sep * 0.5;
    const y0 = cy - Math.sin(axis) * sep * 0.5;
    const x1 = cx + Math.cos(axis) * sep * 0.5;
    const y1 = cy + Math.sin(axis) * sep * 0.5;
    if (Math.hypot(x0, y0) > R - 0.25 || Math.hypot(x1, y1) > R - 0.25) {
      sim.reset(seed);
      return;
    }
    sim.resetCustom(
      x0, y0, (rng.next() - 0.5) * 3, (rng.next() - 0.5) * 3, axis + (rng.next() - 0.5) * 2.5, (rng.next() - 0.5) * 6,
      x1, y1, (rng.next() - 0.5) * 3, (rng.next() - 0.5) * 3, axis + Math.PI + (rng.next() - 0.5) * 2.5, (rng.next() - 0.5) * 6,
      startTick - (startTick % 3),
    );
    return;
  }
  // Full-ring wider opening jitter
  sim.reset(seed);
  sim.a0 += (rng.next() - 0.5) * 0.8;
  sim.a1 += (rng.next() - 0.5) * 0.8;
}

interface RolloutMsg {
  type: 'rollout';
  actorFlat: Float64Array;
  criticFlat: Float64Array;
  logStd: [number, number];
  minSteps: number;
  maxSteps: number;
  gamma: number;
  lam: number;
  shapeW: number;
  distW: number;
  speedW: number;
  drawPen: number;
  randStartP: number;
  trainStart: number;
  trainSpan: number;
  oppIds: string[];
  oppCdf: number[];
}

interface GradMsg {
  type: 'grad';
  actorFlat: Float64Array;
  criticFlat: Float64Array;
  logStd: [number, number];
  advMean: number;
  advStd: number;
  clipEps: number;
  entCoef: number;
  vfCoef: number;
  muPen: number;
  muCap: number;
  mirrorAug: boolean;
  startIdx: number;
  endIdx: number;
  perm?: Int32Array;
}

interface SyncOppsMsg {
  type: 'syncOpps';
  opps: { id: string; sizes: number[]; flat: Float64Array }[];
}

interface EvalMsg {
  type: 'eval';
  actorFlat: Float64Array;
  jobs: { jobId: number; oppId: string; seeds: number[] }[];
}

let curPerm = new Int32Array(0);
const detNet = new DenseNet(init.actorSizes);
const mRes = { winner: -1, ticks: 0, r0: 0, r1: 0, radius: 0, reason: 0 };

function sampleOpp(ids: string[], cdf: number[]): string {
  const u = rng.next();
  for (let i = 0; i < cdf.length; i++) {
    if (u <= cdf[i]) return ids[i];
  }
  return ids[ids.length - 1];
}

parentPort!.on('message', (msg: RolloutMsg | GradMsg | SyncOppsMsg | EvalMsg | { type: 'shuffle' }) => {
  if (msg.type === 'syncOpps') {
    for (const o of msg.opps) {
      let net = oppCache.get(o.id);
      if (!net || net.totalParams !== o.flat.length) {
        net = DenseNet.fromFlat(o.sizes, o.flat);
        oppCache.set(o.id, net);
      } else {
        net.loadFlat(o.flat);
      }
    }
    parentPort!.postMessage({ type: 'synced' });
    return;
  }

  if (msg.type === 'eval') {
    detNet.loadFlat(msg.actorFlat);
    const out = [];
    for (const j of msg.jobs) {
      const opp = getOpponent(j.oppId);
      let wins = 0, draws = 0, losses = 0, ticks = 0;
      for (const s of j.seeds) {
        sim.runMatch(s, detNet, opp, mRes);
        if (mRes.winner === 0) wins++; else if (mRes.winner === 1) losses++; else draws++;
        ticks += mRes.ticks;
        sim.runMatch(s, opp, detNet, mRes);
        if (mRes.winner === 1) wins++; else if (mRes.winner === 0) losses++; else draws++;
        ticks += mRes.ticks;
      }
      out.push({ jobId: j.jobId, wins, draws, losses, ticks });
    }
    parentPort!.postMessage({ type: 'evalDone', results: out });
    return;
  }

  if (msg.type === 'rollout') {
    actor.loadFlat(msg.actorFlat);
    critic.loadFlat(msg.criticFlat);
    const std0 = Math.exp(msg.logStd[0]);
    const std1 = Math.exp(msg.logStd[1]);
    const invVar0 = 1 / (std0 * std0);
    const invVar1 = 1 / (std1 * std1);
    const lsSum = msg.logStd[0] + msg.logStd[1];

    bufLen = 0;
    let advSum = 0;
    let advSqSum = 0;
    let episodes = 0;
    let wins = 0, draws = 0, losses = 0;
    let totalTicks = 0;

    while (bufLen < msg.minSteps) {
      const oppId = sampleOpp(msg.oppIds, msg.oppCdf);
      const opp = getOpponent(oppId);
      const seed = msg.trainStart + Math.floor(rng.next() * msg.trainSpan);
      const useRand = rng.next() < msg.randStartP;

      // Play paired sides (0 and 1) unless already past maxSteps
      for (let side = 0; side < 2; side++) {
        if (bufLen >= msg.maxSteps) break;
        if (useRand) resetRandomized(seed + side);
        else sim.reset(seed);

        const epStart = bufLen;
        let epSteps = 0;

        const rSelf0 = side === 0 ? Math.hypot(sim.x0, sim.y0) : Math.hypot(sim.x1, sim.y1);
        const rOpp0 = side === 0 ? Math.hypot(sim.x1, sim.y1) : Math.hypot(sim.x0, sim.y0);
        const d0 = Math.hypot(sim.x1 - sim.x0, sim.y1 - sim.y0);
        let prevPhi =
          msg.shapeW * ((rOpp0 - rSelf0) / sim.radius) - msg.distW * (d0 / 10);

        while (!sim.done && epSteps < MAX_EP) {
          ensureCap(bufLen + 1);
          sim.observeBoth();
          const myObs = side === 0 ? sim.obs0 : sim.obs1;
          const oppObs = side === 0 ? sim.obs1 : sim.obs0;
          fillCobs(myObs, oppObs, cobsTmp);

          const mu = actor.forward(myObs);
          const v = critic.forward(cobsTmp)[0];

          const e0 = rng.randn();
          const e1 = rng.randn();
          const u0 = mu[0] + std0 * e0;
          const u1 = mu[1] + std1 * e1;
          const logp = -0.5 * ((u0 - mu[0]) ** 2 * invVar0 + (u1 - mu[1]) ** 2 * invVar1) - lsSum;

          const aL = Math.tanh(u0);
          const aR = Math.tanh(u1);
          opp.act(oppObs, oppAct, 0);

          const idx = bufLen;
          const oOff = idx * 15;
          for (let k = 0; k < 15; k++) bObs[oOff + k] = myObs[k];
          const cOff = idx * 30;
          for (let k = 0; k < 30; k++) bCobs[cOff + k] = cobsTmp[k];
          bU[idx * 2] = u0;
          bU[idx * 2 + 1] = u1;
          bLogp[idx] = logp;
          bVal[idx] = v;
          epVal[epSteps] = v;

          if (side === 0) sim.stepDecision(aL, aR, oppAct[0], oppAct[1]);
          else sim.stepDecision(oppAct[0], oppAct[1], aL, aR);

          const rSelf = side === 0 ? Math.hypot(sim.x0, sim.y0) : Math.hypot(sim.x1, sim.y1);
          const rOpp = side === 0 ? Math.hypot(sim.x1, sim.y1) : Math.hypot(sim.x0, sim.y0);
          const dist = Math.hypot(sim.x1 - sim.x0, sim.y1 - sim.y0);
          const curPhi =
            msg.shapeW * ((rOpp - rSelf) / sim.radius) - msg.distW * (dist / 10);
          let rew = curPhi - prevPhi;
          prevPhi = curPhi;

          if (sim.done) {
            const speed = 1 - sim.tick / 2700;
            if (sim.winner === side) {
              rew += 1.0 + msg.speedW * speed;
              wins++;
            } else if (sim.winner === 1 - side) {
              rew += -1.0 - 0.5 * msg.speedW * speed;
              losses++;
            } else {
              rew += msg.drawPen;
              draws++;
            }
          }

          epRew[epSteps] = rew;
          epSteps++;
          bufLen++;
        }

        totalTicks += sim.tick;
        episodes++;

        // Compute GAE(lambda)
        let gae = 0;
        let nextVal = 0;
        for (let t = epSteps - 1; t >= 0; t--) {
          const delta = epRew[t] + msg.gamma * nextVal - epVal[t];
          gae = delta + msg.gamma * msg.lam * gae;
          const idx = epStart + t;
          bAdv[idx] = gae;
          bRet[idx] = gae + epVal[t];
          advSum += gae;
          advSqSum += gae * gae;
          nextVal = epVal[t];
        }
      }
    }

    if (curPerm.length < bufLen) curPerm = new Int32Array(bufLen);
    for (let i = 0; i < bufLen; i++) curPerm[i] = i;

    parentPort!.postMessage({
      type: 'rolloutDone',
      workerId: init.workerId,
      steps: bufLen,
      advSum,
      advSqSum,
      episodes,
      wins,
      draws,
      losses,
      totalTicks,
    });
    return;
  }

  if (msg.type === 'shuffle') {
    for (let i = bufLen - 1; i > 0; i--) {
      const j = rng.int(i + 1);
      const tmp = curPerm[i];
      curPerm[i] = curPerm[j];
      curPerm[j] = tmp;
    }
    parentPort!.postMessage({ type: 'shuffled' });
    return;
  }

  if (msg.type === 'grad') {
    actor.loadFlat(msg.actorFlat);
    critic.loadFlat(msg.criticFlat);
    dActor.fill(0);
    dCritic.fill(0);
    let dLS0 = 0;
    let dLS1 = 0;
    let piLoss = 0;
    let vfLoss = 0;
    let klSum = 0;
    let clipCount = 0;
    let count = 0;

    const std0 = Math.exp(msg.logStd[0]);
    const std1 = Math.exp(msg.logStd[1]);
    const invVar0 = 1 / (std0 * std0);
    const invVar1 = 1 / (std1 * std1);
    const lsSum = msg.logStd[0] + msg.logStd[1];
    const invAdvStd = 1 / Math.max(1e-8, msg.advStd);
    const advMean = msg.advMean;
    const clipEps = msg.clipEps;
    const entCoef = msg.entCoef;
    const vfCoef = msg.vfCoef;
    const muPen = msg.muPen;
    const muCap = msg.muCap;

    const processSample = (
      obsArr: Float64Array | Float32Array,
      obsOff: number,
      cobsArr: Float64Array | Float32Array,
      cobsOff: number,
      u0: number,
      u1: number,
      oldLogp: number,
      adv: number,
      ret: number,
    ) => {
      const mu = actor.forward(obsArr, obsOff);
      const diff0 = u0 - mu[0];
      const diff1 = u1 - mu[1];
      const logp = -0.5 * (diff0 * diff0 * invVar0 + diff1 * diff1 * invVar1) - lsSum;
      const logRatio = Math.max(-10, Math.min(10, logp - oldLogp));
      const ratio = Math.exp(logRatio);
      klSum += ratio - 1 - logRatio;

      const surr1 = ratio * adv;
      const clippedRatio = Math.max(1 - clipEps, Math.min(1 + clipEps, ratio));
      const surr2 = clippedRatio * adv;
      piLoss += -Math.min(surr1, surr2);

      const isClipped = (adv >= 0 && ratio > 1 + clipEps) || (adv < 0 && ratio < 1 - clipEps);
      if (isClipped) clipCount++;
      const dLogp = isClipped ? 0 : -ratio * adv;

      let gMu0 = dLogp * diff0 * invVar0;
      let gMu1 = dLogp * diff1 * invVar1;
      if (muPen > 0) {
        if (mu[0] > muCap) gMu0 += 2 * muPen * (mu[0] - muCap);
        else if (mu[0] < -muCap) gMu0 += 2 * muPen * (mu[0] + muCap);
        if (mu[1] > muCap) gMu1 += 2 * muPen * (mu[1] - muCap);
        else if (mu[1] < -muCap) gMu1 += 2 * muPen * (mu[1] + muCap);
      }
      dActorOut[0] = gMu0;
      dActorOut[1] = gMu1;
      actor.backward(dActorOut, dActor);

      dLS0 += dLogp * (diff0 * diff0 * invVar0 - 1) - entCoef;
      dLS1 += dLogp * (diff1 * diff1 * invVar1 - 1) - entCoef;

      const v = critic.forward(cobsArr, cobsOff)[0];
      const vErr = v - ret;
      vfLoss += 0.5 * vErr * vErr;
      dCriticOut[0] = vfCoef * vErr;
      critic.backward(dCriticOut, dCritic);
      count++;
    };

    const end = Math.min(bufLen, msg.endIdx);
    for (let p = msg.startIdx; p < end; p++) {
      const idx = curPerm[p];
      const oOff = idx * 15;
      const cOff = idx * 30;
      const u0 = bU[idx * 2];
      const u1 = bU[idx * 2 + 1];
      const oldLogp = bLogp[idx];
      const adv = (bAdv[idx] - advMean) * invAdvStd;
      const ret = bRet[idx];

      processSample(bObs, oOff, bCobs, cOff, u0, u1, oldLogp, adv, ret);

      if (msg.mirrorAug) {
        for (let k = 0; k < 15; k++) {
          mObsTmp[k] = bObs[oOff + k] * ODD_SIGN[k];
          mCobsTmp[k] = mObsTmp[k];
          mCobsTmp[15 + k] = bCobs[cOff + 15 + k] * ODD_SIGN[k];
        }
        processSample(mObsTmp, 0, mCobsTmp, 0, u1, u0, oldLogp, adv, ret);
      }
    }

    // Copy to transfer cleanly (or send slice)
    const outA = new Float64Array(dActor);
    const outC = new Float64Array(dCritic);
    parentPort!.postMessage(
      {
        type: 'gradDone',
        dActor: outA,
        dCritic: outC,
        dLS0,
        dLS1,
        piLoss,
        vfLoss,
        klSum,
        clipCount,
        count,
      },
      [outA.buffer, outC.buffer],
    );
  }
});
