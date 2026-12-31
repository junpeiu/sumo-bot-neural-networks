import { POLICIES } from '../../../src/simulation.ts';
import { FastMLP, AdamOptimizer, createRng } from './mlp.ts';
import { ARCHETYPE_NAMES, CRITIC_DIM, type ArchetypeId } from './features.ts';
import { sampleTrainingSeed, getDevSeeds } from './seeds.ts';
import type { WorkerPool } from './worker_pool.ts';
import type {
  AgentRolloutChunk,
  AgentSyncPayload,
  EvalTaskSpec,
  MatchSpec,
  PpoGradRequest,
  SetPpoShardRequest,
} from './protocol.ts';

const POLICY_NAMES = Object.keys(POLICIES);

export interface LeagueAgent {
  idx: number;
  name: string;
  archetype: ArchetypeId;
  actor: FastMLP;
  critic: FastMLP;
  actorAdam: AdamOptimizer;
  criticAdam: AdamOptimizer;
  logStd: [number, number];
  emaScores: Map<string, number>;
}

export interface HofSnapshot {
  id: string;
  archetype: ArchetypeId;
  iter: number;
  sizes: number[];
  params: Float64Array;
  devPracticeScore: number;
}

export interface EliteCandidate {
  tag: string;
  iter: number;
  archetype: ArchetypeId;
  sizes: number[];
  params: Float64Array;
  devPracticeScore: number;
  devLeagueScore: number;
  combinedScore: number;
}

export interface PpoLeagueConfig {
  seed: number;
  actorHidden: number[];
  criticHidden: number[];
  actorLr: number;
  criticLr: number;
  gamma: number;
  gaeLambda: number;
  clipEps: number;
  vfCoef: number;
  entCoefStart: number;
  entCoefEnd: number;
  targetKl: number;
  apexEpochs: number;
  specialistEpochs: number;
  numMinibatches: number;
  apexMatchesPerIter: number;
  specialistMatchesPerIter: number;
  endgameCurriculumProb: number;
  hofSnapshotInterval: number;
  evalInterval: number;
  maxHofSize: number;
  maxWallMinutes: number;
  onLog?: (line: string) => void;
}

function unflattenInto(flat: Float64Array, gradW: Float64Array[], gradB: Float64Array[]): void {
  let offset = 0;
  for (let l = 0; l < gradW.length; l++) {
    const gw = gradW[l];
    for (let i = 0; i < gw.length; i++) gw[i] = flat[offset + i];
    offset += gw.length;
    const gb = gradB[l];
    for (let i = 0; i < gb.length; i++) gb[i] = flat[offset + i];
    offset += gb.length;
  }
}

function addInPlace(dst: Float64Array, src: Float64Array): void {
  for (let i = 0; i < dst.length; i++) dst[i] += src[i];
}

function shuffleInt32(arr: Int32Array, rng: () => number): void {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = arr[i];
    arr[i] = arr[j];
    arr[j] = tmp;
  }
}

function sampleWeightedIndex(weights: number[], rng: () => number): number {
  let sum = 0;
  for (const w of weights) sum += w;
  if (sum <= 0) return Math.floor(rng() * weights.length);
  let r = rng() * sum;
  for (let i = 0; i < weights.length; i++) {
    r -= weights[i];
    if (r <= 0) return i;
  }
  return weights.length - 1;
}

export class PpoLeagueTrainer {
  readonly cfg: PpoLeagueConfig;
  readonly pool: WorkerPool;
  readonly rng: () => number;
  readonly actorSizes: number[];
  readonly criticSizes: number[];
  readonly agents: LeagueAgent[] = [];
  readonly hof: HofSnapshot[] = [];
  readonly elites: EliteCandidate[] = [];

  totalInteractions = 0;
  totalPhysicsTicks = 0;
  totalMatches = 0;
  iter = 0;
  private hofCounter = 0;

  constructor(cfg: PpoLeagueConfig, pool: WorkerPool) {
    this.cfg = cfg;
    this.pool = pool;
    this.rng = createRng(cfg.seed);
    this.actorSizes = [15, ...cfg.actorHidden, 2];
    this.criticSizes = [CRITIC_DIM, ...cfg.criticHidden, 1];

    for (let i = 0; i < 4; i++) {
      const archetype = i as ArchetypeId;
      const actor = new FastMLP(this.actorSizes, true, this.rng, 0.5);
      const critic = new FastMLP(this.criticSizes, false, this.rng, 1.0);
      const actorAdam = new AdamOptimizer(actor, cfg.actorLr, 0.9, 0.999, 1e-8, 1e-5);
      const criticAdam = new AdamOptimizer(critic, cfg.criticLr, 0.9, 0.999, 1e-8, 1e-5);
      const initLogStd = Math.log(0.38);
      const emaScores = new Map<string, number>();
      for (const p of POLICY_NAMES) emaScores.set(`policy:${p}`, 0.5);

      this.agents.push({
        idx: i,
        name: ARCHETYPE_NAMES[i],
        archetype,
        actor,
        critic,
        actorAdam,
        criticAdam,
        logStd: [initLogStd, initLogStd],
        emaScores,
      });
    }
  }

  private log(msg: string): void {
    if (this.cfg.onLog) this.cfg.onLog(msg);
    else console.log(msg);
  }

  private samplePolicyOpponent(agent: LeagueAgent): string {
    const weights = POLICY_NAMES.map((name) => {
      const ema = agent.emaScores.get(`policy:${name}`) ?? 0.5;
      // Always keep minimum weight so easy policies like Dummy are never forgotten
      return Math.pow(Math.max(0.0, 1.0 - ema) + 0.08, 1.5);
    });
    return POLICY_NAMES[sampleWeightedIndex(weights, this.rng)];
  }

  private sampleHofOpponent(agent: LeagueAgent): HofSnapshot {
    const weights = this.hof.map((snap) => {
      const ema = agent.emaScores.get(`hof:${snap.id}`) ?? 0.5;
      // PFSP: focus quadratically on opponents that beat or draw us
      const hardWeight = Math.pow(Math.max(0.0, 1.0 - ema), 2.0) + 0.03;
      return hardWeight;
    });
    return this.hof[sampleWeightedIndex(weights, this.rng)];
  }

  private buildIterationMatches(progress: number): MatchSpec[][] {
    const allSpecs: MatchSpec[] = [];
    const hasHof = this.hof.length > 0;
    const apex = this.agents[0];

    // 1. Schedule Apex matches
    for (let m = 0; m < this.cfg.apexMatchesPerIter; m++) {
      const seed = sampleTrainingSeed(this.rng);
      const side = (this.rng() < 0.5 ? 0 : 1) as 0 | 1;
      const endgame = this.rng() < this.cfg.endgameCurriculumProb;
      const rngSeed = Math.floor(this.rng() * 0xffffffff) >>> 0;
      const u = this.rng();

      // Curriculum: strong grounding vs POLICIES early (and whenever practice EMA < 0.85), then deep co-evolutionary league
      const avgPolEma =
        POLICY_NAMES.reduce((s, p) => s + (apex.emaScores.get(`policy:${p}`) ?? 0.5), 0) / POLICY_NAMES.length;
      const policyProb = progress < 0.20 || avgPolEma < 0.82 ? 0.72 : 0.30;
      const selfProb = policyProb + (progress < 0.20 ? 0.12 : 0.18);
      const specialistProb = selfProb + (hasHof ? (progress < 0.20 ? 0.10 : 0.24) : 1.0);

      if (u < policyProb) {
        const polName = this.samplePolicyOpponent(apex);
        allSpecs.push({
          seed,
          agentIdx: 0,
          agentArchetype: 0,
          agentSide: side,
          opponentKind: 'policy',
          opponentId: polName,
          trainBothSides: false,
          endgameCurriculum: endgame,
          rngSeed,
        });
      } else if (u < selfProb) {
        allSpecs.push({
          seed,
          agentIdx: 0,
          agentArchetype: 0,
          agentSide: side,
          opponentKind: 'agent',
          opponentId: '0',
          opponentArchetype: 0,
          trainBothSides: true,
          endgameCurriculum: endgame,
          rngSeed,
        });
      } else if (u < specialistProb || !hasHof) {
        const specIdx = (1 + (m % 3)) as ArchetypeId;
        allSpecs.push({
          seed,
          agentIdx: 0,
          agentArchetype: 0,
          agentSide: side,
          opponentKind: 'agent',
          opponentId: String(specIdx),
          opponentArchetype: specIdx,
          trainBothSides: true,
          endgameCurriculum: endgame,
          rngSeed,
        });
      } else {
        const snap = this.sampleHofOpponent(apex);
        allSpecs.push({
          seed,
          agentIdx: 0,
          agentArchetype: 0,
          agentSide: side,
          opponentKind: 'hof',
          opponentId: snap.id,
          trainBothSides: false,
          endgameCurriculum: endgame,
          rngSeed,
        });
      }
    }

    // 2. Schedule dedicated specialist matches (Brawler=1, Matador=2, Anchor=3)
    for (let s = 1; s <= 3; s++) {
      const ag = this.agents[s];
      const specAvgPol =
        POLICY_NAMES.reduce((acc, p) => acc + (ag.emaScores.get(`policy:${p}`) ?? 0.5), 0) / POLICY_NAMES.length;
      const specPolProb = progress < 0.22 || specAvgPol < 0.80 ? 0.75 : 0.35;
      for (let m = 0; m < this.cfg.specialistMatchesPerIter; m++) {
        const seed = sampleTrainingSeed(this.rng);
        const side = (this.rng() < 0.5 ? 0 : 1) as 0 | 1;
        const endgame = this.rng() < this.cfg.endgameCurriculumProb;
        const rngSeed = Math.floor(this.rng() * 0xffffffff) >>> 0;
        const u = this.rng();

        if (u < specPolProb) {
          const polName = this.samplePolicyOpponent(ag);
          allSpecs.push({
            seed,
            agentIdx: s,
            agentArchetype: ag.archetype,
            agentSide: side,
            opponentKind: 'policy',
            opponentId: polName,
            trainBothSides: false,
            endgameCurriculum: endgame,
            rngSeed,
          });
        } else if (u < 0.65 || !hasHof) {
          const otherIdx = (1 + ((s + m) % 3)) as ArchetypeId;
          allSpecs.push({
            seed,
            agentIdx: s,
            agentArchetype: ag.archetype,
            agentSide: side,
            opponentKind: 'agent',
            opponentId: String(otherIdx),
            opponentArchetype: otherIdx,
            trainBothSides: true,
            endgameCurriculum: endgame,
            rngSeed,
          });
        } else {
          const snap = this.sampleHofOpponent(ag);
          allSpecs.push({
            seed,
            agentIdx: s,
            agentArchetype: ag.archetype,
            agentSide: side,
            opponentKind: 'hof',
            opponentId: snap.id,
            trainBothSides: false,
            endgameCurriculum: endgame,
            rngSeed,
          });
        }
      }
    }

    // Distribute evenly across workers (interleaved so long/short games balance nicely)
    const perWorker: MatchSpec[][] = Array.from({ length: this.pool.numWorkers }, () => []);
    for (let i = 0; i < allSpecs.length; i++) {
      perWorker[i % this.pool.numWorkers].push(allSpecs[i]);
    }
    return perWorker;
  }

  private mergeAgentChunks(agentIdx: number, workerChunks: AgentRolloutChunk[]): AgentRolloutChunk | null {
    const relevant = workerChunks.filter((c) => c.agentIdx === agentIdx && c.steps > 0);
    if (relevant.length === 0) return null;
    const totalSteps = relevant.reduce((s, c) => s + c.steps, 0);

    const obs = new Float64Array(totalSteps * 15);
    const criticObs = new Float64Array(totalSteps * CRITIC_DIM);
    const actRaw = new Float64Array(totalSteps * 2);
    const oldLogProb = new Float64Array(totalSteps);
    const adv = new Float64Array(totalSteps);
    const ret = new Float64Array(totalSteps);

    let offset = 0;
    for (const c of relevant) {
      obs.set(c.obs, offset * 15);
      criticObs.set(c.criticObs, offset * CRITIC_DIM);
      actRaw.set(c.actRaw, offset * 2);
      oldLogProb.set(c.oldLogProb, offset);
      adv.set(c.adv, offset);
      ret.set(c.ret, offset);
      offset += c.steps;
    }

    // Global advantage normalization
    let sum = 0;
    for (let i = 0; i < totalSteps; i++) sum += adv[i];
    const mean = sum / totalSteps;
    let sq = 0;
    for (let i = 0; i < totalSteps; i++) {
      const d = adv[i] - mean;
      sq += d * d;
    }
    const invStd = 1.0 / (Math.sqrt(sq / totalSteps) + 1e-8);
    for (let i = 0; i < totalSteps; i++) {
      adv[i] = (adv[i] - mean) * invStd;
    }

    return {
      agentIdx,
      steps: totalSteps,
      obs,
      criticObs,
      actRaw,
      oldLogProb,
      adv,
      ret,
    };
  }

  private async updateAgentPpo(
    agent: LeagueAgent,
    merged: AgentRolloutChunk,
    epochs: number,
    progress: number,
  ): Promise<{ kl: number; vfLoss: number; clipFrac: number }> {
    const W = this.pool.numWorkers;
    const N = merged.steps;
    if (N < W * 4) return { kl: 0, vfLoss: 0, clipFrac: 0 };

    // Partition merged rollout evenly across the W workers
    const shards: SetPpoShardRequest[] = [];
    const shardSizes: number[] = [];
    for (let w = 0; w < W; w++) {
      const start = Math.floor((w * N) / W);
      const end = Math.floor(((w + 1) * N) / W);
      const count = end - start;
      shardSizes.push(count);
      shards.push({
        type: 'setPpoShard',
        actorSizes: this.actorSizes,
        criticSizes: this.criticSizes,
        steps: count,
        obs: merged.obs.subarray(start * 15, end * 15),
        criticObs: merged.criticObs.subarray(start * CRITIC_DIM, end * CRITIC_DIM),
        actRaw: merged.actRaw.subarray(start * 2, end * 2),
        oldLogProb: merged.oldLogProb.subarray(start, end),
        adv: merged.adv.subarray(start, end),
        ret: merged.ret.subarray(start, end),
      });
    }
    await this.pool.setPpoShards(shards);

    // Schedule LR, exploration sigma bounds, and entropy bonus
    const lrMult = Math.max(0.15, 1.0 - 0.85 * progress);
    agent.actorAdam.lr = this.cfg.actorLr * lrMult;
    agent.criticAdam.lr = this.cfg.criticLr * lrMult;

    const entCoef = this.cfg.entCoefStart + (this.cfg.entCoefEnd - this.cfg.entCoefStart) * progress;
    const isApex = agent.idx === 0;
    const sigmaMin = isApex ? 0.22 * (1 - progress) + 0.045 * progress : 0.22 * (1 - progress) + 0.08 * progress;
    const sigmaMax = isApex ? 0.42 * (1 - progress) + 0.095 * progress : 0.45 * (1 - progress) + 0.20 * progress;
    const logStdMin = Math.log(sigmaMin);
    const logStdMax = Math.log(sigmaMax);

    const numMb = Math.max(1, Math.min(this.cfg.numMinibatches, Math.floor(N / (W * 32))));
    const actorGradSum = new Float64Array(agent.actor.totalParams);
    const criticGradSum = new Float64Array(agent.critic.totalParams);
    const actorGradW = agent.actor.weights.map((w) => new Float64Array(w.length));
    const actorGradB = agent.actor.biases.map((b) => new Float64Array(b.length));
    const criticGradW = agent.critic.weights.map((w) => new Float64Array(w.length));
    const criticGradB = agent.critic.biases.map((b) => new Float64Array(b.length));

    let lastKl = 0;
    let lastVf = 0;
    let lastClip = 0;
    let earlyStop = false;

    for (let ep = 0; ep < epochs && !earlyStop; ep++) {
      const workerPermutations = shardSizes.map((sz) => {
        const perm = new Int32Array(sz);
        for (let i = 0; i < sz; i++) perm[i] = i;
        shuffleInt32(perm, this.rng);
        return perm;
      });

      for (let mb = 0; mb < numMb; mb++) {
        const actorParams = agent.actor.getParams();
        const criticParams = agent.critic.getParams();
        const reqs: PpoGradRequest[] = [];
        for (let w = 0; w < W; w++) {
          const sz = shardSizes[w];
          const s0 = Math.floor((mb * sz) / numMb);
          const s1 = Math.floor(((mb + 1) * sz) / numMb);
          reqs.push({
            type: 'ppoGrad',
            actorParams,
            criticParams,
            logStd: [agent.logStd[0], agent.logStd[1]],
            indices: workerPermutations[w].subarray(s0, s1),
            clipEps: this.cfg.clipEps,
            entCoef,
            vfCoef: this.cfg.vfCoef,
            mirrorAugment: true,
          });
        }

        const grads = await this.pool.computePpoGrads(reqs);
        actorGradSum.fill(0);
        criticGradSum.fill(0);
        let logStdG0 = 0;
        let logStdG1 = 0;
        let klSum = 0;
        let vfSum = 0;
        let clipSum = 0;
        let totalSamples = 0;

        for (const g of grads) {
          if (g.sampleCount === 0) continue;
          addInPlace(actorGradSum, g.actorGradParams);
          addInPlace(criticGradSum, g.criticGradParams);
          logStdG0 += g.logStdGrad[0];
          logStdG1 += g.logStdGrad[1];
          klSum += g.approxKlSum;
          vfSum += g.vfLossSum;
          clipSum += g.clipCount;
          totalSamples += g.sampleCount;
        }
        if (totalSamples === 0) continue;

        lastKl = klSum / totalSamples;
        lastVf = vfSum / totalSamples;
        lastClip = clipSum / totalSamples;

        if (ep > 0 && lastKl > 1.5 * this.cfg.targetKl) {
          earlyStop = true;
          break;
        }

        const invN = 1.0 / totalSamples;
        unflattenInto(actorGradSum, actorGradW, actorGradB);
        unflattenInto(criticGradSum, criticGradW, criticGradB);
        agent.actorAdam.step(actorGradW, actorGradB, invN, 0.5);
        agent.criticAdam.step(criticGradW, criticGradB, invN, 0.5);

        // Symmetric tied exploration noise update across left/right wheels
        const meanLogStdGrad = 0.5 * (logStdG0 + logStdG1) * invN;
        const nextLogStd = clampScalar(
          agent.logStd[0] - agent.actorAdam.lr * 0.5 * clampScalar(meanLogStdGrad, -1.0, 1.0),
          logStdMin,
          logStdMax,
        );
        agent.logStd = [nextLogStd, nextLogStd];
      }
    }

    return { kl: lastKl, vfLoss: lastVf, clipFrac: lastClip };
  }

  private async snapshotToHofAndEvaluate(devSeedsFast: number[], devSeedsLeague: number[]): Promise<void> {
    // Evaluate all 4 current agents against POLICIES on devSeedsFast in parallel
    const candParams = this.agents.map((a) => a.actor.getParams());
    const tasks: EvalTaskSpec[] = [];
    for (let c = 0; c < this.agents.length; c++) {
      for (const pol of POLICY_NAMES) {
        tasks.push({
          candidateIdx: c,
          opponentKind: 'policy',
          opponentId: pol,
          seeds: devSeedsFast,
        });
      }
    }

    // Select up to 12 diverse HoF opponents for league strength evaluation
    const leagueHofSubset = this.selectDiverseHofSubset(12);
    for (let c = 0; c < this.agents.length; c++) {
      for (const snap of leagueHofSubset) {
        tasks.push({
          candidateIdx: c,
          opponentKind: 'hof',
          opponentId: snap.id,
          seeds: devSeedsLeague,
        });
      }
    }

    const evalRes = await this.pool.evalMatchesParallel(this.actorSizes, candParams, tasks);

    const pracPoints = new Float64Array(4);
    const pracGames = new Float64Array(4);
    const leaguePoints = new Float64Array(4);
    const leagueGames = new Float64Array(4);
    const apexByPol: Record<string, string> = {};

    for (const r of evalRes) {
      if (r.opponentId.startsWith('policy:')) {
        pracPoints[r.candidateIdx] += r.points;
        pracGames[r.candidateIdx] += r.games;
        if (r.candidateIdx === 0) {
          const pName = r.opponentId.slice('policy:'.length);
          apexByPol[pName] = `${((100 * r.points) / r.games).toFixed(1)}%`;
        }
      } else {
        leaguePoints[r.candidateIdx] += r.points;
        leagueGames[r.candidateIdx] += r.games;
      }
    }

    // Add snapshots to HoF
    for (let i = 0; i < 4; i++) {
      const pScore = pracGames[i] > 0 ? pracPoints[i] / pracGames[i] : 0.5;
      const lScore = leagueGames[i] > 0 ? leaguePoints[i] / leagueGames[i] : pScore;
      const combined = leagueGames[i] > 0 ? 0.35 * pScore + 0.65 * lScore : pScore;

      const id = `h${++this.hofCounter}_${this.agents[i].name}_it${this.iter}`;
      const paramsCopy = candParams[i].slice();
      const snap: HofSnapshot = {
        id,
        archetype: i as ArchetypeId,
        iter: this.iter,
        sizes: [...this.actorSizes],
        params: paramsCopy,
        devPracticeScore: pScore,
      };
      this.hof.push(snap);
      this.pool.registerHofEntry({ hofId: id, sizes: snap.sizes, params: paramsCopy });
      this.agents[0].emaScores.set(`hof:${id}`, 0.5);

      // Record elite candidate pool (keep top 12 distinct elites)
      this.recordEliteCandidate({
        tag: id,
        iter: this.iter,
        archetype: i as ArchetypeId,
        sizes: [...this.actorSizes],
        params: paramsCopy,
        devPracticeScore: pScore,
        devLeagueScore: lScore,
        combinedScore: combined,
      });
    }

    this.pruneHofIfNeeded();

    const apexPrac = ((100 * pracPoints[0]) / Math.max(1, pracGames[0])).toFixed(1);
    const apexLeague = leagueGames[0] > 0 ? ((100 * leaguePoints[0]) / leagueGames[0]).toFixed(1) : 'n/a';
    const specSummary = [1, 2, 3]
      .map((i) => `${this.agents[i].name}:${((100 * pracPoints[i]) / Math.max(1, pracGames[i])).toFixed(0)}%`)
      .join(' ');
    const polStr = POLICY_NAMES.map((p) => `${p.slice(0, 3)}=${apexByPol[p] ?? '-'}`).join(' ');
    this.log(
      `[Eval it=${this.iter}] Apex DevPrac=${apexPrac}% (${polStr}) | DevLeague=${apexLeague}% | Specs=[${specSummary}] | HoF=${this.hof.length}`,
    );
  }

  private selectDiverseHofSubset(maxCount: number): HofSnapshot[] {
    if (this.hof.length <= maxCount) return [...this.hof];
    // Pick hardest + highest-devPractice snapshots across all 4 archetypes
    const scored = this.hof.map((snap) => {
      const apexEma = this.agents[0].emaScores.get(`hof:${snap.id}`) ?? 0.5;
      const difficulty = 1.0 - apexEma;
      return { snap, rankScore: 0.6 * difficulty + 0.4 * snap.devPracticeScore };
    });
    scored.sort((a, b) => b.rankScore - a.rankScore);
    return scored.slice(0, maxCount).map((x) => x.snap);
  }

  private recordEliteCandidate(cand: EliteCandidate): void {
    this.elites.push(cand);
    this.elites.sort((a, b) => b.combinedScore - a.combinedScore);
    if (this.elites.length > 14) {
      this.elites.length = 14;
    }
  }

  private pruneHofIfNeeded(): void {
    if (this.hof.length <= this.cfg.maxHofSize) return;
    // Remove easiest snapshot (highest Apex EMA score), protecting at least 4 per archetype
    const counts = [0, 0, 0, 0];
    for (const s of this.hof) counts[s.archetype]++;
    let easiestIdx = -1;
    let highestEma = -1;
    for (let i = 0; i < this.hof.length - 8; i++) {
      const snap = this.hof[i];
      if (counts[snap.archetype] <= 6) continue;
      const ema = this.agents[0].emaScores.get(`hof:${snap.id}`) ?? 0.5;
      if (ema > highestEma) {
        highestEma = ema;
        easiestIdx = i;
      }
    }
    if (easiestIdx >= 0) {
      this.hof.splice(easiestIdx, 1);
    }
  }

  async train(): Promise<void> {
    const startMs = performance.now();
    const budgetMs = this.cfg.maxWallMinutes * 60 * 1000;
    const devSeedsFast = getDevSeeds(80, 0);
    const devSeedsLeague = getDevSeeds(30, 500);

    this.log(
      `[PPO League] Starting 4-archetype league (${this.actorSizes.join('-')}, weights=${this.agents[0].actor.totalWeights}) on ${this.pool.numWorkers} workers for ${this.cfg.maxWallMinutes.toFixed(1)} min`,
    );

    while (true) {
      const elapsedMs = performance.now() - startMs;
      if (elapsedMs >= budgetMs) break;
      const progress = Math.min(1.0, elapsedMs / budgetMs);
      this.iter++;

      const tIter0 = performance.now();
      const agentPayloads: AgentSyncPayload[] = this.agents.map((a) => ({
        agentIdx: a.idx,
        archetype: a.archetype,
        actorSizes: this.actorSizes,
        criticSizes: this.criticSizes,
        actorParams: a.actor.getParams(),
        criticParams: a.critic.getParams(),
        logStd: [a.logStd[0], a.logStd[1]],
      }));

      const matchBatches = this.buildIterationMatches(progress);
      const rolloutResults = await this.pool.runRollouts(
        matchBatches,
        agentPayloads,
        this.cfg.gamma,
        this.cfg.gaeLambda,
      );

      const allChunks: AgentRolloutChunk[] = [];
      let iterMatches = 0;
      let iterTicks = 0;
      for (const res of rolloutResults) {
        iterTicks += res.totalTicks;
        for (const ch of res.chunks) allChunks.push(ch);
        for (const st of res.stats) {
          iterMatches++;
          const ag = this.agents[st.agentIdx];
          const prev = ag.emaScores.get(st.opponentKey) ?? 0.5;
          ag.emaScores.set(st.opponentKey, 0.92 * prev + 0.08 * st.score);
        }
      }
      this.totalPhysicsTicks += iterTicks;
      this.totalMatches += matchBatches.reduce((s, arr) => s + arr.length, 0);

      let iterSteps = 0;
      let apexKl = 0;
      let apexVf = 0;
      for (let i = 0; i < 4; i++) {
        const merged = this.mergeAgentChunks(i, allChunks);
        if (!merged) continue;
        iterSteps += merged.steps;
        const epochs = i === 0 ? this.cfg.apexEpochs : this.cfg.specialistEpochs;
        const metrics = await this.updateAgentPpo(this.agents[i], merged, epochs, progress);
        if (i === 0) {
          apexKl = metrics.kl;
          apexVf = metrics.vfLoss;
        }
      }
      this.totalInteractions += iterSteps;

      const dtIter = (performance.now() - tIter0) / 1000;
      if (this.iter % 10 === 0 || this.iter === 1) {
        const minNow = ((performance.now() - startMs) / 60000).toFixed(2);
        const stdNow = Math.exp(this.agents[0].logStd[0]).toFixed(3);
        this.log(
          `[Iter ${this.iter} | ${minNow}m] steps=${iterSteps} (${Math.round(iterSteps / dtIter).toLocaleString()}/s) | std=${stdNow} kl=${apexKl.toFixed(4)} vf=${apexVf.toFixed(4)} | totalSteps=${(this.totalInteractions / 1e6).toFixed(2)}M`,
        );
      }

      if (this.iter % this.cfg.evalInterval === 0) {
        // Check remaining budget before running eval
        if (performance.now() - startMs + 3000 < budgetMs) {
          await this.snapshotToHofAndEvaluate(devSeedsFast, devSeedsLeague);
        }
      } else if (this.iter % this.cfg.hofSnapshotInterval === 0) {
        // Lightweight HoF snapshot addition without full dev eval
        for (let i = 0; i < 4; i++) {
          const id = `h${++this.hofCounter}_${this.agents[i].name}_it${this.iter}`;
          const paramsCopy = this.agents[i].actor.getParams();
          const snap: HofSnapshot = {
            id,
            archetype: i as ArchetypeId,
            iter: this.iter,
            sizes: [...this.actorSizes],
            params: paramsCopy,
            devPracticeScore: 0.5,
          };
          this.hof.push(snap);
          this.pool.registerHofEntry({ hofId: id, sizes: snap.sizes, params: paramsCopy });
          this.agents[0].emaScores.set(`hof:${id}`, 0.5);
        }
        this.pruneHofIfNeeded();
      }
    }

    // Final snapshot & evaluation at end of PPO phase
    await this.snapshotToHofAndEvaluate(devSeedsFast, devSeedsLeague);
  }
}

function clampScalar(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}
