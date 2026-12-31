import { POLICIES } from '../../../src/simulation.ts';
import { FastMLP, createRng, randn } from './mlp.ts';
import { sampleTrainingSeed, getDevSeeds } from './seeds.ts';
import type { WorkerPool } from './worker_pool.ts';
import type { CandidateFitnessSummary, EvalTaskSpec, FitnessMatchupSpec } from './protocol.ts';
import type { EliteCandidate, HofSnapshot } from './ppo_league.ts';
import type { ArchetypeId } from './features.ts';
import { createMirroredNetworkParams } from './snes_league.ts';

const POLICY_NAMES = Object.keys(POLICIES);

function buildLayerAwareSigma(sizes: readonly number[]): Float64Array {
  let total = 0;
  for (let l = 0; l < sizes.length - 1; l++) {
    total += sizes[l + 1] * (sizes[l] + 1);
  }
  const sig = new Float64Array(total);
  let off = 0;
  for (let l = 0; l < sizes.length - 1; l++) {
    const inDim = sizes[l];
    const outDim = sizes[l + 1];
    const isLast = l === sizes.length - 2;
    const wScale = isLast ? 0.32 : Math.min(0.35, 1.35 / Math.sqrt(inDim));
    const bScale = isLast ? 0.22 : 0.18;
    for (let i = 0; i < outDim * inDim; i++) sig[off++] = wScale;
    for (let i = 0; i < outDim; i++) sig[off++] = bScale;
  }
  return sig;
}

function clampVal(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function mutateCoupledNeurons(
  sizes: readonly number[],
  baseParams: Float64Array,
  rng: () => number,
  numNeurons: number,
  scale: number,
): Float64Array {
  const mlp = new FastMLP(sizes, true);
  mlp.setParams(baseParams);

  const numHiddenLayers = mlp.numLayers - 1;
  for (let n = 0; n < numNeurons; n++) {
    const l = Math.floor(rng() * numHiddenLayers);
    const inDim = sizes[l];
    const hidDim = sizes[l + 1];
    const nextDim = sizes[l + 2];
    const neuronIdx = Math.floor(rng() * hidDim);

    const wIn = mlp.weights[l];
    const bIn = mlp.biases[l];
    const wOut = mlp.weights[l + 1];
    const bOut = mlp.biases[l + 1];

    const oldBias = bIn[neuronIdx];
    const oldRestAct = Math.tanh(oldBias);
    const oldOutW = new Float64Array(nextDim);
    for (let k = 0; k < nextDim; k++) oldOutW[k] = wOut[k * hidDim + neuronIdx];

    const mode = rng();
    const rowOff = neuronIdx * inDim;
    if (mode < 0.28 && l === 0) {
      // Sparse sensor-focused detector (2..5 active sensors, crisp threshold bias!)
      for (let j = 0; j < inDim; j++) wIn[rowOff + j] = 0;
      const numActive = 2 + Math.floor(rng() * 4);
      for (let a = 0; a < numActive; a++) {
        const col = Math.floor(rng() * inDim);
        wIn[rowOff + col] = randn(rng) * scale * 1.6;
      }
      bIn[neuronIdx] = (rng() * 2 - 1) * 2.4;
    } else if (mode < 0.55) {
      // Full neuron replacement
      for (let j = 0; j < inDim; j++) {
        wIn[rowOff + j] = randn(rng) * scale * (1.25 / Math.sqrt(inDim));
      }
      bIn[neuronIdx] = (rng() * 2 - 1) * 2.0;
    } else {
      // Additive coupled perturbation
      for (let j = 0; j < inDim; j++) {
        wIn[rowOff + j] += randn(rng) * scale * (0.85 / Math.sqrt(inDim));
      }
      bIn[neuronIdx] = oldBias + randn(rng) * scale * 0.55;
    }

    const newRestAct = Math.tanh(bIn[neuronIdx]);
    for (let k = 0; k < nextDim; k++) {
      const idx = k * hidDim + neuronIdx;
      if (mode < 0.55) {
        wOut[idx] = randn(rng) * scale * 0.50;
      } else {
        wOut[idx] += randn(rng) * scale * 0.32;
      }
      if (rng() < 0.72) {
        bOut[k] += oldOutW[k] * oldRestAct - wOut[idx] * newRestAct;
      }
    }
  }

  return mlp.getParams();
}

function crossoverNeurons(
  sizes: readonly number[],
  parentA: Float64Array,
  parentB: Float64Array,
  rng: () => number,
): Float64Array {
  const mlpA = new FastMLP(sizes, true);
  const mlpB = new FastMLP(sizes, true);
  mlpA.setParams(parentA);
  mlpB.setParams(parentB);

  const inheritRate = 0.20 + 0.35 * rng();
  for (let l = 0; l < mlpA.numLayers - 1; l++) {
    const inDim = sizes[l];
    const outDim = sizes[l + 1];
    const nextOut = sizes[l + 2];
    const wA = mlpA.weights[l];
    const bA = mlpA.biases[l];
    const wB = mlpB.weights[l];
    const bB = mlpB.biases[l];

    for (let i = 0; i < outDim; i++) {
      if (rng() < inheritRate) {
        const ro = i * inDim;
        for (let j = 0; j < inDim; j++) wA[ro + j] = wB[ro + j];
        bA[i] = bB[i];
        for (let k = 0; k < nextOut; k++) {
          mlpA.weights[l + 1][k * outDim + i] = mlpB.weights[l + 1][k * outDim + i];
        }
      }
    }
  }

  const last = mlpA.numLayers - 1;
  const alpha = 0.3 + 0.4 * rng();
  for (let i = 0; i < sizes[last + 1]; i++) {
    mlpA.biases[last][i] = alpha * mlpA.biases[last][i] + (1 - alpha) * mlpB.biases[last][i];
  }
  return mlpA.getParams();
}

function mutateSparseHeavyTail(
  baseParams: Float64Array,
  layerSigma: Float64Array,
  rng: () => number,
  prob: number,
  scale: number,
): Float64Array {
  const out = baseParams.slice();
  for (let j = 0; j < out.length; j++) {
    if (rng() < prob) {
      const step =
        rng() < 0.22
          ? Math.tan(Math.PI * (clampVal(rng(), 0.02, 0.98) - 0.5)) * 0.25
          : randn(rng);
      out[j] += layerSigma[j] * scale * step;
    }
  }
  return out;
}

interface IslandState {
  id: 0 | 1 | 2 | 3;
  name: string;
  speciesFitnessMode: 0 | 1 | 2;
  champion: Float64Array;
  secondBest: Float64Array;
  lastStepDir: Float64Array; // Momentum direction from previous successful improvement!
  hasStepDir: boolean;
  stagnationGens: number;
  emaScores: Map<string, number>;
}

export interface EvoRacingConfig {
  seed: number;
  actorHidden: number[]; // e.g. [64, 48, 32]
  stage1Pop: number; // e.g. 80 candidates screened per generation (8 per worker!)
  stage2Finalists: number; // e.g. 10 finalists deep-verified on 5x more seeds (1 per worker!)
  endgameProb: number;
  evalEveryGens: number;
  hofEveryGens: number;
  maxHofSize: number;
  maxWallMinutes: number;
  onLog?: (msg: string) => void;
}

function sampleWeightedIdx(weights: number[], rng: () => number): number {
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

/**
 * Minimax-aware tournament fitness aggregation:
 * Combines weighted mean fitness (72%) with worst-quartile opponent score rate (28%)
 * so no candidate can ever sacrifice one opponent (e.g. Circler) to over-specialize on another!
 */
function computeRobustScore(sum: CandidateFitnessSummary, matchups: FitnessMatchupSpec[]): number {
  const oppRates: number[] = [];
  for (let m = 0; m < matchups.length; m++) {
    if (sum.oppGames[m] > 0) {
      oppRates.push(sum.oppPoints[m] / sum.oppGames[m]);
    }
  }
  if (oppRates.length === 0) return sum.fitness;
  oppRates.sort((a, b) => a - b); // Ascending: worst opponents first!
  const kWorst = Math.max(1, Math.ceil(oppRates.length * 0.25));
  let worstSum = 0;
  for (let i = 0; i < kWorst; i++) worstSum += oppRates[i];
  const cvarWorstRate = worstSum / kWorst; // in [0, 1]
  // Map [0, 1] -> [-100, +100] to match sum.fitness scale
  const cvarFitness = (cvarWorstRate - 0.5) * 200.0;
  return 0.72 * sum.fitness + 0.28 * cvarFitness;
}

export class EvoRacingTrainer {
  readonly cfg: EvoRacingConfig;
  readonly pool: WorkerPool;
  readonly rng: () => number;
  readonly actorSizes: number[];
  readonly paramDim: number;
  readonly layerSigma: Float64Array;
  readonly islands: IslandState[] = [];
  readonly hof: HofSnapshot[] = [];
  readonly elites: EliteCandidate[] = [];

  gen = 0;
  totalMatches = 0;
  totalPhysicsTicks = 0;
  private hofCounter = 0;

  constructor(cfg: EvoRacingConfig, pool: WorkerPool) {
    this.cfg = cfg;
    this.pool = pool;
    this.rng = createRng(cfg.seed);
    this.actorSizes = [15, ...cfg.actorHidden, 2];
    this.layerSigma = buildLayerAwareSigma(this.actorSizes);
    this.paramDim = this.layerSigma.length;

    const specs: { id: 0 | 1 | 2 | 3; name: string; mode: 0 | 1 | 2; gain: number }[] = [
      { id: 0, name: 'Apex', mode: 0, gain: 0.65 },
      { id: 1, name: 'Vanguard', mode: 1, gain: 0.85 },
      { id: 2, name: 'Matador', mode: 0, gain: 0.55 },
      { id: 3, name: 'Sentinel', mode: 2, gain: 0.50 },
    ];

    for (const sp of specs) {
      const m1 = new FastMLP(this.actorSizes, true, this.rng, sp.gain);
      const m2 = new FastMLP(this.actorSizes, true, this.rng, sp.gain);
      const ema = new Map<string, number>();
      for (const p of POLICY_NAMES) ema.set(`policy:${p}`, 0.5);
      this.islands.push({
        id: sp.id,
        name: sp.name,
        speciesFitnessMode: sp.mode,
        champion: m1.getParams(),
        secondBest: m2.getParams(),
        lastStepDir: new Float64Array(this.paramDim),
        hasStepDir: false,
        stagnationGens: 0,
        emaScores: ema,
      });
    }
  }

  private log(msg: string): void {
    if (this.cfg.onLog) this.cfg.onLog(msg);
    else console.log(msg);
  }

  private registerSnapshotPairInHof(
    baseTag: string,
    archetype: ArchetypeId,
    params: Float64Array,
    devPracScore: number,
  ): void {
    const idOrig = `${baseTag}`;
    const pOrig = params.slice();
    this.hof.push({
      id: idOrig,
      archetype,
      iter: this.gen,
      sizes: [...this.actorSizes],
      params: pOrig,
      devPracticeScore: devPracScore,
    });
    this.pool.registerHofEntry({ hofId: idOrig, sizes: this.actorSizes, params: pOrig });

    const idMir = `${baseTag}_mir`;
    const pMir = createMirroredNetworkParams(this.actorSizes, pOrig);
    this.hof.push({
      id: idMir,
      archetype,
      iter: this.gen,
      sizes: [...this.actorSizes],
      params: pMir,
      devPracticeScore: devPracScore,
    });
    this.pool.registerHofEntry({ hofId: idMir, sizes: this.actorSizes, params: pMir });

    for (const isl of this.islands) {
      isl.emaScores.set(`hof:${idOrig}`, 0.5);
      isl.emaScores.set(`hof:${idMir}`, 0.5);
    }
  }

  private buildStageMatchups(isl: IslandState, seedsPerOpp: number, numHofTarget: number): {
    matchups: FitnessMatchupSpec[];
    customOpponents: { id: string; sizes: number[]; params: Float64Array }[];
  } {
    const matchups: FitnessMatchupSpec[] = [];
    const customOpponents: { id: string; sizes: number[]; params: Float64Array }[] = [];

    // 1. All 4 POLICIES with PFSP adaptive weighting
    for (const pol of POLICY_NAMES) {
      const ema = isl.emaScores.get(`policy:${pol}`) ?? 0.5;
      const pfspW = 0.75 + 3.2 * Math.pow(Math.max(0, 1.0 - ema), 1.35);
      matchups.push({
        opponentKind: 'policy',
        opponentId: pol,
        seeds: Array.from({ length: seedsPerOpp }, () => sampleTrainingSeed(this.rng)),
        weight: pfspW,
        endgameCurriculum: false,
      });
    }

    // 2. All 4 live island champions (randomly normal or bilateral-mirrored)
    for (const peer of this.islands) {
      const useMir = this.rng() < 0.5;
      const cid = `live_${peer.name}${useMir ? '_mir' : ''}`;
      customOpponents.push({
        id: cid,
        sizes: this.actorSizes,
        params: useMir ? createMirroredNetworkParams(this.actorSizes, peer.champion) : peer.champion.slice(),
      });
      matchups.push({
        opponentKind: 'custom',
        opponentId: cid,
        seeds: Array.from({ length: seedsPerOpp }, () => sampleTrainingSeed(this.rng)),
        weight: peer.id === isl.id ? 0.95 : 1.30,
        endgameCurriculum: this.rng() < this.cfg.endgameProb,
      });
    }

    // 3. PFSP Hall-of-Fame historical opponents (hardest snapshots get quadratic priority!)
    if (this.hof.length > 0) {
      const weights = this.hof.map((snap) => {
        const ema = isl.emaScores.get(`hof:${snap.id}`) ?? 0.5;
        return Math.pow(Math.max(0, 1.0 - ema), 2.0) + 0.03;
      });
      const picked = new Set<string>();
      for (let k = 0; k < Math.min(numHofTarget, this.hof.length); k++) {
        const idx = sampleWeightedIdx(weights, this.rng);
        const snap = this.hof[idx];
        if (picked.has(snap.id)) continue;
        picked.add(snap.id);
        matchups.push({
          opponentKind: 'hof',
          opponentId: snap.id,
          seeds: Array.from({ length: seedsPerOpp }, () => sampleTrainingSeed(this.rng)),
          weight: 1.25,
          endgameCurriculum: this.rng() < this.cfg.endgameProb,
        });
      }
    }

    return { matchups, customOpponents };
  }

  private generateIslandPopulation(isl: IslandState, popSize: number, progress: number): Float64Array[] {
    const cands: Float64Array[] = [];
    // Candidate 0: Strict incumbent champion!
    cands.push(isl.champion.slice());
    // Candidate 1: Second-best on this island
    cands.push(isl.secondBest.slice());

    // Candidate 2..4: Directional momentum extrapolation if last gen succeeded!
    if (isl.hasStepDir) {
      for (const alpha of [0.55, 1.15]) {
        const extrap = new Float64Array(this.paramDim);
        for (let j = 0; j < this.paramDim; j++) {
          extrap[j] = isl.champion[j] + alpha * isl.lastStepDir[j];
        }
        cands.push(extrap);
      }
    }

    // Boost exploration automatically if an island stagnates for >8 generations!
    const stagBoost = isl.stagnationGens >= 8 ? 1.45 : 1.0;
    const baseScale = (0.30 + 0.70 * (1.0 - 0.65 * progress)) * stagBoost;

    const crossPool: Float64Array[] = [
      ...this.islands.map((x) => x.champion),
      ...this.elites.slice(0, 5).map((e) => e.params),
    ];

    while (cands.length < popSize) {
      // 75% mutate from island champion, 15% from secondBest, 10% from elite/peer
      const rPar = this.rng();
      const parent =
        rPar < 0.75
          ? isl.champion
          : rPar < 0.90
            ? isl.secondBest
            : crossPool[Math.floor(this.rng() * crossPool.length)];

      const u = this.rng();
      if (u < 0.42) {
        // Coupled 1..4 hidden-neuron mutation (surgical feature/maneuver discovery!)
        const numN = 1 + Math.floor(this.rng() * 4);
        const sc = (0.30 + 0.95 * this.rng()) * baseScale;
        cands.push(mutateCoupledNeurons(this.actorSizes, parent, this.rng, numN, sc));
      } else if (u < 0.68) {
        // Sparse heavy-tailed Cauchy + Gaussian jump
        const prob = 0.02 + 0.16 * this.rng();
        const sc = (0.20 + 0.80 * this.rng()) * baseScale;
        cands.push(mutateSparseHeavyTail(parent, this.layerSigma, this.rng, prob, sc));
      } else if (u < 0.86) {
        // Neuron-wise crossover across islands/elites + light mutation
        let mate = crossPool[Math.floor(this.rng() * crossPool.length)];
        if (this.rng() < 0.35) {
          // Crossover with a mirrored elite to synthesize bilateral maneuvers into one brain!!
          mate = createMirroredNetworkParams(this.actorSizes, mate);
        }
        const child = crossoverNeurons(this.actorSizes, parent, mate, this.rng);
        cands.push(mutateSparseHeavyTail(child, this.layerSigma, this.rng, 0.06, 0.18 * baseScale));
      } else {
        // Fine dense Gaussian polish across all weights
        const fineScale = (0.015 + 0.055 * this.rng()) * baseScale;
        cands.push(mutateSparseHeavyTail(parent, this.layerSigma, this.rng, 1.0, fineScale));
      }
    }

    return cands;
  }

  private async addHofAndEvaluate(devPracSeeds: number[], devLeagueSeeds: number[]): Promise<void> {
    const fullParamsList = this.islands.map((isl) => isl.champion.slice());
    const tasks: EvalTaskSpec[] = [];

    for (let s = 0; s < 4; s++) {
      for (const pol of POLICY_NAMES) {
        tasks.push({
          candidateIdx: s,
          opponentKind: 'policy',
          opponentId: pol,
          seeds: devPracSeeds,
        });
      }
    }

    const hofSubset = this.selectHardHofSubset(14);
    for (let s = 0; s < 4; s++) {
      for (const snap of hofSubset) {
        tasks.push({
          candidateIdx: s,
          opponentKind: 'hof',
          opponentId: snap.id,
          seeds: devLeagueSeeds,
        });
      }
    }

    const res = await this.pool.evalMatchesParallel(this.actorSizes, fullParamsList, tasks);
    const pPts = [0, 0, 0, 0];
    const pGms = [0, 0, 0, 0];
    const lPts = [0, 0, 0, 0];
    const lGms = [0, 0, 0, 0];

    for (const r of res) {
      if (r.opponentId.startsWith('policy:')) {
        pPts[r.candidateIdx] += r.points;
        pGms[r.candidateIdx] += r.games;
      } else {
        lPts[r.candidateIdx] += r.points;
        lGms[r.candidateIdx] += r.games;
      }
    }

    const combScores = [0, 1, 2, 3].map((s) => {
      const ps = pGms[s] > 0 ? pPts[s] / pGms[s] : 0.5;
      const ls = lGms[s] > 0 ? lPts[s] / lGms[s] : ps;
      return lGms[s] > 0 ? 0.38 * ps + 0.62 * ls : ps;
    });

    let topIdx = 0;
    for (let s = 1; s < 4; s++) if (combScores[s] > combScores[topIdx]) topIdx = s;

    const bestPolBreak: Record<string, string> = {};
    for (const r of res) {
      if (r.candidateIdx === topIdx && r.opponentId.startsWith('policy:')) {
        const pName = r.opponentId.slice('policy:'.length);
        bestPolBreak[pName] = `${((100 * r.points) / r.games).toFixed(1)}%`;
      }
    }

    // Soft island migration: if another island leads Apex by > 3.5% on held-out DEV, seed Apex's secondBest (keeping Apex's champion intact for diversity!)
    if (topIdx !== 0 && combScores[topIdx] > combScores[0] + 0.035) {
      this.islands[0].secondBest.set(this.islands[topIdx].champion);
    }

    for (let s = 0; s < 4; s++) {
      const pScore = pGms[s] > 0 ? pPts[s] / pGms[s] : 0.5;
      const lScore = lGms[s] > 0 ? lPts[s] / lGms[s] : pScore;
      const comb = combScores[s];

      const baseTag = `r${++this.hofCounter}_${this.islands[s].name}_g${this.gen}`;
      this.registerSnapshotPairInHof(baseTag, s as ArchetypeId, fullParamsList[s], pScore);

      this.elites.push({
        tag: baseTag,
        iter: this.gen,
        archetype: s as ArchetypeId,
        sizes: [...this.actorSizes],
        params: fullParamsList[s].slice(),
        devPracticeScore: pScore,
        devLeagueScore: lScore,
        combinedScore: comb,
      });
    }

    this.elites.sort((a, b) => b.combinedScore - a.combinedScore);
    if (this.elites.length > 20) this.elites.length = 20;
    this.pruneHof();

    const summaryStr = [0, 1, 2, 3]
      .map((s) => `${this.islands[s].name.slice(0, 3)}=${((100 * pPts[s]) / Math.max(1, pGms[s])).toFixed(1)}%`)
      .join(' ');
    const topLeague = lGms[topIdx] > 0 ? ((100 * lPts[topIdx]) / lGms[topIdx]).toFixed(1) : 'n/a';
    const polStr = POLICY_NAMES.map((p) => `${p.slice(0, 3)}=${bestPolBreak[p] ?? '-'}`).join(' ');
    this.log(
      `[Eval gen=${this.gen}] Top(${this.islands[topIdx].name}): Prac=[${polStr}] League=${topLeague}% | Islands=[${summaryStr}] | HoF=${this.hof.length}`,
    );
  }

  private selectHardHofSubset(maxCount: number): HofSnapshot[] {
    if (this.hof.length <= maxCount) return [...this.hof];
    const scored = this.hof.map((snap) => {
      const ema = this.islands[0].emaScores.get(`hof:${snap.id}`) ?? 0.5;
      return { snap, val: 0.62 * (1.0 - ema) + 0.38 * snap.devPracticeScore };
    });
    scored.sort((a, b) => b.val - a.val);
    return scored.slice(0, maxCount).map((x) => x.snap);
  }

  private pruneHof(): void {
    while (this.hof.length > this.cfg.maxHofSize) {
      let easiestIdx = -1;
      let bestEma = -1;
      for (let i = 0; i < this.hof.length - 16; i++) {
        const ema = this.islands[0].emaScores.get(`hof:${this.hof[i].id}`) ?? 0.5;
        if (ema > bestEma) {
          bestEma = ema;
          easiestIdx = i;
        }
      }
      if (easiestIdx >= 0) this.hof.splice(easiestIdx, 1);
      else break;
    }
  }

  async train(): Promise<void> {
    const startMs = performance.now();
    const budgetMs = this.cfg.maxWallMinutes * 60 * 1000;
    const devPracSeeds = getDevSeeds(60, 0);
    const devLeagueSeeds = getDevSeeds(25, 500);

    // Schedule cycle: [Apex, Vanguard, Apex, Matador, Sentinel] => 40% Apex + 20% each specialist island
    const schedule: (0 | 1 | 2 | 3)[] = [0, 1, 0, 2, 3];

    this.log(
      `[2-Stage Racing Neuro-Genetic League] Arch=${this.actorSizes.join('-')} (params=${this.paramDim}) | Stage1=${this.cfg.stage1Pop} -> Stage2=${this.cfg.stage2Finalists} | Workers=${this.pool.numWorkers} | Budget=${this.cfg.maxWallMinutes.toFixed(2)}m`,
    );

    let lastEvalGen = -1;
    while (performance.now() - startMs < budgetMs) {
      const elapsed = performance.now() - startMs;
      const progress = Math.min(1.0, elapsed / budgetMs);
      this.gen++;

      const t0 = performance.now();
      const islIdx = schedule[(this.gen - 1) % schedule.length];
      const isl = this.islands[islIdx];

      // STAGE 1: Screen `stage1Pop` (e.g. 80) candidates on fast 1-seed-per-opponent CRN matchups
      const stage1Cands = this.generateIslandPopulation(isl, this.cfg.stage1Pop, progress);
      const s1Setup = this.buildStageMatchups(isl, 1, progress < 0.15 ? 2 : 4);
      const s1Summaries = await this.pool.evalFitnessParallel(
        this.actorSizes,
        stage1Cands,
        isl.speciesFitnessMode,
        s1Setup.matchups,
        s1Setup.customOpponents,
      );

      let genGames = 0;
      let genTicks = 0;
      const s1Scores = new Float64Array(s1Summaries.length);
      for (let i = 0; i < s1Summaries.length; i++) {
        genGames += s1Summaries[i].games;
        genTicks += s1Summaries[i].totalTicks;
        s1Scores[i] = computeRobustScore(s1Summaries[i], s1Setup.matchups);
      }

      // Pick Top (stage2Finalists - 1) challengers + ALWAYS include Candidate 0 (incumbent champion!)
      const challengerOrder = Array.from({ length: stage1Cands.length - 1 }, (_, i) => i + 1);
      challengerOrder.sort((a, b) => s1Scores[b] - s1Scores[a]);
      const finalistOrigIndices = [0, ...challengerOrder.slice(0, this.cfg.stage2Finalists - 1)];
      const finalistCands = finalistOrigIndices.map((idx) => stage1Cands[idx]);

      // STAGE 2: Deep verification of the finalists (1 per worker!) on 2 fresh seeds x 2 sides per opponent!
      const s2Setup = this.buildStageMatchups(isl, 2, progress < 0.15 ? 3 : 5);
      const s2Summaries = await this.pool.evalFitnessParallel(
        this.actorSizes,
        finalistCands,
        isl.speciesFitnessMode,
        s2Setup.matchups,
        s2Setup.customOpponents,
      );

      const totalFinalistScores = new Float64Array(finalistCands.length);
      for (let f = 0; f < finalistCands.length; f++) {
        genGames += s2Summaries[f].games;
        genTicks += s2Summaries[f].totalTicks;
        const origIdx = finalistOrigIndices[f];
        const s2Score = computeRobustScore(s2Summaries[f], s2Setup.matchups);
        // Combine Stage 1 (33% weight, 1 seed) + Stage 2 (67% weight, 2 seeds) = 3-seed x 2-side common-random-number precision!
        totalFinalistScores[f] = 0.33 * s1Scores[origIdx] + 0.67 * s2Score;
      }

      this.totalMatches += genGames;
      this.totalPhysicsTicks += genTicks;

      // Update PFSP EMA from incumbent champion's Stage 2 performance (finalist 0!)
      const champS2 = s2Summaries[0];
      for (let m = 0; m < s2Setup.matchups.length; m++) {
        if (champS2.oppGames[m] <= 0) continue;
        const spec = s2Setup.matchups[m];
        if (spec.opponentKind === 'custom') continue;
        const key = `${spec.opponentKind}:${spec.opponentId}`;
        const obsRate = champS2.oppPoints[m] / champS2.oppGames[m];
        const prev = isl.emaScores.get(key) ?? 0.5;
        isl.emaScores.set(key, 0.85 * prev + 0.15 * obsRate);
      }

      // Find winning finalist (must beat incumbent finalist 0 by small margin 0.15 to prevent noisy drift)
      let bestF = 0;
      for (let f = 1; f < finalistCands.length; f++) {
        if (totalFinalistScores[f] > totalFinalistScores[bestF] + (bestF === 0 ? 0.15 : 0.0)) {
          bestF = f;
        }
      }

      const promoted = bestF > 0;
      if (promoted) {
        const newChamp = finalistCands[bestF];
        for (let j = 0; j < this.paramDim; j++) {
          isl.lastStepDir[j] = newChamp[j] - isl.champion[j];
        }
        isl.hasStepDir = true;
        isl.secondBest = isl.champion.slice();
        isl.champion = newChamp.slice();
        isl.stagnationGens = 0;
      } else {
        isl.hasStepDir = false;
        isl.stagnationGens++;
        // Still update secondBest if best challenger was competitive
        let bestChallengerF = 1;
        for (let f = 2; f < finalistCands.length; f++) {
          if (totalFinalistScores[f] > totalFinalistScores[bestChallengerF]) bestChallengerF = f;
        }
        if (totalFinalistScores[bestChallengerF] > totalFinalistScores[0] - 4.0) {
          isl.secondBest = finalistCands[bestChallengerF].slice();
        }
      }

      const dt = (performance.now() - t0) / 1000;
      if (this.gen % 15 === 0 || this.gen === 1) {
        const minNow = ((performance.now() - startMs) / 60000).toFixed(2);
        const winSummary = s2Summaries[bestF];
        const winPct = ((100 * winSummary.points) / Math.max(1, winSummary.games)).toFixed(1);
        const avgSec = (genTicks / Math.max(1, genGames) / 60).toFixed(1);
        this.log(
          `[Gen ${this.gen} | ${minNow}m | ${isl.name}] games=${genGames} (${Math.round(genGames / dt).toLocaleString()}/s, avg=${avgSec}s) | win=${winPct}% robustFit=${totalFinalistScores[bestF].toFixed(1)}${promoted ? ' ★PROMOTED' : ''}`,
        );
      }

      if (this.gen % this.cfg.evalEveryGens === 0) {
        if (performance.now() - startMs + 3000 < budgetMs) {
          await this.addHofAndEvaluate(devPracSeeds, devLeagueSeeds);
          lastEvalGen = this.gen;
        }
      } else if (this.gen % this.cfg.hofEveryGens === 0) {
        for (let s = 0; s < 4; s++) {
          const baseTag = `r${++this.hofCounter}_${this.islands[s].name}_g${this.gen}`;
          this.registerSnapshotPairInHof(baseTag, s as ArchetypeId, this.islands[s].champion, 0.5);
        }
        this.pruneHof();
      }
    }

    if (lastEvalGen !== this.gen) {
      await this.addHofAndEvaluate(devPracSeeds, devLeagueSeeds);
    }
  }

  getCurrentFullCandidates(): { tag: string; params: Float64Array }[] {
    return this.islands.map((isl) => ({
      tag: `final_${isl.name}_g${this.gen}`,
      params: isl.champion.slice(),
    }));
  }
}
