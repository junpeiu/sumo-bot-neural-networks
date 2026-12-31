import { POLICIES } from '../../../src/simulation.ts';
import { FastMLP, createRng, randn } from './mlp.ts';
import { sampleTrainingSeed, getDevSeeds } from './seeds.ts';
import type { WorkerPool } from './worker_pool.ts';
import type { EvalTaskSpec, FitnessMatchupSpec } from './protocol.ts';
import type { EliteCandidate, HofSnapshot } from './ppo_league.ts';
import type { ArchetypeId } from './features.ts';

const POLICY_NAMES = Object.keys(POLICIES);
const ODD_SENSOR_COLS = [1, 2, 4, 7, 10, 11] as const;

/**
 * Constructs the exact bilateral mirror twin `mirrorParams` of any dense MLP ([15, ..., 2]):
 * `MLP_mirror(obs) === swap(MLP(mirror(obs)))`.
 */
export function createMirroredNetworkParams(sizes: readonly number[], params: Float64Array): Float64Array {
  const mlp = new FastMLP(sizes, true);
  mlp.setParams(params);

  const w0 = mlp.weights[0];
  const out0 = sizes[1];
  for (let i = 0; i < out0; i++) {
    const rowOff = i * 15;
    for (const col of ODD_SENSOR_COLS) {
      w0[rowOff + col] = -w0[rowOff + col];
    }
  }

  const last = mlp.numLayers - 1;
  const inLast = sizes[last];
  const wLast = mlp.weights[last];
  const bLast = mlp.biases[last];
  for (let j = 0; j < inLast; j++) {
    const tmp = wLast[j];
    wLast[j] = wLast[inLast + j];
    wLast[inLast + j] = tmp;
  }
  const bTmp = bLast[0];
  bLast[0] = bLast[1];
  bLast[1] = bTmp;

  return mlp.getParams();
}

function buildDefaultSigma(sizes: readonly number[]): Float64Array {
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
    const wScale = isLast ? 0.30 : Math.min(0.32, 1.30 / Math.sqrt(inDim));
    const bScale = isLast ? 0.20 : 0.16;
    for (let i = 0; i < outDim * inDim; i++) sig[off++] = wScale;
    for (let i = 0; i < outDim; i++) sig[off++] = bScale;
  }
  return sig;
}

/**
 * Applies a coupled hidden-neuron mutation (mutating incoming weights + bias + outgoing weights
 * of `numNeurons` randomly chosen hidden neurons) with baseline bias compensation so existing
 * behavior is preserved outside the new neuron's activation region.
 */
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
    const l = Math.floor(rng() * numHiddenLayers); // hidden layer l (0 .. numLayers-2)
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
    const oldOutWeights = new Float64Array(nextDim);
    for (let k = 0; k < nextDim; k++) {
      oldOutWeights[k] = wOut[k * hidDim + neuronIdx];
    }

    const replaceCompletely = rng() < 0.35;
    const rowOff = neuronIdx * inDim;
    for (let j = 0; j < inDim; j++) {
      if (replaceCompletely) {
        wIn[rowOff + j] = randn(rng) * scale * (1.2 / Math.sqrt(inDim));
      } else {
        wIn[rowOff + j] += randn(rng) * scale * (0.8 / Math.sqrt(inDim));
      }
    }
    bIn[neuronIdx] = replaceCompletely ? (rng() * 2 - 1) * 2.2 : oldBias + randn(rng) * scale * 0.6;
    const newRestAct = Math.tanh(bIn[neuronIdx]);

    for (let k = 0; k < nextDim; k++) {
      const idx = k * hidDim + neuronIdx;
      if (replaceCompletely) {
        wOut[idx] = randn(rng) * scale * 0.45;
      } else {
        wOut[idx] += randn(rng) * scale * 0.30;
      }
      // Bias-compensate next layer at zero-input rest activation so rest behavior doesn't jump wildly
      if (rng() < 0.7) {
        bOut[k] += oldOutWeights[k] * oldRestAct - wOut[idx] * newRestAct;
      }
    }
  }

  return mlp.getParams();
}

/**
 * Neuron-wise crossover between two parent MLPs of identical architecture:
 * Each hidden neuron (along with its complete incoming fan-in row and bias) is inherited intact
 * from either Parent A or Parent B, avoiding the "competing conventions" problem!
 */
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

  const alpha = 0.25 + 0.5 * rng();
  for (let l = 0; l < mlpA.numLayers; l++) {
    const inDim = sizes[l];
    const outDim = sizes[l + 1];
    const wA = mlpA.weights[l];
    const bA = mlpA.biases[l];
    const wB = mlpB.weights[l];
    const bB = mlpB.biases[l];

    if (l < mlpA.numLayers - 1) {
      for (let i = 0; i < outDim; i++) {
        if (rng() < 0.5) {
          // Inherit entire neuron i from parent B
          const ro = i * inDim;
          for (let j = 0; j < inDim; j++) wA[ro + j] = wB[ro + j];
          bA[i] = bB[i];
          // Also inherit outgoing column i in next layer from parent B
          const nextOut = sizes[l + 2];
          for (let k = 0; k < nextOut; k++) {
            mlpA.weights[l + 1][k * outDim + i] = mlpB.weights[l + 1][k * outDim + i];
          }
        }
      }
    } else {
      // Blend output biases gently
      for (let i = 0; i < outDim; i++) {
        bA[i] = alpha * bA[i] + (1 - alpha) * bB[i];
      }
    }
  }

  return mlpA.getParams();
}

function mutateSparseHeavyTail(
  baseParams: Float64Array,
  defaultSigma: Float64Array,
  rng: () => number,
  prob: number,
  scale: number,
): Float64Array {
  const out = baseParams.slice();
  for (let j = 0; j < out.length; j++) {
    if (rng() < prob) {
      // Mixture of Gaussian and heavy-tailed Cauchy jump to escape narrow local traps
      const step =
        rng() < 0.25
          ? Math.tan(Math.PI * (clampVal(rng(), 0.02, 0.98) - 0.5)) * 0.25
          : randn(rng);
      out[j] += defaultSigma[j] * scale * step;
    }
  }
  return out;
}

interface SnesSpeciesState {
  id: 0 | 1 | 2;
  name: string;
  mu: Float64Array;
  sigma: Float64Array;
  mMu: Float64Array;
  vMu: Float64Array;
  stepCount: number;
  emaScores: Map<string, number>;
}

export interface SnesLeagueConfig {
  seed: number;
  actorHidden: number[];
  popPairs: number;
  lrMu: number;
  lrSigma: number;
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

function computeNesUtilities(fitness: Float64Array): Float64Array {
  const N = fitness.length;
  const order = Array.from({ length: N }, (_, i) => i);
  order.sort((a, b) => fitness[b] - fitness[a]);

  const raw = new Float64Array(N);
  const logHalf = Math.log(N / 2 + 1);
  let sumPos = 0;
  for (let rank = 0; rank < N; rank++) {
    const val = Math.max(0, logHalf - Math.log(rank + 1));
    raw[order[rank]] = val;
    sumPos += val;
  }
  const invN = 1.0 / N;
  for (let i = 0; i < N; i++) {
    raw[i] = raw[i] / sumPos - invN;
  }
  return raw;
}

export class SnesLeagueTrainer {
  readonly cfg: SnesLeagueConfig;
  readonly pool: WorkerPool;
  readonly rng: () => number;
  readonly actorSizes: number[];
  readonly paramDim: number;
  readonly defaultSigma: Float64Array;
  readonly species: SnesSpeciesState[] = [];
  readonly hof: HofSnapshot[] = [];
  readonly elites: EliteCandidate[] = [];

  // Elitist Neuro-Genetic Innovator state (4th co-evolving member!)
  innovatorBest: Float64Array;
  innovatorArchive: Float64Array[] = [];

  gen = 0;
  totalMatches = 0;
  totalPhysicsTicks = 0;
  private hofCounter = 0;

  constructor(cfg: SnesLeagueConfig, pool: WorkerPool) {
    this.cfg = cfg;
    this.pool = pool;
    this.rng = createRng(cfg.seed);
    this.actorSizes = [15, ...cfg.actorHidden, 2];
    this.defaultSigma = buildDefaultSigma(this.actorSizes);
    this.paramDim = this.defaultSigma.length;

    const names = ['Apex', 'Vanguard', 'Sentinel'];
    for (let s = 0; s < 3; s++) {
      const initMlp = new FastMLP(this.actorSizes, true, this.rng, 0.65);
      const emaScores = new Map<string, number>();
      for (const p of POLICY_NAMES) emaScores.set(`policy:${p}`, 0.5);
      const initParams = initMlp.getParams();
      this.species.push({
        id: s as 0 | 1 | 2,
        name: names[s],
        mu: initParams,
        sigma: this.defaultSigma.slice(),
        mMu: new Float64Array(this.paramDim),
        vMu: new Float64Array(this.paramDim),
        stepCount: 0,
        emaScores,
      });
      this.innovatorArchive.push(initParams.slice());
    }
    const innoMlp = new FastMLP(this.actorSizes, true, this.rng, 0.8);
    this.innovatorBest = innoMlp.getParams();
    this.innovatorArchive.push(this.innovatorBest.slice());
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

    for (const sp of this.species) {
      sp.emaScores.set(`hof:${idOrig}`, 0.5);
      sp.emaScores.set(`hof:${idMir}`, 0.5);
    }
  }

  private buildMatchups(sp: SnesSpeciesState, progress: number): {
    matchups: FitnessMatchupSpec[];
    customOpponents: { id: string; sizes: number[]; params: Float64Array }[];
  } {
    const matchups: FitnessMatchupSpec[] = [];
    const customOpponents: { id: string; sizes: number[]; params: Float64Array }[] = [];

    // 1. All 4 POLICIES (1-2 common seeds x 2 sides = 2-4 games each => ultra-fast generations + exact CRN variance reduction!)
    const seedsPerPol = progress < 0.15 ? 2 : 1;
    for (const pol of POLICY_NAMES) {
      const ema = sp.emaScores.get(`policy:${pol}`) ?? 0.5;
      const pfspW = 0.70 + 3.0 * Math.pow(Math.max(0, 1.0 - ema), 1.3);
      matchups.push({
        opponentKind: 'policy',
        opponentId: pol,
        seeds: Array.from({ length: seedsPerPol }, () => sampleTrainingSeed(this.rng)),
        weight: pfspW,
        endgameCurriculum: false,
      });
    }

    // 2. Live peer species + Innovator champion (normal or mirrored)
    const livePool = [
      { name: 'Apex', params: this.species[0].mu },
      { name: 'Vanguard', params: this.species[1].mu },
      { name: 'Sentinel', params: this.species[2].mu },
      { name: 'Innovator', params: this.innovatorBest },
    ];
    for (const peer of livePool) {
      const useMirror = this.rng() < 0.5;
      const customId = `live_${peer.name}${useMirror ? '_mir' : ''}`;
      customOpponents.push({
        id: customId,
        sizes: this.actorSizes,
        params: useMirror ? createMirroredNetworkParams(this.actorSizes, peer.params) : peer.params.slice(),
      });
      matchups.push({
        opponentKind: 'custom',
        opponentId: customId,
        seeds: [sampleTrainingSeed(this.rng)],
        weight: 1.2,
        endgameCurriculum: this.rng() < this.cfg.endgameProb,
      });
    }

    // 3. PFSP Hall-of-Fame historical opponents
    if (this.hof.length > 0) {
      const numHof = progress < 0.15 ? 2 : 4;
      const weights = this.hof.map((snap) => {
        const ema = sp.emaScores.get(`hof:${snap.id}`) ?? 0.5;
        return Math.pow(Math.max(0, 1.0 - ema), 2.0) + 0.04;
      });
      const pickedIds = new Set<string>();
      for (let k = 0; k < Math.min(numHof, this.hof.length); k++) {
        const idx = sampleWeightedIdx(weights, this.rng);
        const snap = this.hof[idx];
        if (pickedIds.has(snap.id)) continue;
        pickedIds.add(snap.id);
        matchups.push({
          opponentKind: 'hof',
          opponentId: snap.id,
          seeds: [sampleTrainingSeed(this.rng)],
          weight: 1.25,
          endgameCurriculum: this.rng() < this.cfg.endgameProb,
        });
      }
    }

    return { matchups, customOpponents };
  }

  private buildInnovatorCandidates(count: number, progress: number): Float64Array[] {
    const cands: Float64Array[] = [];
    // Candidate 0 is ALWAYS current innovatorBest (strict elitism on identical CRN seeds!)
    cands.push(this.innovatorBest.slice());
    // Candidate 1 is current Apex mean (cross-comparison!)
    cands.push(this.species[0].mu.slice());

    const parentPool: Float64Array[] = [
      this.innovatorBest,
      this.species[0].mu,
      this.species[1].mu,
      this.species[2].mu,
      ...this.elites.slice(0, 4).map((e) => e.params),
    ];

    const scaleDecay = 0.35 + 0.65 * (1.0 - progress);

    while (cands.length < count) {
      const parent = parentPool[Math.floor(this.rng() * parentPool.length)];
      const u = this.rng();
      if (u < 0.40) {
        // Coupled 1-3 neuron reflex mutation (adds new tactical detectors without breaking existing control!)
        const numN = 1 + Math.floor(this.rng() * 3);
        const sc = (0.35 + 0.85 * this.rng()) * scaleDecay;
        cands.push(mutateCoupledNeurons(this.actorSizes, parent, this.rng, numN, sc));
      } else if (u < 0.68) {
        // Sparse heavy-tailed Cauchy/Gaussian mutation
        const prob = 0.03 + 0.15 * this.rng();
        const sc = (0.25 + 0.75 * this.rng()) * scaleDecay;
        cands.push(mutateSparseHeavyTail(parent, this.defaultSigma, this.rng, prob, sc));
      } else if (u < 0.86) {
        // Neuron-wise crossover between two distinct parents + light polish
        const parentB = parentPool[Math.floor(this.rng() * parentPool.length)];
        const child = crossoverNeurons(this.actorSizes, parent, parentB, this.rng);
        cands.push(mutateSparseHeavyTail(child, this.defaultSigma, this.rng, 0.08, 0.15 * scaleDecay));
      } else {
        // Fine dense Gaussian polish
        cands.push(mutateSparseHeavyTail(parent, this.defaultSigma, this.rng, 1.0, 0.05 * scaleDecay));
      }
    }
    return cands;
  }

  private stepSpecies(
    sp: SnesSpeciesState,
    noises: Float64Array[],
    fitness: Float64Array,
    progress: number,
  ): void {
    const utilities = computeNesUtilities(fitness);
    const K = noises.length;
    const D = this.paramDim;

    const lrMult = Math.max(0.22, 1.0 - 0.75 * progress);
    const lrMu = this.cfg.lrMu * lrMult;
    const lrSigma = this.cfg.lrSigma * (0.4 + 0.6 * (1 - progress));

    sp.stepCount++;
    const beta1 = 0.85;
    const beta2 = 0.995;
    const bc1 = 1.0 - Math.pow(beta1, sp.stepCount);
    const bc2 = 1.0 - Math.pow(beta2, sp.stepCount);

    for (let j = 0; j < D; j++) {
      let gMu = 0;
      let gSig = 0;
      for (let k = 0; k < K; k++) {
        const uPlus = utilities[2 * k];
        const uMinus = utilities[2 * k + 1];
        const z = noises[k][j];
        gMu += (uPlus - uMinus) * z;
        gSig += 0.5 * (uPlus + uMinus) * (z * z - 1.0);
      }

      const natGrad = -sp.sigma[j] * gMu;
      sp.mMu[j] = beta1 * sp.mMu[j] + (1.0 - beta1) * natGrad;
      sp.vMu[j] = beta2 * sp.vMu[j] + (1.0 - beta2) * natGrad * natGrad;
      const adamStep = (lrMu / bc1) * (sp.mMu[j] / (Math.sqrt(sp.vMu[j] / bc2) + 1e-8));
      sp.mu[j] -= adamStep;
      sp.mu[j] *= 0.9999;

      const defSig = this.defaultSigma[j];
      const sigMin = defSig * (0.08 + 0.14 * (1 - progress));
      const sigMax = defSig * 2.5;
      const nextSig = sp.sigma[j] * Math.exp(clampVal(0.5 * lrSigma * gSig, -0.12, 0.12));
      sp.sigma[j] = clampVal(nextSig, sigMin, sigMax);
    }
  }

  private async addHofAndEvaluate(devPracSeeds: number[], devLeagueSeeds: number[]): Promise<void> {
    const fullParamsList = [
      this.species[0].mu.slice(),
      this.species[1].mu.slice(),
      this.species[2].mu.slice(),
      this.innovatorBest.slice(),
    ];
    const names = ['Apex', 'Vanguard', 'Sentinel', 'Innovator'];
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

    const hofSubset = this.selectHardHofSubset(12);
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
    const bestPolBreak: Record<string, string> = {};

    // Find which of the 4 live champions scored highest overall to show breakdown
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
      return lGms[s] > 0 ? 0.40 * ps + 0.60 * ls : ps;
    });
    let topLiveIdx = 0;
    for (let s = 1; s < 4; s++) if (combScores[s] > combScores[topLiveIdx]) topLiveIdx = s;

    for (const r of res) {
      if (r.candidateIdx === topLiveIdx && r.opponentId.startsWith('policy:')) {
        const pName = r.opponentId.slice('policy:'.length);
        bestPolBreak[pName] = `${((100 * r.points) / r.games).toFixed(1)}%`;
      }
    }

    // Cross-migration: if Innovator beats Apex by > 2.5% on held-out DEV Combined score, migrate Innovator into Apex so SNES refines the breakthrough!
    if (combScores[3] > combScores[0] + 0.025) {
      this.species[0].mu.set(this.innovatorBest);
      this.species[0].mMu.fill(0);
      this.log(
        `  [Migration] Innovator (${(100 * combScores[3]).toFixed(1)}%) -> migrated into Apex (${(100 * combScores[0]).toFixed(1)}%) for SNES natural-gradient refinement!`,
      );
    } else if (combScores[0] > combScores[3] + 0.02) {
      this.innovatorBest.set(this.species[0].mu);
    }

    for (let s = 0; s < 4; s++) {
      const pScore = pGms[s] > 0 ? pPts[s] / pGms[s] : 0.5;
      const lScore = lGms[s] > 0 ? lPts[s] / lGms[s] : pScore;
      const comb = combScores[s];

      const baseTag = `s${++this.hofCounter}_${names[s]}_g${this.gen}`;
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
    if (this.elites.length > 18) this.elites.length = 18;
    this.pruneHof();

    const summaryStr = [0, 1, 2, 3]
      .map((s) => `${names[s].slice(0, 3)}=${((100 * pPts[s]) / Math.max(1, pGms[s])).toFixed(1)}%`)
      .join(' ');
    const topLeague = lGms[topLiveIdx] > 0 ? ((100 * lPts[topLiveIdx]) / lGms[topLiveIdx]).toFixed(1) : 'n/a';
    const polStr = POLICY_NAMES.map((p) => `${p.slice(0, 3)}=${bestPolBreak[p] ?? '-'}`).join(' ');
    this.log(
      `[Eval gen=${this.gen}] Best(${names[topLiveIdx]}): Prac=[${polStr}] League=${topLeague}% | AllPrac=[${summaryStr}] | HoF=${this.hof.length}`,
    );
  }

  private selectHardHofSubset(maxCount: number): HofSnapshot[] {
    if (this.hof.length <= maxCount) return [...this.hof];
    const scored = this.hof.map((snap) => {
      const ema = this.species[0].emaScores.get(`hof:${snap.id}`) ?? 0.5;
      return { snap, val: 0.6 * (1.0 - ema) + 0.4 * snap.devPracticeScore };
    });
    scored.sort((a, b) => b.val - a.val);
    return scored.slice(0, maxCount).map((x) => x.snap);
  }

  private pruneHof(): void {
    while (this.hof.length > this.cfg.maxHofSize) {
      let easiestIdx = -1;
      let bestEma = -1;
      for (let i = 0; i < this.hof.length - 16; i++) {
        const ema = this.species[0].emaScores.get(`hof:${this.hof[i].id}`) ?? 0.5;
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
    const devPracSeeds = getDevSeeds(50, 0);
    const devLeagueSeeds = getDevSeeds(20, 500);

    // Cycle of 6: [Apex, Innovator, Vanguard, Apex, Innovator, Sentinel]
    // Combines continuous SNES natural gradients with discrete coupled-neuron genetic leaps & crossover!
    const schedule: ('snes0' | 'snes1' | 'snes2' | 'innovator')[] = [
      'snes0',
      'innovator',
      'snes1',
      'snes0',
      'innovator',
      'snes2',
    ];

    this.log(
      `[Hybrid SNES + Neuro-Genetic League] Arch=${this.actorSizes.join('-')} (params=${this.paramDim}) | Pop=${this.cfg.popPairs * 2}/gen | Workers=${this.pool.numWorkers} | Budget=${this.cfg.maxWallMinutes.toFixed(2)}m`,
    );

    while (performance.now() - startMs < budgetMs) {
      const elapsed = performance.now() - startMs;
      const progress = Math.min(1.0, elapsed / budgetMs);
      this.gen++;

      const t0 = performance.now();
      const mode = schedule[(this.gen - 1) % schedule.length];
      const popSize = this.cfg.popPairs * 2;

      if (mode === 'innovator') {
        const spRef = this.species[0];
        const cands = this.buildInnovatorCandidates(popSize, progress);
        const { matchups, customOpponents } = this.buildMatchups(spRef, progress);
        const summaries = await this.pool.evalFitnessParallel(
          this.actorSizes,
          cands,
          1, // Use aggressive knockout-seeking Vanguard fitness for Innovator breakthroughs!
          matchups,
          customOpponents,
        );

        let bestIdx = 0;
        let genGames = 0;
        let genPoints = 0;
        let genTicks = 0;
        for (let i = 0; i < summaries.length; i++) {
          genGames += summaries[i].games;
          genPoints += summaries[i].points;
          genTicks += summaries[i].totalTicks;
          if (summaries[i].fitness > summaries[bestIdx].fitness + 0.25) {
            bestIdx = i;
          }
        }
        this.totalMatches += genGames;
        this.totalPhysicsTicks += genTicks;

        if (bestIdx > 0) {
          this.innovatorBest = cands[bestIdx].slice();
        }

        const dt = (performance.now() - t0) / 1000;
        if (this.gen % 20 === 0) {
          const minNow = ((performance.now() - startMs) / 60000).toFixed(2);
          const avgSec = (genTicks / Math.max(1, genGames) / 60).toFixed(1);
          this.log(
            `[Gen ${this.gen} | ${minNow}m | Innovator] games=${genGames} (${Math.round(genGames / dt).toLocaleString()}/s, avg=${avgSec}s) | bestWin=${((100 * summaries[bestIdx].points) / Math.max(1, summaries[bestIdx].games)).toFixed(1)}% maxFit=${summaries[bestIdx].fitness.toFixed(1)}${bestIdx > 0 ? ' ★LEAP' : ''}`,
          );
        }
      } else {
        const spIdx = mode === 'snes0' ? 0 : mode === 'snes1' ? 1 : 2;
        const sp = this.species[spIdx];
        const K = this.cfg.popPairs;
        const D = this.paramDim;
        const noises: Float64Array[] = [];
        const candidatesFull: Float64Array[] = [];

        for (let k = 0; k < K; k++) {
          const z = new Float64Array(D);
          const cPlus = new Float64Array(D);
          const cMinus = new Float64Array(D);
          for (let j = 0; j < D; j++) {
            const eps = randn(this.rng);
            z[j] = eps;
            const step = sp.sigma[j] * eps;
            cPlus[j] = sp.mu[j] + step;
            cMinus[j] = sp.mu[j] - step;
          }
          noises.push(z);
          candidatesFull.push(cPlus, cMinus);
        }

        const { matchups, customOpponents } = this.buildMatchups(sp, progress);
        const summaries = await this.pool.evalFitnessParallel(
          this.actorSizes,
          candidatesFull,
          sp.id,
          matchups,
          customOpponents,
        );

        const fitness = new Float64Array(summaries.length);
        let genGames = 0;
        let genPoints = 0;
        let genTicks = 0;
        let maxFit = -1e9;
        const oppPtsAcc = new Float64Array(matchups.length);
        const oppGmsAcc = new Float64Array(matchups.length);

        for (let i = 0; i < summaries.length; i++) {
          const sum = summaries[i];
          fitness[i] = sum.fitness;
          if (sum.fitness > maxFit) maxFit = sum.fitness;
          genGames += sum.games;
          genPoints += sum.points;
          genTicks += sum.totalTicks;
          for (let m = 0; m < matchups.length; m++) {
            oppPtsAcc[m] += sum.oppPoints[m];
            oppGmsAcc[m] += sum.oppGames[m];
          }
        }

        this.totalMatches += genGames;
        this.totalPhysicsTicks += genTicks;

        for (let m = 0; m < matchups.length; m++) {
          if (oppGmsAcc[m] <= 0) continue;
          const spec = matchups[m];
          if (spec.opponentKind === 'custom') continue;
          const key = `${spec.opponentKind}:${spec.opponentId}`;
          const obsRate = oppPtsAcc[m] / oppGmsAcc[m];
          const prev = sp.emaScores.get(key) ?? 0.5;
          sp.emaScores.set(key, 0.85 * prev + 0.15 * obsRate);
        }

        this.stepSpecies(sp, noises, fitness, progress);

        const dt = (performance.now() - t0) / 1000;
        if (this.gen % 20 === 0 || this.gen === 1) {
          const minNow = ((performance.now() - startMs) / 60000).toFixed(2);
          const avgMatchSec = (genTicks / Math.max(1, genGames) / 60).toFixed(1);
          this.log(
            `[Gen ${this.gen} | ${minNow}m | ${sp.name}] games=${genGames} (${Math.round(genGames / dt).toLocaleString()}/s, avg=${avgMatchSec}s) | popWin=${((100 * genPoints) / Math.max(1, genGames)).toFixed(1)}% maxFit=${maxFit.toFixed(1)}`,
          );
        }
      }

      if (this.gen % this.cfg.evalEveryGens === 0) {
        if (performance.now() - startMs + 3000 < budgetMs) {
          await this.addHofAndEvaluate(devPracSeeds, devLeagueSeeds);
        }
      } else if (this.gen % this.cfg.hofEveryGens === 0) {
        for (let s = 0; s < 3; s++) {
          const baseTag = `s${++this.hofCounter}_${this.species[s].name}_g${this.gen}`;
          this.registerSnapshotPairInHof(baseTag, s as ArchetypeId, this.species[s].mu, 0.5);
        }
        const innoTag = `s${++this.hofCounter}_Innovator_g${this.gen}`;
        this.registerSnapshotPairInHof(innoTag, 3 as ArchetypeId, this.innovatorBest, 0.5);
        this.pruneHof();
      }
    }

    await this.addHofAndEvaluate(devPracSeeds, devLeagueSeeds);
  }

  getCurrentFullCandidates(): { tag: string; params: Float64Array }[] {
    return [
      ...this.species.map((sp) => ({
        tag: `final_${sp.name}_g${this.gen}`,
        params: sp.mu.slice(),
      })),
      {
        tag: `final_Innovator_g${this.gen}`,
        params: this.innovatorBest.slice(),
      },
    ];
  }
}

function clampVal(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}
