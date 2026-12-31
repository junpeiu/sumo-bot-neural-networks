import { POLICIES } from '../../../src/simulation.ts';
import { FastMLP, createRng, randn } from './mlp.ts';
import { sampleTrainingSeed, getDevSeeds } from './seeds.ts';
import type { WorkerPool } from './worker_pool.ts';
import type { EliteCandidate, HofSnapshot } from './ppo_league.ts';
import type { EvalTaskSpec, FitnessMatchupSpec } from './protocol.ts';
import { createMirroredNetworkParams } from './snes_league.ts';

const POLICY_NAMES = Object.keys(POLICIES);

export interface PolishConfig {
  seed: number;
  actorSizes: number[];
  maxWallMinutes: number;
  popSize: number; // e.g. 50 candidates per polish generation (5 per worker!)
  onLog?: (line: string) => void;
}

export interface ChampionSelectionResult {
  bestParams: Float64Array;
  bestTag: string;
  devPracticeScore: number;
  devGauntletScore: number;
  devCombinedScore: number;
  esGenerations: number;
  esMatches: number;
}

function scaleFinalLayerParams(sizes: number[], baseParams: Float64Array, tau: number): Float64Array {
  if (Math.abs(tau - 1.0) < 1e-9) return baseParams.slice();
  const mlp = new FastMLP(sizes, true);
  mlp.setParams(baseParams);
  const lastIdx = mlp.numLayers - 1;
  const wLast = mlp.weights[lastIdx];
  const bLast = mlp.biases[lastIdx];
  for (let i = 0; i < wLast.length; i++) wLast[i] *= tau;
  for (let i = 0; i < bLast.length; i++) bLast[i] *= tau;
  return mlp.getParams();
}

function selectGauntletHof(hof: HofSnapshot[], maxCount: number): HofSnapshot[] {
  if (hof.length <= maxCount) return [...hof];
  const byArch: HofSnapshot[][] = [[], [], [], []];
  for (const s of hof) byArch[s.archetype % 4].push(s);
  for (const list of byArch) {
    list.sort((a, b) => b.devPracticeScore + 0.00015 * b.iter - (a.devPracticeScore + 0.00015 * a.iter));
  }
  const picked: HofSnapshot[] = [];
  const used = new Set<string>();
  let round = 0;
  while (picked.length < maxCount) {
    let added = false;
    for (let a = 0; a < 4 && picked.length < maxCount; a++) {
      if (round < byArch[a].length) {
        const snap = byArch[a][round];
        if (!used.has(snap.id)) {
          used.add(snap.id);
          picked.push(snap);
          added = true;
        }
      }
    }
    if (!added) break;
    round++;
  }
  return picked;
}

async function evaluateCandidatesOnGauntlet(
  pool: WorkerPool,
  actorSizes: number[],
  candidates: Float64Array[],
  gauntletHof: HofSnapshot[],
  practiceSeeds: number[],
  leagueSeeds: number[],
): Promise<{
  practiceScores: Float64Array;
  leagueScores: Float64Array;
  worstScores: Float64Array;
  combinedScores: Float64Array;
}> {
  const tasks: EvalTaskSpec[] = [];
  for (let c = 0; c < candidates.length; c++) {
    for (const pol of POLICY_NAMES) {
      tasks.push({
        candidateIdx: c,
        opponentKind: 'policy',
        opponentId: pol,
        seeds: practiceSeeds,
      });
    }
    for (const snap of gauntletHof) {
      tasks.push({
        candidateIdx: c,
        opponentKind: 'hof',
        opponentId: snap.id,
        seeds: leagueSeeds,
      });
    }
  }

  const results = await pool.evalMatchesParallel(actorSizes, candidates, tasks);
  const pPts = new Float64Array(candidates.length);
  const pGms = new Float64Array(candidates.length);
  const lPts = new Float64Array(candidates.length);
  const lGms = new Float64Array(candidates.length);
  const perCandOppRates: number[][] = Array.from({ length: candidates.length }, () => []);

  for (const r of results) {
    if (r.games > 0) {
      perCandOppRates[r.candidateIdx].push(r.points / r.games);
    }
    if (r.opponentId.startsWith('policy:')) {
      pPts[r.candidateIdx] += r.points;
      pGms[r.candidateIdx] += r.games;
    } else {
      lPts[r.candidateIdx] += r.points;
      lGms[r.candidateIdx] += r.games;
    }
  }

  const practiceScores = new Float64Array(candidates.length);
  const leagueScores = new Float64Array(candidates.length);
  const worstScores = new Float64Array(candidates.length);
  const combinedScores = new Float64Array(candidates.length);

  for (let c = 0; c < candidates.length; c++) {
    const ps = pGms[c] > 0 ? pPts[c] / pGms[c] : 0.5;
    const ls = lGms[c] > 0 ? lPts[c] / lGms[c] : ps;
    const rates = perCandOppRates[c];
    rates.sort((a, b) => a - b);
    const kWorst = Math.max(1, Math.ceil(rates.length * 0.25));
    let wSum = 0;
    for (let i = 0; i < kWorst; i++) wSum += rates[i];
    const wAvg = rates.length > 0 ? wSum / kWorst : ps;

    practiceScores[c] = ps;
    leagueScores[c] = ls;
    worstScores[c] = wAvg;
    // Selection balances neural head-to-head (50%), practice bots (30%), and minimax worst-quartile floor (20%)!
    combinedScores[c] = lGms[c] > 0 ? 0.30 * ps + 0.50 * ls + 0.20 * wAvg : 0.75 * ps + 0.25 * wAvg;
  }

  return { practiceScores, leagueScores, worstScores, combinedScores };
}

function buildSurgicalMutant(
  sizes: number[],
  base: Float64Array,
  rng: () => number,
  scale: number,
): Float64Array {
  const out = base.slice();
  const u = rng();
  if (u < 0.45) {
    // Mutate 1 or 2 hidden neurons delicately
    const mlp = new FastMLP(sizes, true);
    mlp.setParams(out);
    const numH = mlp.numLayers - 1;
    const l = Math.floor(rng() * numH);
    const inDim = sizes[l];
    const hidDim = sizes[l + 1];
    const nextDim = sizes[l + 2];
    const nIdx = Math.floor(rng() * hidDim);
    const ro = nIdx * inDim;
    for (let j = 0; j < inDim; j++) {
      mlp.weights[l][ro + j] += randn(rng) * scale * (0.6 / Math.sqrt(inDim));
    }
    mlp.biases[l][nIdx] += randn(rng) * scale * 0.35;
    for (let k = 0; k < nextDim; k++) {
      mlp.weights[l + 1][k * hidDim + nIdx] += randn(rng) * scale * 0.25;
    }
    return mlp.getParams();
  } else if (u < 0.78) {
    // Sparse fine perturbation (5..15% of weights)
    const prob = 0.04 + 0.12 * rng();
    for (let j = 0; j < out.length; j++) {
      if (rng() < prob) out[j] += randn(rng) * scale * 0.18;
    }
    return out;
  } else {
    // Micro-Gaussian全-weight polish
    const s = scale * 0.035;
    for (let j = 0; j < out.length; j++) out[j] += randn(rng) * s;
    return out;
  }
}

export async function selectAndPolishChampion(
  cfg: PolishConfig,
  pool: WorkerPool,
  elites: EliteCandidate[],
  hof: HofSnapshot[],
  currentAgentParams: { tag: string; params: Float64Array }[],
): Promise<ChampionSelectionResult> {
  const startMs = performance.now();
  const budgetMs = cfg.maxWallMinutes * 60 * 1000;
  const log = (msg: string) => (cfg.onLog ? cfg.onLog(msg) : console.log(msg));
  const rng = createRng(cfg.seed);

  const isLongRun = cfg.maxWallMinutes >= 4.0;
  const gauntletHof = selectGauntletHof(hof, isLongRun ? 16 : 10);
  const devPracSeeds = getDevSeeds(isLongRun ? 80 : 40, 2000);
  const devLeagueSeeds = getDevSeeds(isLongRun ? 35 : 16, 3000);

  const rawPool: { tag: string; params: Float64Array }[] = [];
  const seenTags = new Set<string>();
  for (const cur of currentAgentParams) {
    seenTags.add(cur.tag);
    rawPool.push({ tag: cur.tag, params: cur.params.slice() });
  }
  for (const el of elites.slice(0, isLongRun ? 8 : 4)) {
    if (!seenTags.has(el.tag)) {
      seenTags.add(el.tag);
      rawPool.push({ tag: el.tag, params: el.params.slice() });
    }
  }

  log(
    `[Phase 2 Selection] Evaluating ${rawPool.length} elite checkpoints vs 4 POLICIES + ${gauntletHof.length} HoF neural bots on held-out DEV seeds...`,
  );

  const initEval = await evaluateCandidatesOnGauntlet(
    pool,
    cfg.actorSizes,
    rawPool.map((x) => x.params),
    gauntletHof,
    devPracSeeds,
    devLeagueSeeds,
  );

  const rankedIndices = rawPool.map((_, idx) => idx);
  rankedIndices.sort((a, b) => initEval.combinedScores[b] - initEval.combinedScores[a]);

  for (let r = 0; r < Math.min(5, rankedIndices.length); r++) {
    const idx = rankedIndices[r];
    log(
      `  #${r + 1} ${rawPool[idx].tag}: Comb=${(100 * initEval.combinedScores[idx]).toFixed(2)}% (Prac=${(100 * initEval.practiceScores[idx]).toFixed(2)}%, League=${(100 * initEval.leagueScores[idx]).toFixed(2)}%, WorstQ=${(100 * initEval.worstScores[idx]).toFixed(2)}%)`,
    );
  }

  let bestIdx = rankedIndices[0];
  let bestParams = rawPool[bestIdx].params.slice();
  let bestTag = rawPool[bestIdx].tag;
  let bestPrac = initEval.practiceScores[bestIdx];
  let bestLeague = initEval.leagueScores[bestIdx];
  let bestCombined = initEval.combinedScores[bestIdx];

  // Check output-layer motor temperature tau + bilateral mirror of top 2 elites
  const variants: { tag: string; params: Float64Array }[] = [];
  for (let r = 0; r < Math.min(2, rankedIndices.length); r++) {
    const base = rawPool[rankedIndices[r]];
    variants.push({
      tag: `${base.tag}_mir`,
      params: createMirroredNetworkParams(cfg.actorSizes, base.params),
    });
    for (const tau of [1.15, 1.35]) {
      variants.push({
        tag: `${base.tag}_tau${tau.toFixed(2)}`,
        params: scaleFinalLayerParams(cfg.actorSizes, base.params, tau),
      });
    }
  }

  if (variants.length > 0 && performance.now() - startMs + 4000 < budgetMs) {
    const varEval = await evaluateCandidatesOnGauntlet(
      pool,
      cfg.actorSizes,
      variants.map((x) => x.params),
      gauntletHof,
      devPracSeeds,
      devLeagueSeeds,
    );
    for (let i = 0; i < variants.length; i++) {
      if (varEval.combinedScores[i] > bestCombined + 1e-4) {
        bestCombined = varEval.combinedScores[i];
        bestPrac = varEval.practiceScores[i];
        bestLeague = varEval.leagueScores[i];
        bestParams = variants[i].params.slice();
        bestTag = variants[i].tag;
        log(
          `[Variant Upgrade] ${bestTag} -> Comb=${(100 * bestCombined).toFixed(2)}% (Prac=${(100 * bestPrac).toFixed(2)}%, League=${(100 * bestLeague).toFixed(2)}%)`,
        );
      }
    }
  }

  // Surgical Elitist Tournament Polish on pure match points + minimax floor
  let esGen = 0;
  let esMatches = 0;
  const polishHof = gauntletHof.slice(0, 10);

  while (performance.now() - startMs + 4000 < budgetMs) {
    const elapsed = performance.now() - startMs;
    const prog = Math.min(1.0, elapsed / budgetMs);
    const scale = 0.55 * (1.0 - 0.65 * prog);
    esGen++;

    const cands: Float64Array[] = [bestParams.slice()];
    while (cands.length < cfg.popSize) {
      cands.push(buildSurgicalMutant(cfg.actorSizes, bestParams, rng, scale));
    }

    const matchups: FitnessMatchupSpec[] = [];
    for (const pol of POLICY_NAMES) {
      matchups.push({
        opponentKind: 'policy',
        opponentId: pol,
        seeds: [sampleTrainingSeed(rng), sampleTrainingSeed(rng), sampleTrainingSeed(rng)],
        weight: 1.4,
        endgameCurriculum: false,
      });
    }
    for (const snap of polishHof) {
      matchups.push({
        opponentKind: 'hof',
        opponentId: snap.id,
        seeds: [sampleTrainingSeed(rng), sampleTrainingSeed(rng)],
        weight: 1.0,
        endgameCurriculum: false,
      });
    }

    const summaries = await pool.evalFitnessParallel(cfg.actorSizes, cands, 0, matchups);
    let bestChallenger = 0;
    let bestChallengerScore = -1e9;

    for (let i = 0; i < summaries.length; i++) {
      esMatches += summaries[i].games;
      // Score purely by tournament point rate (70%) + worst-quartile opponent point rate (30%)!
      const rates = summaries[i].oppPoints.map((pts, m) => pts / Math.max(1, summaries[i].oppGames[m]));
      rates.sort((a, b) => a - b);
      const kW = Math.max(1, Math.ceil(rates.length * 0.25));
      let wSum = 0;
      for (let j = 0; j < kW; j++) wSum += rates[j];
      const meanRate = summaries[i].points / Math.max(1, summaries[i].games);
      const robScore = 0.70 * meanRate + 0.30 * (wSum / kW);
      if (i === 0) {
        bestChallengerScore = robScore;
      } else if (robScore > bestChallengerScore + 0.008) {
        bestChallengerScore = robScore;
        bestChallenger = i;
      }
    }

    // Strictly verify promising challenger on the full held-out DEV Gauntlet before accepting!
    if (bestChallenger > 0 && performance.now() - startMs + 3000 < budgetMs) {
      const checkEval = await evaluateCandidatesOnGauntlet(
        pool,
        cfg.actorSizes,
        [cands[bestChallenger]],
        gauntletHof,
        devPracSeeds,
        devLeagueSeeds,
      );
      const cComb = checkEval.combinedScores[0];
      if (cComb > bestCombined + 1e-4) {
        bestCombined = cComb;
        bestPrac = checkEval.practiceScores[0];
        bestLeague = checkEval.leagueScores[0];
        bestParams = cands[bestChallenger].slice();
        bestTag = `Polish_g${esGen}`;
        log(
          `[Polish gen=${esGen}] ★ UPGRADED CHAMPION -> Comb=${(100 * bestCombined).toFixed(2)}% (Prac=${(100 * bestPrac).toFixed(2)}%, League=${(100 * bestLeague).toFixed(2)}%, WorstQ=${(100 * checkEval.worstScores[0]).toFixed(2)}%)`,
        );
      }
    }
  }

  return {
    bestParams,
    bestTag,
    devPracticeScore: bestPrac,
    devGauntletScore: bestLeague,
    devCombinedScore: bestCombined,
    esGenerations: esGen,
    esMatches,
  };
}
