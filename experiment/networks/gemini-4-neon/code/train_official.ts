// Official single-run trainer for gemini-4-neon:
// 4-phase PSRO / League + Exploiter OpenAI-ES with Z2-equivariant dense tanh MLP,
// antithetic paired sampling, Common Random Numbers, centered rank fitness, and
// Nash-equilibrium champion selection on held-out development seeds.
//
// Rules enforced:
// - Starts strictly from fresh random weights.
// - Hard-capped at <= 10 worker threads.
// - Strictly self-terminates within --minutes (default 88.5 min, well under 90:00).
// - Uses ONLY reservation.json training seeds for optimization and disjoint
//   development seeds for monitoring/selection. Never touches final or doNotUse.
// - Exports plain dense {"layers":[{"weights":...,"biases":...}]} (15-...-2).
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import {
  BUILTIN_NAMES,
  DenseNet,
  FastRng,
  initXavierFlat,
} from './sim.ts';
import { Adam, ESWorkerPool, type MatchSpec } from './es_pool.ts';
import type { ShapingConfig } from './es_worker.ts';
import { centeredRanks, computeElo, solveNash } from './game_theory.ts';

interface Config {
  workers: number;
  sizes: number[];
  symmetric: boolean;
  minutes: number;
  seed: number;
  outDir: string;
  writeBot: boolean;
}

function parseArgs(): Config {
  const args = process.argv.slice(2);
  const get = (k: string, def?: string) => {
    const i = args.indexOf(`--${k}`);
    return i >= 0 && i + 1 < args.length ? args[i + 1] : def;
  };
  const workers = Math.min(10, Math.max(1, Number(get('workers', '10'))));
  const sizes = get('arch', '15-48-48-2')!.split('-').map(Number);
  return {
    workers,
    sizes,
    symmetric: get('sym', 'true') !== 'false',
    minutes: Number(get('minutes', '88.5')),
    seed: Number(get('seed', '20261217')),
    outDir: get('outDir', 'competitors/gemini-4-neon')!,
    writeBot: get('writeBot', 'true') !== 'false',
  };
}

const SHAPING_PROFILES: Record<string, ShapingConfig> = {
  aggro: {
    winSpeed: 0.16, lossSpeed: 0.06, lossOppOut: 0.08, lossMargin: 0.04,
    drawBase: 0.28, drawOppOut: 0.30, drawMaxOppOut: 0.18, drawMargin: 0.06,
  },
  balanced: {
    winSpeed: 0.12, lossSpeed: 0.05, lossOppOut: 0.06, lossMargin: 0.05,
    drawBase: 0.32, drawOppOut: 0.24, drawMaxOppOut: 0.14, drawMargin: 0.12,
  },
  edgeSpiral: {
    winSpeed: 0.10, lossSpeed: 0.04, lossOppOut: 0.10, lossMargin: 0.02,
    drawBase: 0.25, drawOppOut: 0.36, drawMaxOppOut: 0.18, drawMargin: 0.03,
  },
  exploiter: {
    winSpeed: 0.14, lossSpeed: 0.04, lossOppOut: 0.08, lossMargin: 0.04,
    drawBase: 0.30, drawOppOut: 0.28, drawMaxOppOut: 0.16, drawMargin: 0.08,
  },
  mild: {
    winSpeed: 0.06, lossSpeed: 0.03, lossOppOut: 0.03, lossMargin: 0.02,
    drawBase: 0.42, drawOppOut: 0.12, drawMaxOppOut: 0.06, drawMargin: 0.04,
  },
  sparse: {
    winSpeed: 0.008, lossSpeed: 0.008, lossOppOut: 0.0, lossMargin: 0.0,
    drawBase: 0.50, drawOppOut: 0.01, drawMaxOppOut: 0.0, drawMargin: 0.01,
  },
};

function lerpShaping(a: ShapingConfig, b: ShapingConfig, t: number): ShapingConfig {
  const k = Math.max(0, Math.min(1, t));
  const lerp = (x: number, y: number) => x + (y - x) * k;
  return {
    winSpeed: lerp(a.winSpeed, b.winSpeed),
    lossSpeed: lerp(a.lossSpeed, b.lossSpeed),
    lossOppOut: lerp(a.lossOppOut, b.lossOppOut),
    lossMargin: lerp(a.lossMargin, b.lossMargin),
    drawBase: lerp(a.drawBase, b.drawBase),
    drawOppOut: lerp(a.drawOppOut, b.drawOppOut),
    drawMaxOppOut: lerp(a.drawMaxOppOut, b.drawMaxOppOut),
    drawMargin: lerp(a.drawMargin, b.drawMargin),
  };
}

interface LeagueEntry {
  id: string;
  tag: string;
  sizes: number[];
  flat: Float64Array; // full DenseNet flat weights
  theta?: Float64Array; // parameter vector if same arch/sym
  winRateVsMain: number; // Main's estimated score against this entry (0..1)
  isExploiter: boolean;
  isCandidate: boolean;
  createdAtSec: number;
}

function fmtSec(s: number): string {
  const m = Math.floor(s / 60);
  const r = Math.floor(s % 60);
  return `${String(m).padStart(2, '0')}:${String(r).padStart(2, '0')}`;
}

async function main(): Promise<void> {
  const cfg = parseArgs();
  const startWall = Date.now();
  const totalBudgetMs = cfg.minutes * 60_000;
  const hardDeadline = startWall + totalBudgetMs;
  const elapsedSec = () => (Date.now() - startWall) / 1000;
  const remMs = () => hardDeadline - Date.now();

  const ckptDir = path.join(cfg.outDir, 'checkpoints');
  fs.mkdirSync(ckptDir, { recursive: true });
  const logPath = path.join(cfg.outDir, 'official_run.log');
  const logStream = fs.createWriteStream(logPath, { flags: 'w' });
  const log = (line: string) => {
    const out = `[${fmtSec(elapsedSec())}] ${line}`;
    console.log(out);
    logStream.write(out + '\n');
  };

  const resv = JSON.parse(fs.readFileSync('reservation.json', 'utf8')) as {
    training: [number, number];
    development: [number, number];
  };
  const trainStart = resv.training[0];
  const trainSpan = resv.training[1] - resv.training[0] + 1;
  const devBase = resv.development[0];
  // Three disjoint development seed slices:
  const devLogSeeds = Array.from({ length: 40 }, (_, i) => devBase + i);
  const devFastSeeds = Array.from({ length: 20 }, (_, i) => devBase + 1000 + i);
  const devRRSeeds = Array.from({ length: 100 }, (_, i) => devBase + 100_000 + i);
  const devTopSeeds = Array.from({ length: 200 }, (_, i) => devBase + 200_000 + i);

  const rng = new FastRng(cfg.seed);
  const noiseSize = cfg.minutes < 2 ? 1_000_000 : 12_000_000;
  const pool = new ESWorkerPool(cfg.workers, cfg.sizes, cfg.symmetric, cfg.seed + 104729, noiseSize);
  const dim = pool.paramDim;
  const noise = pool.noise;
  const noiseLen = noise.length;
  const grad = new Float64Array(dim);

  const sampleNet = pool.toDenseNet(new Float64Array(dim));
  log(`================================================================`);
  log(`OFFICIAL TRAINING RUN START: ${new Date(startWall).toISOString()}`);
  log(`arch=${cfg.sizes.join('-')} sym=${cfg.symmetric} freeDim=${dim} fullWeights=${sampleNet.totalWeights} biases=${sampleNet.totalParams - sampleNet.totalWeights}`);
  log(`workers=${cfg.workers} budget=${cfg.minutes.toFixed(2)}m seed=${cfg.seed} outDir=${cfg.outDir}`);
  log(`================================================================`);

  let totalGens = 0;
  let totalGames = 0;
  let totalTicks = 0;

  const hof: LeagueEntry[] = [];
  const allCandidates: LeagueEntry[] = [];
  const builtinWR: Record<string, number> = { Dummy: 0.5, Charger: 0.05, Circler: 0.1, Guardian: 0.05 };
  const labels = ['Du', 'Ch', 'Ci', 'Gu'];

  const saveCheckpoint = (entry: LeagueEntry, writeDisk = true) => {
    if (entry.isCandidate) allCandidates.push(entry);
    if (writeDisk) {
      const net = DenseNet.fromFlat(entry.sizes, entry.flat);
      fs.writeFileSync(path.join(ckptDir, `${entry.id}.json`), JSON.stringify(net.toJSON()));
    }
  };

  const addToHof = async (entry: LeagueEntry, maxHof = 44) => {
    hof.push(entry);
    await pool.syncOpponents([{ id: entry.id, sizes: entry.sizes, flat: entry.flat }]);
    if (hof.length > maxHof) {
      // Keep the 12 hardest (lowest winRateVsMain), 3 oldest, and 10 newest; drop easiest among the rest
      const protectedIdx = new Set<number>([0, 1, 2]);
      for (let i = Math.max(0, hof.length - 10); i < hof.length; i++) protectedIdx.add(i);
      const byHard = hof.map((e, i) => ({ i, wr: e.winRateVsMain })).sort((a, b) => a.wr - b.wr);
      for (let k = 0; k < Math.min(12, byHard.length); k++) protectedIdx.add(byHard[k].i);
      let dropIdx = -1;
      let maxWR = -1;
      for (let i = 0; i < hof.length; i++) {
        if (protectedIdx.has(i)) continue;
        if (hof[i].winRateVsMain > maxWR) { maxWR = hof[i].winRateVsMain; dropIdx = i; }
      }
      if (dropIdx >= 0) hof.splice(dropIdx, 1);
    }
  };

  const evalVsList = async (
    thetaOrFlat: Float64Array,
    isTheta: boolean,
    oppIds: string[],
    seeds: number[],
  ): Promise<{ scores: number[]; avgTicks: number }> => {
    const flat = isTheta ? pool.toDenseNet(thetaOrFlat).toFlat() : thetaOrFlat;
    const jobs = oppIds.map((oppId, jobId) => ({
      jobId,
      netA: { sizes: cfg.sizes, flat },
      netB: { id: oppId },
      seeds,
    }));
    const res = await pool.evalNetJobs(jobs, 1);
    let ticks = 0;
    let games = 0;
    const scores = res.map((r) => {
      const g = r.wins + r.draws + r.losses;
      ticks += r.ticks;
      games += g;
      return g > 0 ? (r.wins + 0.5 * r.draws) / g : 0.5;
    });
    return { scores, avgTicks: games > 0 ? ticks / games : 0 };
  };

  const runRoundRobin = async (
    entrants: { id: string; isBuiltin: boolean; flat?: Float64Array }[],
    seeds: number[],
  ): Promise<{ M: number[][]; nash: number[]; elo: number[] }> => {
    const n = entrants.length;
    const M: number[][] = Array.from({ length: n }, () => new Array(n).fill(0.5));
    const jobs: {
      jobId: number;
      i: number;
      j: number;
      netA: { id?: string; sizes?: number[]; flat?: Float64Array };
      netB: { id?: string; sizes?: number[]; flat?: Float64Array };
      seeds: number[];
    }[] = [];
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        jobs.push({
          jobId: jobs.length, i, j,
          netA: entrants[i].isBuiltin
            ? { id: entrants[i].id }
            : { sizes: cfg.sizes, flat: entrants[i].flat! },
          netB: entrants[j].isBuiltin
            ? { id: entrants[j].id }
            : { sizes: cfg.sizes, flat: entrants[j].flat! },
          seeds,
        });
      }
    }
    const results = await pool.evalNetJobs(jobs, 1);
    for (let k = 0; k < jobs.length; k++) {
      const { i, j } = jobs[k];
      const r = results[k];
      const g = r.wins + r.draws + r.losses;
      totalGames += g;
      totalTicks += r.ticks;
      const sc = g > 0 ? (r.wins + 0.5 * r.draws) / g : 0.5;
      M[i][j] = sc;
      M[j][i] = 1 - sc;
    }
    const nash = solveNash(M, 30000);
    const elo = computeElo(M, 300, 0, 1000);
    return { M, nash, elo };
  };

  interface ESSegmentOpts {
    name: string;
    theta: Float64Array;
    adam: Adam;
    durationMs: number;
    pairs: number;
    matchesPerCand: number;
    sigmaStart: number;
    sigmaEnd: number;
    lrStart: number;
    lrEnd: number;
    weightDecay: number;
    shapingStart: ShapingConfig;
    shapingEnd: ShapingConfig;
    pickMatches: (frac: number) => MatchSpec[];
    logEvery: number;
    evalOpps?: () => string[];
    onEval?: (scores: number[], gen: number) => void;
    onSnapshot?: (gen: number) => Promise<void>;
    snapshotEvery?: number;
  }

  const runESSegment = async (opts: ESSegmentOpts): Promise<{ gens: number }> => {
    const segStart = Date.now();
    const segEnd = Math.min(hardDeadline - 10_000, segStart + opts.durationMs);
    const dur = Math.max(1, segEnd - segStart);
    let segGen = 0;

    await pool.syncOpponents([{ id: 'self_latest', sizes: cfg.sizes, flat: pool.toDenseNet(opts.theta).toFlat() }]);

    while (Date.now() < segEnd) {
      const gT0 = performance.now();
      const frac = Math.min(1, (Date.now() - segStart) / dur);
      const sigma = opts.sigmaStart * (opts.sigmaEnd / opts.sigmaStart) ** frac;
      const lr = opts.lrStart * (opts.lrEnd / opts.lrStart) ** frac;
      const shaping = lerpShaping(opts.shapingStart, opts.shapingEnd, frac);
      const matches = opts.pickMatches(frac);

      const noiseIndices = new Array<number>(opts.pairs);
      for (let k = 0; k < opts.pairs; k++) noiseIndices[k] = rng.int(noiseLen);

      const chunk = Math.max(1, Math.min(3, Math.ceil(opts.pairs / (cfg.workers * 3))));
      const res = await pool.evalPairs(opts.theta, sigma, noiseIndices, matches, shaping, chunk);
      totalGames += res.totalGames;
      totalTicks += res.totalTicks;

      const allFit = new Float64Array(opts.pairs * 2);
      for (let k = 0; k < opts.pairs; k++) {
        allFit[k] = res.fitPos[k];
        allFit[k + opts.pairs] = res.fitNeg[k];
      }
      const ranks = centeredRanks(allFit);

      grad.fill(0);
      const scale = 1 / (opts.pairs * 2 * sigma);
      for (let k = 0; k < opts.pairs; k++) {
        const diff = (ranks[k] - ranks[k + opts.pairs]) * scale;
        if (diff === 0) continue;
        const idx = noiseIndices[k];
        if (idx + dim <= noiseLen) {
          for (let i = 0; i < dim; i++) grad[i] += diff * noise[idx + i];
        } else {
          for (let i = 0; i < dim; i++) grad[i] += diff * noise[(idx + i) % noiseLen];
        }
      }

      opts.adam.stepAscent(opts.theta, grad, lr, opts.weightDecay);
      segGen++;
      totalGens++;

      if (segGen % 4 === 0) {
        await pool.syncOpponents([{ id: 'self_latest', sizes: cfg.sizes, flat: pool.toDenseNet(opts.theta).toFlat() }]);
      }

      if (opts.onSnapshot && opts.snapshotEvery && segGen % opts.snapshotEvery === 0) {
        await opts.onSnapshot(segGen);
      }

      if (segGen === 1 || segGen % opts.logEvery === 0) {
        const gps = res.totalGames / Math.max(0.001, (performance.now() - gT0) / 1000);
        const tpg = Math.round(res.totalTicks / Math.max(1, res.totalGames));
        let evalStr = '';
        if (opts.evalOpps && Date.now() < segEnd - 2000) {
          const opps = opts.evalOpps();
          const ev = await evalVsList(opts.theta, true, opps, devLogSeeds.slice(0, cfg.minutes < 2 ? 10 : 40));
          if (opts.onEval) opts.onEval(ev.scores, segGen);
          const parts: string[] = [];
          for (let i = 0; i < Math.min(4, opps.length); i++) {
            const lbl = i < labels.length && opps[i] === BUILTIN_NAMES[i] ? labels[i] : opps[i].slice(0, 6);
            parts.push(`${lbl}:${(ev.scores[i] * 100).toFixed(0)}%`);
          }
          if (opps.length > 4) {
            const rest = ev.scores.slice(4);
            const rMean = rest.reduce((a, b) => a + b, 0) / rest.length;
            const rMin = Math.min(...rest);
            parts.push(`opp(${rest.length})=${(rMean * 100).toFixed(0)}%/min${(rMin * 100).toFixed(0)}%`);
          }
          evalStr = ` | ${parts.join(' ')}`;
        }
        log(
          `${opts.name.padEnd(10)} g=${String(segGen).padStart(4)} (tot ${String(totalGens).padStart(5)}) sig=${sigma.toFixed(3)} lr=${lr.toFixed(3)} pts=${(res.meanPts * 100).toFixed(0)}% ${gps.toFixed(0)}g/s ${tpg}t/g${evalStr}`,
        );
      }
    }
    return { gens: segGen };
  };

  const sampleWeighted = (ids: string[], weights: number[]): string => {
    let sum = 0;
    for (const w of weights) sum += w;
    let r = rng.next() * sum;
    for (let i = 0; i < ids.length; i++) {
      r -= weights[i];
      if (r <= 0) return ids[i];
    }
    return ids[ids.length - 1];
  };

  const buildMainMatches = (
    nPairs: number,
    bFrac: number,
    selfFrac: number,
    localBuiltinWR: Record<string, number>,
    extraCdf?: { ids: string[]; weights: number[] },
  ): MatchSpec[] => {
    const matches: MatchSpec[] = [];
    const bIds = [...BUILTIN_NAMES];
    const bWeights = bIds.map((n) => (1.03 - localBuiltinWR[n]) ** 1.8 + 0.03);
    const hIds = hof.map((e) => e.id);
    const hWeights = hof.map((e) => (1.04 - e.winRateVsMain) ** 2.4 + 0.04);

    for (let s = 0; s < nPairs; s++) {
      const seed = trainStart + Math.floor(rng.next() * trainSpan);
      let oppId: string;
      if (s === 0 && localBuiltinWR.Dummy < 0.98) {
        oppId = 'Dummy';
      } else if (extraCdf && extraCdf.ids.length > 0 && rng.next() < 0.5) {
        oppId = sampleWeighted(extraCdf.ids, extraCdf.weights);
      } else {
        const u = rng.next();
        if (hof.length === 0 || u < bFrac) {
          oppId = sampleWeighted(bIds, bWeights);
        } else if (u < bFrac + selfFrac) {
          oppId = 'self_latest';
        } else {
          oppId = sampleWeighted(hIds, hWeights);
        }
      }
      matches.push({ seed, side: 0, oppId, weight: 1 });
      matches.push({ seed, side: 1, oppId, weight: 1 });
    }
    return matches;
  };

  // Phase budget scaling (fractions of totalBudgetMs):
  // Phase 1 (3 lineages): 20% (~17.7m)
  // Phase 2 (6 PSRO exploiter+main cycles): 54% (~47.8m)
  // Phase 3 (2 pure-sparse polish tracks): 18% (~15.9m)
  // Phase 4 (Full dev round-robin & selection): remaining ~8% (~7.1m)
  const isSmoke = cfg.minutes < 2;
  const p1Ms = totalBudgetMs * 0.20;
  const p2Ms = totalBudgetMs * 0.54;
  const p3Ms = totalBudgetMs * 0.18;

  // =========================================================================
  // PHASE 1: Multi-Seed Diverse Lineage Discovery
  // =========================================================================
  const nLineages = isSmoke ? 2 : 3;
  const lineageConfigs = [
    { name: 'LinA_Aggro', shaping: SHAPING_PROFILES.aggro, sig0: 0.14, sig1: 0.045, lr0: 0.042, lr1: 0.012 },
    { name: 'LinB_Bal', shaping: SHAPING_PROFILES.balanced, sig0: 0.12, sig1: 0.040, lr0: 0.038, lr1: 0.010 },
    { name: 'LinC_Edge', shaping: SHAPING_PROFILES.edgeSpiral, sig0: 0.16, sig1: 0.050, lr0: 0.045, lr1: 0.012 },
  ].slice(0, nLineages);

  log(`--- PHASE 1: ${nLineages} diverse lineages (${(p1Ms / 60_000).toFixed(1)}m total) ---`);
  const lineageFinals: { name: string; theta: Float64Array; flat: Float64Array; bWR: Record<string, number> }[] = [];

  for (let li = 0; li < lineageConfigs.length; li++) {
    const lc = lineageConfigs[li];
    const theta = initXavierFlat(cfg.sizes, cfg.symmetric, rng, 0.25);
    const adam = new Adam(dim);
    const lWR: Record<string, number> = { Dummy: 0.5, Charger: 0.05, Circler: 0.1, Guardian: 0.05 };
    const perLinMs = p1Ms / lineageConfigs.length;
    const pairs = isSmoke ? 8 : 64;
    const nMatchPairs = isSmoke ? 2 : 5; // 10 matches/cand

    await runESSegment({
      name: lc.name,
      theta,
      adam,
      durationMs: perLinMs,
      pairs,
      matchesPerCand: nMatchPairs * 2,
      sigmaStart: lc.sig0,
      sigmaEnd: lc.sig1,
      lrStart: lc.lr0,
      lrEnd: lc.lr1,
      weightDecay: 0.0004,
      shapingStart: lc.shaping,
      shapingEnd: lerpShaping(lc.shaping, SHAPING_PROFILES.mild, 0.6),
      pickMatches: (frac) => buildMainMatches(nMatchPairs, frac < 0.2 ? 0.85 : hof.length > 0 ? 0.45 : 0.65, 0.20, lWR),
      logEvery: isSmoke ? 2 : 20,
      evalOpps: () => [...BUILTIN_NAMES],
      onEval: (sc) => {
        for (let i = 0; i < 4; i++) lWR[BUILTIN_NAMES[i]] = sc[i];
      },
      snapshotEvery: isSmoke ? 999 : 120,
      onSnapshot: async (g) => {
        const entry: LeagueEntry = {
          id: `${lc.name}_g${g}`,
          tag: 'phase1',
          sizes: cfg.sizes,
          flat: pool.toDenseNet(theta).toFlat(),
          winRateVsMain: 0.5,
          isExploiter: false,
          isCandidate: true,
          createdAtSec: elapsedSec(),
        };
        saveCheckpoint(entry);
        await addToHof(entry);
      },
    });

    const flat = pool.toDenseNet(theta).toFlat();
    const entry: LeagueEntry = {
      id: `${lc.name}_final`,
      tag: 'phase1',
      sizes: cfg.sizes,
      flat,
      theta: new Float64Array(theta),
      winRateVsMain: 0.5,
      isExploiter: false,
      isCandidate: true,
      createdAtSec: elapsedSec(),
    };
    saveCheckpoint(entry);
    await addToHof(entry);
    lineageFinals.push({ name: lc.name, theta, flat, bWR: lWR });
  }

  // Pick strongest lineage to start Phase 2 Main via quick dev round-robin
  const p1Entrants = [
    ...BUILTIN_NAMES.map((id) => ({ id, isBuiltin: true })),
    ...lineageFinals.map((lf) => ({ id: lf.name, isBuiltin: false, flat: lf.flat })),
  ];
  const p1RR = await runRoundRobin(p1Entrants, isSmoke ? devFastSeeds.slice(0, 8) : devFastSeeds);
  let bestLinIdx = 0;
  let bestLinScore = -1;
  for (let li = 0; li < lineageFinals.length; li++) {
    const idx = 4 + li;
    let vsBuilt = 0;
    for (let j = 0; j < 4; j++) vsBuilt += p1RR.M[idx][j];
    vsBuilt /= 4;
    let vsNash = 0;
    for (let j = 0; j < p1Entrants.length; j++) vsNash += p1RR.M[idx][j] * p1RR.nash[j];
    const sc = 0.6 * vsNash + 0.4 * vsBuilt;
    log(`  Phase1 ${lineageFinals[li].name}: vsBuilt=${(vsBuilt * 100).toFixed(1)}% vsNash=${(vsNash * 100).toFixed(1)}% nash=${(p1RR.nash[idx] * 100).toFixed(0)}%`);
    if (sc > bestLinScore) { bestLinScore = sc; bestLinIdx = li; }
  }

  let mainTheta = new Float64Array(lineageFinals[bestLinIdx].theta);
  const mainAdam = new Adam(dim);
  Object.assign(builtinWR, lineageFinals[bestLinIdx].bWR);
  log(`  -> Selected ${lineageFinals[bestLinIdx].name} as Phase 2 Main (HoF size=${hof.length})`);

  // Helper to refresh Main's win rates against all HoF + builtins
  const refreshMainWinRates = async (seeds: number[]) => {
    const ids = [...BUILTIN_NAMES, ...hof.map((e) => e.id)];
    const ev = await evalVsList(mainTheta, true, ids, seeds);
    for (let i = 0; i < 4; i++) builtinWR[BUILTIN_NAMES[i]] = ev.scores[i];
    for (let i = 0; i < hof.length; i++) hof[i].winRateVsMain = ev.scores[4 + i];
    return ev.scores;
  };

  // =========================================================================
  // PHASE 2: PSRO Main <-> Dedicated Exploiter Cycles
  // =========================================================================
  const nCycles = isSmoke ? 1 : 6;
  const cycleMs = p2Ms / nCycles;
  log(`--- PHASE 2: ${nCycles} PSRO cycles (${(p2Ms / 60_000).toFixed(1)}m total, ${(cycleMs / 60_000).toFixed(1)}m/cycle) ---`);

  for (let cyc = 1; cyc <= nCycles; cyc++) {
    if (remMs() < totalBudgetMs * 0.22) break;
    const cycFrac = (cyc - 1) / Math.max(1, nCycles - 1);

    // 2a. Train dedicated Exploiter against current Main
    const mainFlat = pool.toDenseNet(mainTheta).toFlat();
    await pool.syncOpponents([{ id: 'main_target', sizes: cfg.sizes, flat: mainFlat }]);

    const freshStart = cyc % 2 === 0;
    const expTheta = freshStart
      ? initXavierFlat(cfg.sizes, cfg.symmetric, rng, 0.25)
      : new Float64Array(mainTheta);
    if (!freshStart) {
      // Perturb forked exploiter to break out of Main's mirror basin
      for (let i = 0; i < dim; i++) expTheta[i] += rng.randn() * 0.08;
    }
    const expAdam = new Adam(dim);
    const expMs = cycleMs * 0.37;
    log(`  [Cycle ${cyc}/${nCycles}] Exploiter (${freshStart ? 'fresh' : 'fork+jitter'}) for ${(expMs / 60_000).toFixed(1)}m`);

    const expPairs = isSmoke ? 8 : 56;
    const expMatchPairs = isSmoke ? 2 : 4;
    let bestExpWR = -1;
    let bestExpFlat = pool.toDenseNet(expTheta).toFlat();

    await runESSegment({
      name: `Exp_${cyc}`,
      theta: expTheta,
      adam: expAdam,
      durationMs: expMs,
      pairs: expPairs,
      matchesPerCand: expMatchPairs * 2,
      sigmaStart: freshStart ? 0.14 : 0.09,
      sigmaEnd: 0.035,
      lrStart: freshStart ? 0.04 : 0.025,
      lrEnd: 0.008,
      weightDecay: 0.0003,
      shapingStart: SHAPING_PROFILES.exploiter,
      shapingEnd: SHAPING_PROFILES.sparse,
      pickMatches: () => {
        const ms: MatchSpec[] = [];
        for (let s = 0; s < expMatchPairs; s++) {
          const seed = trainStart + Math.floor(rng.next() * trainSpan);
          const oppId = rng.next() < 0.80 ? 'main_target' : BUILTIN_NAMES[rng.int(4)];
          ms.push({ seed, side: 0, oppId, weight: oppId === 'main_target' ? 1.2 : 0.5 });
          ms.push({ seed, side: 1, oppId, weight: oppId === 'main_target' ? 1.2 : 0.5 });
        }
        return ms;
      },
      logEvery: isSmoke ? 2 : 25,
      evalOpps: () => ['main_target', ...BUILTIN_NAMES],
      onEval: (sc) => {
        if (sc[0] > bestExpWR) {
          bestExpWR = sc[0];
          bestExpFlat = pool.toDenseNet(expTheta).toFlat();
        }
      },
    });

    // Evaluate exploiter vs Main on devFastSeeds and add to HoF
    const expEval = await evalVsList(bestExpFlat, false, ['main_target'], isSmoke ? devFastSeeds.slice(0, 8) : devLogSeeds);
    const expScoreVsMain = expEval.scores[0];
    log(`  [Cycle ${cyc}] Exp_${cyc} best vs Main = ${(expScoreVsMain * 100).toFixed(1)}%${expScoreVsMain > 0.52 ? ' *** EXPLOIT FOUND! ***' : ''}`);
    const expEntry: LeagueEntry = {
      id: `exp_c${cyc}`,
      tag: 'exploiter',
      sizes: cfg.sizes,
      flat: bestExpFlat,
      winRateVsMain: Math.max(0, 1 - expScoreVsMain),
      isExploiter: true,
      isCandidate: true,
      createdAtSec: elapsedSec(),
    };
    saveCheckpoint(expEntry);
    await addToHof(expEntry);

    // Also add final exploiter if distinct from best
    const expFinalFlat = pool.toDenseNet(expTheta).toFlat();
    if (expScoreVsMain > 0.45 && bestExpFlat !== expFinalFlat) {
      const ef: LeagueEntry = {
        id: `exp_c${cyc}_end`,
        tag: 'exploiter',
        sizes: cfg.sizes,
        flat: expFinalFlat,
        winRateVsMain: 0.45,
        isExploiter: true,
        isCandidate: false,
        createdAtSec: elapsedSec(),
      };
      await addToHof(ef);
    }

    // 2b. Refresh Main win rates and harden Main against HoF + builtins + self
    await refreshMainWinRates(isSmoke ? devFastSeeds.slice(0, 6) : devFastSeeds);
    const mainMs = cycleMs * 0.63;
    const sig0 = 0.085 - 0.035 * cycFrac;
    const sig1 = 0.035 - 0.012 * cycFrac;
    const lr0 = 0.024 - 0.010 * cycFrac;
    const lr1 = 0.008 - 0.003 * cycFrac;
    const shStart = cyc <= 2 ? SHAPING_PROFILES.balanced : cyc <= 4 ? SHAPING_PROFILES.mild : SHAPING_PROFILES.sparse;
    const shEnd = cyc <= 2 ? SHAPING_PROFILES.mild : SHAPING_PROFILES.sparse;

    log(`  [Cycle ${cyc}/${nCycles}] Main hardening for ${(mainMs / 60_000).toFixed(1)}m (HoF=${hof.length})`);
    const mainPairs = isSmoke ? 8 : 72;
    const mainMatchPairs = isSmoke ? 2 : 7; // 14 matches/cand

    await runESSegment({
      name: `Main_c${cyc}`,
      theta: mainTheta,
      adam: mainAdam,
      durationMs: mainMs,
      pairs: mainPairs,
      matchesPerCand: mainMatchPairs * 2,
      sigmaStart: sig0,
      sigmaEnd: sig1,
      lrStart: lr0,
      lrEnd: lr1,
      weightDecay: 0.0004,
      shapingStart: shStart,
      shapingEnd: shEnd,
      pickMatches: () => buildMainMatches(mainMatchPairs, 0.20, 0.14, builtinWR),
      logEvery: isSmoke ? 2 : 20,
      evalOpps: () => {
        // 4 builtins + 10 hardest HoF entries
        const hard = [...hof].sort((a, b) => a.winRateVsMain - b.winRateVsMain).slice(0, 10).map((e) => e.id);
        return [...BUILTIN_NAMES, ...hard];
      },
      onEval: (sc) => {
        for (let i = 0; i < 4; i++) builtinWR[BUILTIN_NAMES[i]] = sc[i];
        const hard = [...hof].sort((a, b) => a.winRateVsMain - b.winRateVsMain).slice(0, 10);
        for (let i = 0; i < hard.length; i++) {
          hard[i].winRateVsMain = 0.4 * hard[i].winRateVsMain + 0.6 * sc[4 + i];
        }
      },
      snapshotEvery: isSmoke ? 999 : 60,
      onSnapshot: async (g) => {
        const entry: LeagueEntry = {
          id: `main_c${cyc}_g${g}`,
          tag: 'phase2',
          sizes: cfg.sizes,
          flat: pool.toDenseNet(mainTheta).toFlat(),
          winRateVsMain: 0.5,
          isExploiter: false,
          isCandidate: true,
          createdAtSec: elapsedSec(),
        };
        saveCheckpoint(entry);
        await addToHof(entry);
      },
    });

    const mEnd: LeagueEntry = {
      id: `main_c${cyc}_end`,
      tag: 'phase2',
      sizes: cfg.sizes,
      flat: pool.toDenseNet(mainTheta).toFlat(),
      winRateVsMain: 0.5,
      isExploiter: false,
      isCandidate: true,
      createdAtSec: elapsedSec(),
    };
    saveCheckpoint(mEnd);
    await addToHof(mEnd);
    // Write safety backup
    if (cfg.writeBot) {
      fs.writeFileSync(path.join(cfg.outDir, 'checkpoints', 'latest_main.json'), JSON.stringify(pool.toDenseNet(mainTheta).toJSON()));
    }
  }

  // =========================================================================
  // PHASE 3: Pure-Sparse Nash-Weighted Final Polish
  // =========================================================================
  log(`--- PHASE 3: Pure-sparse Nash polish (${(Math.min(p3Ms, remMs() * 0.65) / 60_000).toFixed(1)}m) ---`);
  await refreshMainWinRates(isSmoke ? devFastSeeds.slice(0, 6) : devFastSeeds);

  // Compute approximate Nash distribution over top 18 HoF + 4 builtins
  const nashPool = [...hof].sort((a, b) => a.winRateVsMain - b.winRateVsMain).slice(0, 18);
  const nashEntrants = [
    ...BUILTIN_NAMES.map((id) => ({ id, isBuiltin: true })),
    ...nashPool.map((e) => ({ id: e.id, isBuiltin: false, flat: e.flat })),
  ];
  const nashRR = await runRoundRobin(nashEntrants, isSmoke ? devFastSeeds.slice(0, 6) : devFastSeeds);
  const nashIds = nashEntrants.map((e) => e.id);
  const nashWeights = nashRR.nash.map((p) => p + 0.01);
  log(`  Computed league Nash support over ${nashEntrants.length} opponents`);

  const polishBudget = Math.min(p3Ms, Math.max(0, remMs() - totalBudgetMs * 0.09));
  if (polishBudget > 5_000) {
    // Polish A: Main vs Nash + hardest PFSP + builtins + self (65% of polish budget)
    const polAMs = polishBudget * 0.65;
    await runESSegment({
      name: 'Polish_A',
      theta: mainTheta,
      adam: mainAdam,
      durationMs: polAMs,
      pairs: isSmoke ? 8 : 80,
      matchesPerCand: isSmoke ? 4 : 20, // 10 paired seeds = ultra-low variance
      sigmaStart: 0.045,
      sigmaEnd: 0.012,
      lrStart: 0.014,
      lrEnd: 0.003,
      weightDecay: 0.0005,
      shapingStart: SHAPING_PROFILES.sparse,
      shapingEnd: SHAPING_PROFILES.sparse,
      pickMatches: () => buildMainMatches(isSmoke ? 2 : 10, 0.15, 0.05, builtinWR, { ids: nashIds, weights: nashWeights }),
      logEvery: isSmoke ? 2 : 15,
      evalOpps: () => {
        const hard = [...hof].sort((a, b) => a.winRateVsMain - b.winRateVsMain).slice(0, 10).map((e) => e.id);
        return [...BUILTIN_NAMES, ...hard];
      },
      onEval: (sc) => {
        for (let i = 0; i < 4; i++) builtinWR[BUILTIN_NAMES[i]] = sc[i];
        const hard = [...hof].sort((a, b) => a.winRateVsMain - b.winRateVsMain).slice(0, 10);
        for (let i = 0; i < hard.length; i++) {
          hard[i].winRateVsMain = 0.4 * hard[i].winRateVsMain + 0.6 * sc[4 + i];
        }
      },
      snapshotEvery: isSmoke ? 999 : 30,
      onSnapshot: async (g) => {
        saveCheckpoint({
          id: `polishA_g${g}`,
          tag: 'polishA',
          sizes: cfg.sizes,
          flat: pool.toDenseNet(mainTheta).toFlat(),
          winRateVsMain: 0.5,
          isExploiter: false,
          isCandidate: true,
          createdAtSec: elapsedSec(),
        });
      },
    });
    saveCheckpoint({
      id: 'polishA_end',
      tag: 'polishA',
      sizes: cfg.sizes,
      flat: pool.toDenseNet(mainTheta).toFlat(),
      winRateVsMain: 0.5,
      isExploiter: false,
      isCandidate: true,
      createdAtSec: elapsedSec(),
    });

    // Polish B: tight anti-weakness polish starting from Polish_A end (35% of polish budget)
    const polBMs = Math.min(polishBudget * 0.35, Math.max(0, remMs() - totalBudgetMs * 0.08));
    if (polBMs > 5_000) {
      await refreshMainWinRates(isSmoke ? devFastSeeds.slice(0, 6) : devFastSeeds);
      const worstIds = [...hof].sort((a, b) => a.winRateVsMain - b.winRateVsMain).slice(0, 8).map((e) => e.id);
      const worstW = worstIds.map((_, i) => 1 / (i + 1));
      const polBTheta = new Float64Array(mainTheta);
      const polBAdam = new Adam(dim);
      await runESSegment({
        name: 'Polish_B',
        theta: polBTheta,
        adam: polBAdam,
        durationMs: polBMs,
        pairs: isSmoke ? 8 : 80,
        matchesPerCand: isSmoke ? 4 : 24, // 12 paired seeds
        sigmaStart: 0.025,
        sigmaEnd: 0.008,
        lrStart: 0.008,
        lrEnd: 0.002,
        weightDecay: 0.0005,
        shapingStart: SHAPING_PROFILES.sparse,
        shapingEnd: SHAPING_PROFILES.sparse,
        pickMatches: () => buildMainMatches(isSmoke ? 2 : 12, 0.20, 0.05, builtinWR, { ids: worstIds, weights: worstW }),
        logEvery: isSmoke ? 2 : 15,
        evalOpps: () => [...BUILTIN_NAMES, ...worstIds],
        snapshotEvery: isSmoke ? 999 : 25,
        onSnapshot: async (g) => {
          saveCheckpoint({
            id: `polishB_g${g}`,
            tag: 'polishB',
            sizes: cfg.sizes,
            flat: pool.toDenseNet(polBTheta).toFlat(),
            winRateVsMain: 0.5,
            isExploiter: false,
            isCandidate: true,
            createdAtSec: elapsedSec(),
          });
        },
      });
      saveCheckpoint({
        id: 'polishB_end',
        tag: 'polishB',
        sizes: cfg.sizes,
        flat: pool.toDenseNet(polBTheta).toFlat(),
        winRateVsMain: 0.5,
        isExploiter: false,
        isCandidate: true,
        createdAtSec: elapsedSec(),
      });
    }
  }

  // =========================================================================
  // PHASE 4: Full Held-Out Development Round-Robin & Champion Selection
  // =========================================================================
  log(`--- PHASE 4: Champion selection from ${allCandidates.length} candidates (rem=${(remMs() / 1000).toFixed(0)}s) ---`);
  // Deduplicate by id
  const uniqMap = new Map<string, LeagueEntry>();
  for (const c of allCandidates) uniqMap.set(c.id, c);
  let poolCands = Array.from(uniqMap.values());

  // Always include polish endpoints + latest mains + top exploiters; screen if > 26
  const maxRR = isSmoke ? 6 : 26;
  if (poolCands.length > maxRR) {
    // Quick screening vs 4 builtins + 10 hardest HoF anchors
    const anchors = [...BUILTIN_NAMES, ...hof.slice(-10).map((e) => e.id)];
    const screenSeeds = devFastSeeds.slice(0, isSmoke ? 6 : 20);
    const scored = [];
    for (const c of poolCands) {
      if (remMs() < 120_000) break;
      const ev = await evalVsList(c.flat, false, anchors, screenSeeds);
      const mean = ev.scores.reduce((a, b) => a + b, 0) / ev.scores.length;
      scored.push({ c, mean });
    }
    scored.sort((a, b) => b.mean - a.mean);
    poolCands = scored.slice(0, maxRR).map((s) => s.c);
    log(`  Screened down to top ${poolCands.length} candidates`);
  }

  const rrSeeds = isSmoke ? devRRSeeds.slice(0, 10) : remMs() > 180_000 ? devRRSeeds : devRRSeeds.slice(0, 40);
  const rrEntrants = [
    ...BUILTIN_NAMES.map((id) => ({ id, isBuiltin: true })),
    ...poolCands.map((c) => ({ id: c.id, isBuiltin: false, flat: c.flat })),
  ];
  log(`  Running round-robin: ${rrEntrants.length} entrants x ${rrSeeds.length} dev seeds x 2 sides = ${rrSeeds.length * 2} games/pair`);
  const rr = await runRoundRobin(rrEntrants, rrSeeds);
  const nE = rrEntrants.length;

  // Identify top-10 strongest opponents by Elo for meanVsTop10
  const eloOrder = rr.elo.map((e, i) => ({ i, e })).sort((a, b) => b.e - a.e);
  const top10Idx = eloOrder.slice(0, Math.min(10, nE)).map((x) => x.i);

  const rankings = [];
  for (let i = 4; i < nE; i++) {
    let meanAll = 0;
    let minAll = 1;
    let worstOpp = '';
    for (let j = 0; j < nE; j++) {
      if (i === j) continue;
      meanAll += rr.M[i][j];
      if (rr.M[i][j] < minAll) { minAll = rr.M[i][j]; worstOpp = rrEntrants[j].id; }
    }
    meanAll /= Math.max(1, nE - 1);
    let vsNash = 0;
    for (let j = 0; j < nE; j++) vsNash += rr.M[i][j] * rr.nash[j];
    let vsTop10 = 0;
    let tCnt = 0;
    for (const j of top10Idx) { if (i !== j) { vsTop10 += rr.M[i][j]; tCnt++; } }
    vsTop10 /= Math.max(1, tCnt);
    const vsBuiltins = [rr.M[i][0], rr.M[i][1], rr.M[i][2], rr.M[i][3]];
    const meanBuilt = vsBuiltins.reduce((a, b) => a + b, 0) / 4;
    const composite = 0.45 * vsNash + 0.30 * vsTop10 + 0.15 * meanAll + 0.10 * minAll;
    rankings.push({
      id: rrEntrants[i].id,
      flat: rrEntrants[i].flat!,
      composite,
      vsNash,
      nashW: rr.nash[i],
      vsTop10,
      meanAll,
      minAll,
      worstOpp,
      vsBuiltins,
      meanBuilt,
      elo: rr.elo[i],
    });
  }
  rankings.sort((a, b) => b.composite - a.composite);

  log(`  Top 10 candidates:`);
  for (const r of rankings.slice(0, 10)) {
    const bStr = r.vsBuiltins.map((v, i) => `${labels[i]}:${(v * 100).toFixed(0)}`).join(' ');
    log(
      `    ${r.id.padEnd(20)} comp=${(r.composite * 100).toFixed(2)}% vsN=${(r.vsNash * 100).toFixed(1)}% top10=${(r.vsTop10 * 100).toFixed(1)}% min=${(r.minAll * 100).toFixed(1)}% elo=${r.elo.toFixed(0)} | ${bStr} | worst=${r.worstOpp}`,
    );
  }

  let champion = rankings[0];
  // Optional 200-seed tie-break confirmation on top 5 + builtins if >= 60s left
  if (!isSmoke && rankings.length >= 2 && remMs() > 60_000) {
    const topK = rankings.slice(0, Math.min(5, rankings.length));
    const confSeeds = remMs() > 110_000 ? devTopSeeds : devTopSeeds.slice(0, 100);
    const confEntrants = [
      ...BUILTIN_NAMES.map((id) => ({ id, isBuiltin: true })),
      ...topK.map((r) => ({ id: r.id, isBuiltin: false, flat: r.flat })),
    ];
    log(`  Confirming top ${topK.length} on ${confSeeds.length} fresh dev seeds (${confSeeds.length * 2} games/pair)...`);
    const confRR = await runRoundRobin(confEntrants, confSeeds);
    let bestC = -1;
    for (let k = 0; k < topK.length; k++) {
      const i = 4 + k;
      let vsNash = 0;
      for (let j = 0; j < confEntrants.length; j++) vsNash += confRR.M[i][j] * confRR.nash[j];
      let meanPeers = 0;
      for (let j = 4; j < confEntrants.length; j++) if (j !== i) meanPeers += confRR.M[i][j];
      meanPeers /= Math.max(1, topK.length - 1);
      const bAvg = (confRR.M[i][0] + confRR.M[i][1] + confRR.M[i][2] + confRR.M[i][3]) / 4;
      const sc = 0.50 * vsNash + 0.30 * meanPeers + 0.20 * bAvg;
      log(`    ${topK[k].id.padEnd(20)} confScore=${(sc * 100).toFixed(2)}% vsNash=${(vsNash * 100).toFixed(1)}% vsPeers=${(meanPeers * 100).toFixed(1)}% vsBuilt=${(bAvg * 100).toFixed(1)}%`);
      if (sc > bestC) { bestC = sc; champion = topK[k]; }
    }
  }

  // Export frozen bot.json
  const champNet = DenseNet.fromFlat(cfg.sizes, champion.flat);
  const botJsonStr = JSON.stringify(champNet.toJSON());
  const sha256 = crypto.createHash('sha256').update(botJsonStr).digest('hex');
  if (cfg.writeBot) {
    fs.writeFileSync(path.join(cfg.outDir, 'bot.json'), botJsonStr);
    fs.writeFileSync(path.join(cfg.outDir, 'bot.sha256'), `${sha256}  bot.json\n`);
  }

  const totalWallSec = elapsedSec();
  const selectionReport = {
    startedAt: new Date(startWall).toISOString(),
    finishedAt: new Date().toISOString(),
    wallSeconds: totalWallSec,
    wallMinutes: Number((totalWallSec / 60).toFixed(2)),
    arch: cfg.sizes.join('-'),
    symmetric: cfg.symmetric,
    freeParams: dim,
    totalWeights: champNet.totalWeights,
    workers: cfg.workers,
    seed: cfg.seed,
    totalGenerations: totalGens,
    totalGames,
    totalTicks,
    championId: champion.id,
    sha256,
    rrSeedsCount: rrSeeds.length,
    top10: rankings.slice(0, 10).map(({ flat: _f, ...rest }) => rest),
  };
  fs.writeFileSync(path.join(cfg.outDir, 'selection.json'), JSON.stringify(selectionReport, null, 2));

  log(`================================================================`);
  log(`CHAMPION: ${champion.id} | SHA-256: ${sha256}`);
  log(`TOTAL: ${totalGens} gens, ${totalGames} games, ${(totalTicks / 1e6).toFixed(1)}M ticks in ${totalWallSec.toFixed(1)}s (${(totalWallSec / 60).toFixed(2)}m)`);
  log(`================================================================`);

  await pool.close();
  await new Promise<void>((res) => logStream.end(res));
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
