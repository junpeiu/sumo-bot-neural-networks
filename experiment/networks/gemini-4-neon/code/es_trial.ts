// OpenAI-ES with PFSP + Hall of Fame + optional Z2 symmetry.
import fs from 'node:fs';
import path from 'node:path';
import {
  BUILTIN_NAMES,
  DenseNet,
  FastRng,
  initXavierFlat,
} from './sim.ts';
import { Adam, ESWorkerPool, type MatchSpec } from './es_pool.ts';
import { centeredRanks } from './game_theory.ts';

interface Config {
  workers: number;
  sizes: number[];
  symmetric: boolean;
  minutes: number;
  pairs: number;
  matchesPerCand: number;
  sigmaStart: number;
  sigmaEnd: number;
  lrStart: number;
  lrEnd: number;
  weightDecay: number;
  seed: number;
  outDir: string;
  initJson?: string;
}

function parseArgs(): Config {
  const args = process.argv.slice(2);
  const get = (k: string, def?: string) => {
    const i = args.indexOf(`--${k}`);
    if (i >= 0 && i + 1 < args.length) return args[i + 1];
    return def;
  };
  const archStr = get('arch', '15-48-48-2')!;
  return {
    workers: Number(get('workers', '10')),
    sizes: archStr.split('-').map(Number),
    symmetric: get('sym', 'true') !== 'false',
    minutes: Number(get('minutes', '2')),
    pairs: Number(get('pairs', '64')),
    matchesPerCand: Number(get('matches', '20')),
    sigmaStart: Number(get('sigma', '0.06')),
    sigmaEnd: Number(get('sigmaEnd', '0.02')),
    lrStart: Number(get('lr', '0.03')),
    lrEnd: Number(get('lrEnd', '0.008')),
    weightDecay: Number(get('wd', '0.0005')),
    seed: Number(get('seed', '101')),
    outDir: get('out', 'competitors/gemini-4-neon/trials/es_test')!,
    initJson: get('init'),
  };
}

interface ArchiveEntry {
  id: string;
  sizes: number[];
  flat: Float64Array;
  winRate: number; // EMA of our win rate against this opponent
  addedGen: number;
}

async function main(): Promise<void> {
  const cfg = parseArgs();
  fs.mkdirSync(cfg.outDir, { recursive: true });
  const resv = JSON.parse(fs.readFileSync('reservation.json', 'utf8')) as {
    training: [number, number];
    development: [number, number];
  };
  const trainStart = resv.training[0];
  const trainSpan = resv.training[1] - resv.training[0] + 1;
  const devStart = resv.development[0];
  const devSeeds = Array.from({ length: 50 }, (_, i) => devStart + i);

  const rng = new FastRng(cfg.seed);
  const pool = new ESWorkerPool(cfg.workers, cfg.sizes, cfg.symmetric, cfg.seed + 7919);
  const dim = pool.paramDim;

  let theta: Float64Array;
  if (cfg.initJson) {
    if (cfg.symmetric) throw new Error('--init requires --sym false');
    const net = DenseNet.fromJSON(JSON.parse(fs.readFileSync(cfg.initJson, 'utf8')));
    theta = net.toFlat();
  } else {
    theta = initXavierFlat(cfg.sizes, cfg.symmetric, rng, 0.25);
  }
  const adam = new Adam(dim);
  const grad = new Float64Array(dim);
  const noise = pool.noise;
  const noiseLen = noise.length;

  const builtinWR: Record<string, number> = {
    Dummy: 0.5,
    Charger: 0.1,
    Circler: 0.2,
    Guardian: 0.1,
  };
  const archive: ArchiveEntry[] = [];
  const tStart = performance.now();
  const deadline = tStart + cfg.minutes * 60_000;

  let gen = 0;
  let totalGames = 0;
  let totalTicks = 0;
  let bestScore = -1;

  console.log(
    `ES start: arch=${cfg.sizes.join('-')} sym=${cfg.symmetric} dim=${dim} workers=${cfg.workers} pairs=${cfg.pairs} (${cfg.pairs * 2} cands) matches=${cfg.matchesPerCand} min=${cfg.minutes}`,
  );

  // Sync initial self
  const syncSelf = async () => {
    const net = pool.toDenseNet(theta);
    await pool.syncOpponents([{ id: 'self_latest', sizes: cfg.sizes, flat: net.toFlat() }]);
  };
  await syncSelf();

  while (performance.now() < deadline) {
    const genT0 = performance.now();
    const frac = Math.min(1, (genT0 - tStart) / (cfg.minutes * 60_000));
    const sigma = cfg.sigmaStart * (cfg.sigmaEnd / cfg.sigmaStart) ** frac;
    const lr = cfg.lrStart * (cfg.lrEnd / cfg.lrStart) ** frac;

    const shapingMode: 'bootstrap' | 'mild' | 'sparse' =
      frac < 0.12 ? 'bootstrap' : frac < 0.75 ? 'mild' : 'sparse';

    // Build opponent match list using PFSP (always paired sides on same seed!)
    const nSeeds = Math.max(1, Math.floor(cfg.matchesPerCand / 2));
    const matches: MatchSpec[] = [];
    const pickOpp = (): string => {
      const u = rng.next();
      if (archive.length === 0 || u < (frac < 0.1 ? 0.85 : 0.30)) {
        // PFSP over builtins
        const weights = BUILTIN_NAMES.map((n) => (1.02 - builtinWR[n]) ** 1.5);
        const sum = weights.reduce((a, b) => a + b, 0);
        let r = rng.next() * sum;
        for (let i = 0; i < BUILTIN_NAMES.length; i++) {
          r -= weights[i];
          if (r <= 0) return BUILTIN_NAMES[i];
        }
        return BUILTIN_NAMES[3];
      }
      if (u < 0.55) {
        return 'self_latest';
      }
      // PFSP over archive
      const weights = archive.map((e) => (1.02 - e.winRate) ** 2.0 + 0.05);
      const sum = weights.reduce((a, b) => a + b, 0);
      let r = rng.next() * sum;
      for (let i = 0; i < archive.length; i++) {
        r -= weights[i];
        if (r <= 0) return archive[i].id;
      }
      return archive[archive.length - 1].id;
    };

    for (let s = 0; s < nSeeds; s++) {
      const seed = trainStart + Math.floor(rng.next() * trainSpan);
      const oppId = pickOpp();
      matches.push({ seed, side: 0, oppId, weight: 1 });
      matches.push({ seed, side: 1, oppId, weight: 1 });
    }

    const noiseIndices: number[] = new Array(cfg.pairs);
    for (let k = 0; k < cfg.pairs; k++) noiseIndices[k] = rng.int(noiseLen);

    const chunk = Math.max(1, Math.min(4, Math.ceil(cfg.pairs / (cfg.workers * 3))));
    const res = await pool.evalPairs(theta, sigma, noiseIndices, matches, shapingMode, chunk);
    totalGames += res.totalGames;
    totalTicks += res.totalTicks;

    // Centered rank across all 2*pairs fitnesses
    const allFit = new Float64Array(cfg.pairs * 2);
    for (let k = 0; k < cfg.pairs; k++) {
      allFit[k] = res.fitPos[k];
      allFit[k + cfg.pairs] = res.fitNeg[k];
    }
    const ranks = centeredRanks(allFit);

    grad.fill(0);
    const scale = 1 / (cfg.pairs * 2 * sigma);
    for (let k = 0; k < cfg.pairs; k++) {
      const diff = (ranks[k] - ranks[k + cfg.pairs]) * scale;
      if (diff === 0) continue;
      const idx = noiseIndices[k];
      if (idx + dim <= noiseLen) {
        for (let i = 0; i < dim; i++) grad[i] += diff * noise[idx + i];
      } else {
        for (let i = 0; i < dim; i++) grad[i] += diff * noise[(idx + i) % noiseLen];
      }
    }

    adam.stepAscent(theta, grad, lr, cfg.weightDecay);
    gen++;

    if (gen % 3 === 0) await syncSelf();

    // Periodic archive snapshot
    if (gen % 20 === 0 && (builtinWR.Charger + builtinWR.Guardian + builtinWR.Circler) / 3 > 0.55) {
      const id = `hof_g${gen}`;
      const net = pool.toDenseNet(theta);
      const flat = net.toFlat();
      archive.push({ id, sizes: cfg.sizes, flat, winRate: 0.5, addedGen: gen });
      await pool.syncOpponents([{ id, sizes: cfg.sizes, flat }]);
      if (archive.length > 40) {
        // Keep oldest few, strongest/hardest, and newest
        let dropIdx = -1;
        let maxWR = -1;
        for (let i = 2; i < archive.length - 10; i++) {
          if (archive[i].winRate > maxWR) {
            maxWR = archive[i].winRate;
            dropIdx = i;
          }
        }
        if (dropIdx >= 0) archive.splice(dropIdx, 1);
      }
    }

    // Periodic dev eval
    const elapsed = (performance.now() - tStart) / 1000;
    if (gen === 1 || gen % 15 === 0) {
      const net = pool.toDenseNet(theta);
      const flat = net.toFlat();
      const jobs: { jobId: number; netA: { sizes: number[]; flat: Float64Array }; netB: { id: string }; seeds: number[] }[] = [];
      for (const bn of BUILTIN_NAMES) {
        jobs.push({ jobId: jobs.length, netA: { sizes: cfg.sizes, flat }, netB: { id: bn }, seeds: devSeeds });
      }
      // Also eval against up to 12 archive entries to refresh PFSP win rates
      const sampleArch = archive.slice(-12);
      for (const ae of sampleArch) {
        jobs.push({ jobId: jobs.length, netA: { sizes: cfg.sizes, flat }, netB: { id: ae.id }, seeds: devSeeds.slice(0, 20) });
      }
      const ev = await pool.evalNetJobs(jobs, 1);
      const labels = ['Du', 'Ch', 'Ci', 'Gu'];
      const bStr: string[] = [];
      let bSum = 0;
      for (let i = 0; i < BUILTIN_NAMES.length; i++) {
        const r = ev[i];
        const n = r.wins + r.draws + r.losses;
        const sc = (r.wins + 0.5 * r.draws) / n;
        builtinWR[BUILTIN_NAMES[i]] = sc;
        bSum += sc;
        bStr.push(`${labels[i]}:${(sc * 100).toFixed(0)}%`);
      }
      let aSum = 0;
      for (let i = 0; i < sampleArch.length; i++) {
        const r = ev[4 + i];
        const n = r.wins + r.draws + r.losses;
        const sc = (r.wins + 0.5 * r.draws) / n;
        sampleArch[i].winRate = 0.5 * sampleArch[i].winRate + 0.5 * sc;
        aSum += sc;
      }
      const aMean = sampleArch.length > 0 ? aSum / sampleArch.length : 0.5;
      const avgB = bSum / 4;
      const genMs = performance.now() - genT0;
      const gps = res.totalGames / (genMs / 1000);
      console.log(
        `[${elapsed.toFixed(0).padStart(4)}s] g=${String(gen).padStart(4)} ${shapingMode.padEnd(4).slice(0, 4)} sig=${sigma.toFixed(3)} lr=${lr.toFixed(3)} | ${bStr.join(' ')} avg=${(avgB * 100).toFixed(1)}% | hof(${archive.length})=${(aMean * 100).toFixed(1)}% | ${gps.toFixed(0)} g/s (${Math.round(res.totalTicks / res.totalGames)} t/g)`,
      );

      if (avgB >= bestScore) {
        bestScore = avgB;
        fs.writeFileSync(path.join(cfg.outDir, 'best_builtin.json'), JSON.stringify(net.toJSON()));
      }
      fs.writeFileSync(path.join(cfg.outDir, 'latest.json'), JSON.stringify(net.toJSON()));
    }
  }

  const finalNet = pool.toDenseNet(theta);
  fs.writeFileSync(path.join(cfg.outDir, 'final.json'), JSON.stringify(finalNet.toJSON()));
  const totalSec = (performance.now() - tStart) / 1000;
  console.log(
    `ES done: ${gen} gens, ${totalGames} games, ${(totalTicks / 1e6).toFixed(1)}M ticks in ${totalSec.toFixed(1)}s (${(totalGames / totalSec).toFixed(0)} g/s)`,
  );
  await pool.close();
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
