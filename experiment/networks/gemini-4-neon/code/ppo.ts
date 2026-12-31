// Data-parallel PPO with asymmetric critic, Z2 mirror augmentation (or exact Z2 symmetry),
// potential-based shaping, randomized starts, and PFSP self-play + Hall of Fame.
import fs from 'node:fs';
import path from 'node:path';
import { Worker } from 'node:worker_threads';
import {
  BUILTIN_NAMES,
  DenseNet,
  FastRng,
  expandSymFlat,
  initXavierFlat,
  symParamCount,
} from './sim.ts';
import { foldSymGrad } from './mlp.ts';

interface Config {
  workers: number;
  actorSizes: number[];
  criticSizes: number[];
  symmetric: boolean;
  mirrorAug: boolean;
  minutes: number;
  stepsPerIter: number;
  epochs: number;
  minibatches: number;
  lrStart: number;
  lrEnd: number;
  criticLrMult: number;
  gamma: number;
  lam: number;
  clipEps: number;
  entStart: number;
  entEnd: number;
  vfCoef: number;
  stdStart: number;
  stdMin: number;
  shapeStart: number;
  shapeEnd: number;
  randStart: number;
  drawPen: number;
  speedW: number;
  seed: number;
  outDir: string;
  initJson?: string;
}

function parseArgs(): Config {
  const args = process.argv.slice(2);
  const get = (k: string, def?: string) => {
    const i = args.indexOf(`--${k}`);
    return i >= 0 && i + 1 < args.length ? args[i + 1] : def;
  };
  const actorSizes = get('arch', '15-48-48-2')!.split('-').map(Number);
  const criticSizes = get('critic', '30-64-64-1')!.split('-').map(Number);
  const sym = get('sym', 'false') === 'true';
  return {
    workers: Number(get('workers', '10')),
    actorSizes,
    criticSizes,
    symmetric: sym,
    mirrorAug: get('mirror', sym ? 'false' : 'true') === 'true',
    minutes: Number(get('minutes', '2')),
    stepsPerIter: Number(get('steps', '16384')),
    epochs: Number(get('epochs', '3')),
    minibatches: Number(get('mb', '8')),
    lrStart: Number(get('lr', '0.0015')),
    lrEnd: Number(get('lrEnd', '0.0002')),
    criticLrMult: Number(get('clr', '1.5')),
    gamma: Number(get('gamma', '0.995')),
    lam: Number(get('lam', '0.95')),
    clipEps: Number(get('clip', '0.2')),
    entStart: Number(get('ent', '0.008')),
    entEnd: Number(get('entEnd', '0.0005')),
    vfCoef: Number(get('vf', '0.5')),
    stdStart: Number(get('std', '0.7')),
    stdMin: Number(get('stdMin', '0.12')),
    shapeStart: Number(get('shape', '0.35')),
    shapeEnd: Number(get('shapeEnd', '0.05')),
    randStart: Number(get('randStart', '0.30')),
    drawPen: Number(get('drawPen', '-0.12')),
    speedW: Number(get('speedW', '0.12')),
    seed: Number(get('seed', '202')),
    outDir: get('out', 'competitors/gemini-4-neon/trials/ppo_test')!,
    initJson: get('init'),
  };
}

class AdamOpt {
  readonly m: Float64Array;
  readonly v: Float64Array;
  t = 0;
  constructor(dim: number) {
    this.m = new Float64Array(dim);
    this.v = new Float64Array(dim);
  }
  step(params: Float64Array, grad: Float64Array, lr: number, maxNorm = 0.5, wd = 0): number {
    let sq = 0;
    for (let i = 0; i < grad.length; i++) sq += grad[i] * grad[i];
    const norm = Math.sqrt(sq);
    const clip = norm > maxNorm && norm > 0 ? maxNorm / norm : 1;
    this.t++;
    const b1 = 0.9, b2 = 0.999, eps = 1e-8;
    const step = lr * (Math.sqrt(1 - b2 ** this.t) / (1 - b1 ** this.t));
    const m = this.m, v = this.v;
    for (let i = 0; i < params.length; i++) {
      const g = grad[i] * clip;
      const mi = b1 * m[i] + (1 - b1) * g;
      const vi = b2 * v[i] + (1 - b2) * g * g;
      m[i] = mi;
      v[i] = vi;
      if (wd > 0) params[i] *= 1 - lr * wd;
      params[i] -= step * (mi / (Math.sqrt(vi) + eps));
    }
    return norm;
  }
}

interface ArchiveEntry {
  id: string;
  sizes: number[];
  flat: Float64Array;
  winRate: number;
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
  const devSeeds = Array.from({ length: 50 }, (_, i) => resv.development[0] + i);

  const rng = new FastRng(cfg.seed);
  const fullActorDim = new DenseNet(cfg.actorSizes).totalParams;
  const symDim = cfg.symmetric ? symParamCount(cfg.actorSizes) : fullActorDim;
  const criticDim = new DenseNet(cfg.criticSizes).totalParams;

  let actorParam: Float64Array;
  if (cfg.initJson) {
    if (cfg.symmetric) throw new Error('--init requires --sym false');
    actorParam = DenseNet.fromJSON(JSON.parse(fs.readFileSync(cfg.initJson, 'utf8'))).toFlat();
  } else {
    actorParam = initXavierFlat(cfg.actorSizes, cfg.symmetric, rng, 0.05);
  }
  const criticParam = initXavierFlat(cfg.criticSizes, false, rng, 0.5);
  const logStd = new Float64Array([Math.log(cfg.stdStart), Math.log(cfg.stdStart)]);

  const actorOpt = new AdamOpt(symDim);
  const criticOpt = new AdamOpt(criticDim);
  const lsOpt = new AdamOpt(2);

  const actorNetTmp = new DenseNet(cfg.actorSizes);
  const getActorFull = (): Float64Array => {
    if (!cfg.symmetric) return actorParam;
    expandSymFlat(cfg.actorSizes, actorParam, actorNetTmp);
    return actorNetTmp.toFlat();
  };

  const workerUrl = new URL('./ppo_worker.ts', import.meta.url);
  const workers: Worker[] = [];
  for (let i = 0; i < cfg.workers; i++) {
    const w = new Worker(workerUrl, {
      workerData: {
        workerId: i,
        actorSizes: cfg.actorSizes,
        criticSizes: cfg.criticSizes,
        seed: cfg.seed + 1009 * (i + 1),
      },
    });
    w.on('error', (err) => console.error(`[PPOWorker ${i}]`, err));
    workers.push(w);
  }

  const synced = new Set<string>();
  const syncOpps = async (opps: { id: string; sizes: number[]; flat: Float64Array }[]) => {
    const fresh = opps.filter((o) => !synced.has(o.id) || o.id === 'self_latest');
    if (fresh.length === 0) return;
    await Promise.all(
      workers.map(
        (w) =>
          new Promise<void>((res) => {
            const fn = (m: { type: string }) => { if (m.type === 'synced') { w.off('message', fn); res(); } };
            w.on('message', fn);
            w.postMessage({ type: 'syncOpps', opps: fresh });
          }),
      ),
    );
    for (const o of fresh) if (o.id !== 'self_latest') synced.add(o.id);
  };

  const builtinWR: Record<string, number> = { Dummy: 0.5, Charger: 0.05, Circler: 0.1, Guardian: 0.05 };
  const archive: ArchiveEntry[] = [];

  await syncOpps([{ id: 'self_latest', sizes: cfg.actorSizes, flat: getActorFull() }]);

  const tStart = performance.now();
  const deadline = tStart + cfg.minutes * 60_000;
  let iter = 0;
  let totalSteps = 0;
  let totalGames = 0;
  let bestAvg = -1;

  const gActorFull = new Float64Array(fullActorDim);
  const gActorSym = new Float64Array(symDim);
  const gCritic = new Float64Array(criticDim);
  const gLS = new Float64Array(2);

  console.log(
    `PPO start: actor=${cfg.actorSizes.join('-')} sym=${cfg.symmetric} mirror=${cfg.mirrorAug} dim=${symDim} critic=${cfg.criticSizes.join('-')} workers=${cfg.workers} steps=${cfg.stepsPerIter} min=${cfg.minutes}`,
  );

  while (performance.now() < deadline) {
    const itT0 = performance.now();
    const frac = Math.min(1, (itT0 - tStart) / (cfg.minutes * 60_000));
    const lr = cfg.lrStart * (cfg.lrEnd / cfg.lrStart) ** frac;
    const entCoef = cfg.entStart * (cfg.entEnd / cfg.entStart) ** frac;
    const shapeW = cfg.shapeStart * (1 - frac) + cfg.shapeEnd * frac;
    const distW = frac < 0.15 ? 0.08 * (1 - frac / 0.15) : 0;
    const randStartP = frac < 0.65 ? cfg.randStart * (1 - frac / 0.65) : 0;
    const drawPen = frac < 0.8 ? cfg.drawPen * (1 - frac / 0.8) : 0;
    const minLogStd = Math.log(cfg.stdMin);
    const stdCap = frac < 0.7 ? cfg.stdStart : cfg.stdStart + (cfg.stdMin * 1.5 - cfg.stdStart) * ((frac - 0.7) / 0.3);
    const maxLogStd = Math.log(Math.max(cfg.stdMin, stdCap));
    if (logStd[0] > maxLogStd) logStd[0] = maxLogStd;
    if (logStd[1] > maxLogStd) logStd[1] = maxLogStd;
    if (logStd[0] < minLogStd) logStd[0] = minLogStd;
    if (logStd[1] < minLogStd) logStd[1] = minLogStd;

    // Build PFSP opponent distribution
    const oppIds: string[] = [];
    const oppWeights: number[] = [];
    const bFrac = archive.length === 0 ? 0.90 : frac < 0.15 ? 0.65 : 0.25;
    const bRaw = BUILTIN_NAMES.map((n) => (1.03 - builtinWR[n]) ** 1.6);
    const bSum = bRaw.reduce((a, b) => a + b, 0);
    for (let i = 0; i < BUILTIN_NAMES.length; i++) {
      oppIds.push(BUILTIN_NAMES[i]);
      oppWeights.push(bFrac * (bRaw[i] / bSum));
    }
    const selfFrac = archive.length === 0 ? 1 - bFrac : 0.25;
    oppIds.push('self_latest');
    oppWeights.push(selfFrac);
    if (archive.length > 0) {
      const aFrac = Math.max(0, 1 - bFrac - selfFrac);
      const aRaw = archive.map((e) => (1.03 - e.winRate) ** 2.0 + 0.06);
      const aSum = aRaw.reduce((a, b) => a + b, 0);
      for (let i = 0; i < archive.length; i++) {
        oppIds.push(archive[i].id);
        oppWeights.push(aFrac * (aRaw[i] / aSum));
      }
    }
    const wTot = oppWeights.reduce((a, b) => a + b, 0);
    const oppCdf: number[] = [];
    let acc = 0;
    for (const w of oppWeights) { acc += w / wTot; oppCdf.push(acc); }

    const actorFull = getActorFull();
    const perWorker = Math.ceil(cfg.stepsPerIter / cfg.workers);
    const rollRes = await Promise.all(
      workers.map(
        (w) =>
          new Promise<{
            steps: number; advSum: number; advSqSum: number;
            episodes: number; wins: number; draws: number; losses: number; totalTicks: number;
          }>((res) => {
            const fn = (m: any) => { if (m.type === 'rolloutDone') { w.off('message', fn); res(m); } };
            w.on('message', fn);
            w.postMessage({
              type: 'rollout',
              actorFlat: actorFull,
              criticFlat: criticParam,
              logStd: [logStd[0], logStd[1]],
              minSteps: perWorker,
              maxSteps: perWorker + 900,
              gamma: cfg.gamma,
              lam: cfg.lam,
              shapeW,
              distW,
              speedW: cfg.speedW,
              drawPen,
              randStartP,
              trainStart,
              trainSpan,
              oppIds,
              oppCdf,
            });
          }),
      ),
    );
    const rollMs = performance.now() - itT0;

    let batchSteps = 0, advSum = 0, advSqSum = 0, eps = 0, wins = 0, draws = 0, losses = 0, ticks = 0;
    let maxWSteps = 0;
    for (const r of rollRes) {
      batchSteps += r.steps;
      advSum += r.advSum;
      advSqSum += r.advSqSum;
      eps += r.episodes;
      wins += r.wins; draws += r.draws; losses += r.losses;
      ticks += r.totalTicks;
      if (r.steps > maxWSteps) maxWSteps = r.steps;
    }
    const advMean = advSum / batchSteps;
    const advStd = Math.sqrt(Math.max(1e-8, advSqSum / batchSteps - advMean * advMean));
    totalSteps += batchSteps;
    totalGames += eps;

    // PPO epochs (data-parallel minibatch gradient accumulation)
    const updT0 = performance.now();
    let lastKl = 0, lastClip = 0, lastVf = 0;
    let earlyStop = false;
    for (let ep = 0; ep < cfg.epochs && !earlyStop; ep++) {
      await Promise.all(
        workers.map(
          (w) =>
            new Promise<void>((res) => {
              const fn = (m: any) => { if (m.type === 'shuffled') { w.off('message', fn); res(); } };
              w.on('message', fn);
              w.postMessage({ type: 'shuffle' });
            }),
        ),
      );

      const mbSize = Math.ceil(maxWSteps / cfg.minibatches);
      for (let mb = 0; mb < cfg.minibatches; mb++) {
        const sIdx = mb * mbSize;
        const eIdx = sIdx + mbSize;
        const curAFull = getActorFull();
        const gRes = await Promise.all(
          workers.map(
            (w) =>
              new Promise<{
                dActor: Float64Array; dCritic: Float64Array;
                dLS0: number; dLS1: number; piLoss: number; vfLoss: number;
                klSum: number; clipCount: number; count: number;
              }>((res) => {
                const fn = (m: any) => { if (m.type === 'gradDone') { w.off('message', fn); res(m); } };
                w.on('message', fn);
                w.postMessage({
                  type: 'grad',
                  actorFlat: curAFull,
                  criticFlat: criticParam,
                  logStd: [logStd[0], logStd[1]],
                  advMean,
                  advStd,
                  clipEps: cfg.clipEps,
                  entCoef,
                  vfCoef: cfg.vfCoef,
                  muPen: 0.05,
                  muCap: 2.2 + 1.8 * frac,
                  mirrorAug: cfg.mirrorAug,
                  startIdx: sIdx,
                  endIdx: eIdx,
                });
              }),
          ),
        );

        gActorFull.fill(0);
        gCritic.fill(0);
        let dLS0 = 0, dLS1 = 0, cnt = 0, kl = 0, cc = 0, vl = 0;
        for (const r of gRes) {
          cnt += r.count;
          kl += r.klSum;
          cc += r.clipCount;
          vl += r.vfLoss;
          dLS0 += r.dLS0;
          dLS1 += r.dLS1;
          for (let i = 0; i < fullActorDim; i++) gActorFull[i] += r.dActor[i];
          for (let i = 0; i < criticDim; i++) gCritic[i] += r.dCritic[i];
        }
        if (cnt === 0) continue;
        const invCnt = 1 / cnt;
        for (let i = 0; i < fullActorDim; i++) gActorFull[i] *= invCnt;
        for (let i = 0; i < criticDim; i++) gCritic[i] *= invCnt;
        gLS[0] = dLS0 * invCnt;
        gLS[1] = dLS1 * invCnt;
        if (cfg.symmetric) {
          const avg = 0.5 * (gLS[0] + gLS[1]);
          gLS[0] = avg;
          gLS[1] = avg;
        }

        if (cfg.symmetric) {
          foldSymGrad(cfg.actorSizes, gActorFull, gActorSym);
          actorOpt.step(actorParam, gActorSym, lr, 0.5, 1e-4);
        } else {
          actorOpt.step(actorParam, gActorFull, lr, 0.5, 1e-4);
        }
        criticOpt.step(criticParam, gCritic, lr * cfg.criticLrMult, 0.5, 1e-4);
        lsOpt.step(logStd, gLS, lr * 0.5, 0.5, 0);
        if (cfg.symmetric) {
          const avg = 0.5 * (logStd[0] + logStd[1]);
          logStd[0] = avg;
          logStd[1] = avg;
        }

        lastKl = kl * invCnt;
        lastClip = cc * invCnt;
        lastVf = vl * invCnt;
        if (lastKl > 0.04) {
          earlyStop = true;
          break;
        }
      }
    }
    const updMs = performance.now() - updT0;
    iter++;

    if (iter % 2 === 0) {
      await syncOpps([{ id: 'self_latest', sizes: cfg.actorSizes, flat: getActorFull() }]);
    }

    if (iter % 20 === 0 && (builtinWR.Charger + builtinWR.Guardian + builtinWR.Circler) / 3 > 0.55) {
      const id = `ppo_i${iter}`;
      const flat = new Float64Array(getActorFull());
      archive.push({ id, sizes: cfg.actorSizes, flat, winRate: 0.5 });
      await syncOpps([{ id, sizes: cfg.actorSizes, flat }]);
      if (archive.length > 40) {
        let dropIdx = -1, maxWR = -1;
        for (let i = 2; i < archive.length - 12; i++) {
          if (archive[i].winRate > maxWR) { maxWR = archive[i].winRate; dropIdx = i; }
        }
        if (dropIdx >= 0) archive.splice(dropIdx, 1);
      }
    }

    const elapsed = (performance.now() - tStart) / 1000;
    if (iter === 1 || iter % 10 === 0) {
      const af = getActorFull();
      const sampleArch = archive.slice(-10);
      const jobs: { jobId: number; oppId: string; seeds: number[] }[] = [];
      for (const bn of BUILTIN_NAMES) jobs.push({ jobId: jobs.length, oppId: bn, seeds: devSeeds });
      for (const ae of sampleArch) jobs.push({ jobId: jobs.length, oppId: ae.id, seeds: devSeeds.slice(0, 20) });

      // Dispatch across workers
      const evOut: { wins: number; draws: number; losses: number; ticks: number }[] = new Array(jobs.length);
      let cursor = 0;
      await Promise.all(
        workers.map(
          (w) =>
            new Promise<void>((res) => {
              const send = () => {
                if (cursor >= jobs.length) { w.off('message', fn); res(); return; }
                const batch = jobs.slice(cursor, cursor + 1);
                cursor += batch.length;
                w.postMessage({ type: 'eval', actorFlat: af, jobs: batch });
              };
              const fn = (m: any) => {
                if (m.type !== 'evalDone') return;
                for (const r of m.results) evOut[r.jobId] = r;
                send();
              };
              w.on('message', fn);
              send();
            }),
        ),
      );

      const labels = ['Du', 'Ch', 'Ci', 'Gu'];
      const bStr: string[] = [];
      let bSum = 0;
      for (let i = 0; i < 4; i++) {
        const r = evOut[i];
        const sc = (r.wins + 0.5 * r.draws) / (r.wins + r.draws + r.losses);
        builtinWR[BUILTIN_NAMES[i]] = sc;
        bSum += sc;
        bStr.push(`${labels[i]}:${(sc * 100).toFixed(0)}%`);
      }
      let aSum = 0;
      for (let i = 0; i < sampleArch.length; i++) {
        const r = evOut[4 + i];
        const sc = (r.wins + 0.5 * r.draws) / (r.wins + r.draws + r.losses);
        sampleArch[i].winRate = 0.5 * sampleArch[i].winRate + 0.5 * sc;
        aSum += sc;
      }
      const avgB = bSum / 4;
      const aMean = sampleArch.length > 0 ? aSum / sampleArch.length : 0.5;
      const stdStr = `${Math.exp(logStd[0]).toFixed(2)}`;
      console.log(
        `[${elapsed.toFixed(0).padStart(4)}s] it=${String(iter).padStart(4)} std=${stdStr} kl=${lastKl.toFixed(4)} vf=${lastVf.toFixed(3)} | ${bStr.join(' ')} avg=${(avgB * 100).toFixed(1)}% | hof(${archive.length})=${(aMean * 100).toFixed(1)}% | roll=${rollMs.toFixed(0)}ms upd=${updMs.toFixed(0)}ms (${batchSteps}st, ${Math.round(ticks / Math.max(1, eps))}t/g)`,
      );

      const net = DenseNet.fromFlat(cfg.actorSizes, af);
      if (avgB >= bestAvg) {
        bestAvg = avgB;
        fs.writeFileSync(path.join(cfg.outDir, 'best_builtin.json'), JSON.stringify(net.toJSON()));
      }
      fs.writeFileSync(path.join(cfg.outDir, 'latest.json'), JSON.stringify(net.toJSON()));
    }
  }

  const finalNet = DenseNet.fromFlat(cfg.actorSizes, getActorFull());
  fs.writeFileSync(path.join(cfg.outDir, 'final.json'), JSON.stringify(finalNet.toJSON()));
  const totalSec = (performance.now() - tStart) / 1000;
  console.log(
    `PPO done: ${iter} iters, ${(totalSteps / 1e6).toFixed(2)}M steps, ${totalGames} games in ${totalSec.toFixed(1)}s`,
  );
  await Promise.all(workers.map((w) => w.terminate()));
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
