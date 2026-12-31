import { mkdirSync, writeFileSync, appendFileSync, readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { networkPolicy, type Network } from '../../src/simulation.ts';
import { FastNet, mulberry32 } from './fastnn.ts';
import { collectDagger, collectTeacherData, mutateNet, practiceOpponents, trainSupervised } from './learn.ts';
import { evalVsPractice, netPolicy } from './match.ts';
import { clipParams, policyFromParams, type Params } from './param.ts';
import { EvalPool } from './pool.ts';
import type { EvalJob } from './evaljob.ts';

const here = dirname(fileURLToPath(import.meta.url));
const SIZES = [15, 96, 96, 48, 2];
const TRAIN0 = 830000000;
const DEV0 = 2530000000;

type Args = { official: boolean; minutes: number; workers: number; seed: number };

function parseArgs(): Args {
  const argv = process.argv.slice(2);
  const get = (flag: string, fallback: string) => {
    const i = argv.indexOf(flag);
    return i >= 0 ? argv[i + 1] : fallback;
  };
  return {
    official: argv.includes('--official'),
    minutes: Number(get('--minutes', argv.includes('--official') ? '90' : '8')),
    workers: Math.min(10, Math.max(1, Number(get('--workers', '8')))),
    seed: Number(get('--seed', '830000042')),
  };
}

function logLine(path: string, obj: unknown) {
  const line = typeof obj === 'string' ? obj : JSON.stringify(obj);
  console.log(line);
  appendFileSync(path, line + '\n');
}

function trainSeeds(base: number, n: number, gen: number): number[] {
  return Array.from({ length: n }, (_, i) => TRAIN0 + ((base + gen * 97 + i * 13) % 9000000));
}

function devSeeds(n: number): number[] {
  return Array.from({ length: n }, (_, i) => DEV0 + i);
}

function scoreDev(net: FastNet, n: number) {
  const ev = evalVsPractice(netPolicy(net), devSeeds(n));
  const matches = ev.wins + ev.draws + ev.losses;
  const points = ev.wins + 0.5 * ev.draws;
  const rate = matches ? points / matches : 0;
  return { ...ev, points, matches, rate };
}

async function main() {
  const args = parseArgs();
  const started = Date.now();
  const budgetMs = Math.min(args.minutes, args.official ? 90 : args.minutes) * 60_000;
  const deadline = started + budgetMs - 20_000;
  const outDir = join(here, args.official ? 'official' : 'trial-run');
  mkdirSync(outDir, { recursive: true });
  const logPath = join(outDir, 'train.log');
  writeFileSync(logPath, '');

  const rng = mulberry32(args.seed);
  const teacherParams = clipParams(JSON.parse(readFileSync(join(here, 'teacher-params.json'), 'utf8')) as Params);
  const teacher = policyFromParams(teacherParams);

  logLine(logPath, {
    event: 'start',
    official: args.official,
    minutes: args.minutes,
    workers: args.workers,
    seed: args.seed,
    sizes: SIZES,
    started: new Date(started).toISOString(),
  });

  const net = new FastNet(SIZES);
  net.randomize(rng);
  logLine(logPath, { event: 'random-init', params: net.paramCount() });

  const imitateUntil = Math.min(deadline, started + (args.official ? 16 : 3) * 60_000);
  const collectSeeds = trainSeeds(1000, args.official ? 22 : 6, 0);
  let data = collectTeacherData(teacher, collectSeeds, practiceOpponents(), 2);
  logLine(logPath, { event: 'teacher-data', samples: data.length, ms: Date.now() - started });

  const selectSeeds = args.official ? 16 : 8;
  let bestDev = { points: -1, rate: -1, net: net.clone(), report: scoreDev(net, 4) };
  for (let round = 0; round < (args.official ? 8 : 2); round++) {
    if (Date.now() > imitateUntil) break;
    const epochs = round === 0 ? (args.official ? 12 : 4) : (args.official ? 6 : 2);
    const lr = round < 2 ? 0.0014 : 0.0006;
    const loss = trainSupervised(net, data, { epochs, batch: 64, lr, rng });
    const report = scoreDev(net, selectSeeds);
    if (report.rate > bestDev.rate || (report.rate === bestDev.rate && report.wins > bestDev.report.wins)) {
      bestDev = { points: report.points, rate: report.rate, net: net.clone(), report };
    }
    logLine(logPath, {
      event: 'imitate',
      round,
      loss,
      wins: report.wins,
      draws: report.draws,
      losses: report.losses,
      points: report.points,
      byBot: report.byBot,
      ms: Date.now() - started,
    });
    const daggerSeeds = trainSeeds(4000, args.official ? 8 : 3, round + 1);
    data = data.concat(collectDagger(net, teacher, daggerSeeds, practiceOpponents(), 2));
    if (data.length > 90000) data = data.slice(data.length - 90000);
  }

  net.copyFrom(bestDev.net);
  writeFileSync(join(outDir, 'after-imitation.json'), JSON.stringify(net.toJSON()));

  const pool = new EvalPool(args.workers, new URL('./worker.ts', import.meta.url));
  const hof: Network[] = [net.toJSON()];
  let champion = net.clone();
  let sigma = 0.028;
  let gen = 0;
  const pop = args.official ? 20 : 8;

  try {
    while (Date.now() < deadline - 45_000) {
      gen++;
      const practiceSeeds = trainSeeds(8000, args.official ? 5 : 3, gen);
      const hofSeeds = trainSeeds(12000, args.official ? 3 : 2, gen);
      const hofSample = hof.slice(-3);
      const candidates: FastNet[] = [champion.clone()];
      for (let i = 1; i < pop; i++) {
        const src = i % 5 === 0 && hof.length > 1 ? FastNet.fromJSON(hof[hof.length - 1 - (i % Math.min(3, hof.length))]) : champion;
        candidates.push(mutateNet(src, rng, sigma * (i % 4 === 0 ? 1.8 : 1), i % 3 === 0 ? 0.35 : 1));
      }
      const jobs: EvalJob[] = candidates.map(c => ({
        net: c.toJSON(),
        practiceSeeds,
        hofSeeds,
        hof: hofSample,
        practiceWeight: 1,
        hofWeight: gen > 12 ? 1.45 : gen > 4 ? 1.1 : 0.65,
      }));
      const results = await pool.map(jobs);
      let bestI = 0;
      for (let i = 1; i < results.length; i++) if (results[i].fitness > results[bestI].fitness) bestI = i;
      const improved = results[bestI].fitness >= results[0].fitness;
      if (improved) champion = candidates[bestI].clone();
      sigma = improved ? Math.min(0.04, sigma * 1.025) : Math.max(0.008, sigma * 0.94);

      const ranked = results
        .map((r, i) => ({ r, i }))
        .sort((a, b) => b.r.fitness - a.r.fitness)
        .slice(0, 3);
      let devReport = scoreDev(champion, selectSeeds);
      for (const item of ranked) {
        const report = scoreDev(candidates[item.i], selectSeeds);
        if (report.rate > devReport.rate || (report.rate === devReport.rate && report.wins > devReport.wins)) {
          champion = candidates[item.i].clone();
          devReport = report;
        }
      }
      if (devReport.rate > bestDev.rate || (devReport.rate === bestDev.rate && (devReport.wins > bestDev.report.wins || devReport.losses < bestDev.report.losses))) {
        bestDev = { points: devReport.points, rate: devReport.rate, net: champion.clone(), report: devReport };
        writeFileSync(join(outDir, 'best.json'), JSON.stringify(champion.toJSON()));
      } else if (devReport.byBot.Dummy.l > 0 || devReport.rate + 0.02 < bestDev.rate) {
        champion = bestDev.net.clone();
      }
      if (gen % 2 === 0) {
        hof.push(bestDev.net.toJSON());
        if (hof.length > 8) hof.shift();
      }

      logLine(logPath, {
        event: 'gen',
        gen,
        sigma,
        bestFit: results[bestI].fitness,
        champFit: results[0].fitness,
        wins: results[bestI].wins,
        draws: results[bestI].draws,
        losses: results[bestI].losses,
        dev: { points: devReport.points, wins: devReport.wins, draws: devReport.draws, losses: devReport.losses, byBot: devReport.byBot },
        bestDev: bestDev.rate,
        ms: Date.now() - started,
      });
    }
  } finally {
    await pool.close();
  }

  const finalDev = scoreDev(bestDev.net, args.official ? 40 : 10);
  const frozen = bestDev.net.toJSON();
  networkPolicy(frozen);
  writeFileSync(join(outDir, 'bot.json'), JSON.stringify(frozen));
  if (args.official) writeFileSync(join(here, 'bot.json'), JSON.stringify(frozen));
  const elapsedMin = (Date.now() - started) / 60000;
  logLine(logPath, {
    event: 'done',
    gens: gen,
    elapsedMin,
    finalDev: { points: finalDev.points, wins: finalDev.wins, draws: finalDev.draws, losses: finalDev.losses, byBot: finalDev.byBot },
    bestDevRate: bestDev.rate,
  });
  writeFileSync(join(outDir, 'summary.json'), JSON.stringify({
    elapsedMin,
    gens: gen,
    sizes: SIZES,
    workers: args.workers,
    official: args.official,
    finalDev,
  }, null, 2));
}

main().catch(err => {
  console.error(err);
  process.exit(1);
});
