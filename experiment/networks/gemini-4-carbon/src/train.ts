import { createHash } from 'node:crypto';
import { appendFileSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { EOL } from 'node:os';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { networkPolicy } from '../../../src/simulation.ts';
import { FastMLP } from './mlp.ts';
import { evaluateAgainstPracticePolicies } from './eval.ts';
import { getDevSeeds } from './seeds.ts';
import { WorkerPool } from './worker_pool.ts';
import { PpoLeagueTrainer, type EliteCandidate, type HofSnapshot } from './ppo_league.ts';
import { SnesLeagueTrainer } from './snes_league.ts';
import { EvoRacingTrainer } from './evo_racing.ts';
import { selectAndPolishChampion } from './es_polish.ts';

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = resolve(__dirname, '..');

interface CliOptions {
  official: boolean;
  algo: 'racing' | 'snes' | 'ppo';
  totalMinutes: number;
  phase1Fraction: number;
  workers: number;
  seed: number;
  arch: number[];
  lr: number;
  stage1Pop: number;
  outBotPath: string;
  logPath: string;
}

function parseArgs(argv: string[]): CliOptions {
  let official = false;
  let algo: 'racing' | 'snes' | 'ppo' = 'racing';
  let totalMinutes = 3.5;
  let phase1Fraction = 0.84;
  let workers = 10;
  let seed = 790000777;
  let arch = [64, 48, 32];
  let lr = 0.055;
  let stage1Pop = 80;
  let outBotPath = resolve(ROOT_DIR, 'trials/trial_bot.json');
  let logPath = resolve(ROOT_DIR, 'trials/trial.log');

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === '--official') {
      official = true;
      totalMinutes = 86.5; // Hard self-stop 3.5 minutes inside the 90-minute wall-clock limit
      outBotPath = resolve(ROOT_DIR, 'bot.json');
      logPath = resolve(ROOT_DIR, 'logs/official_run.log');
    } else if (arg === '--algo') {
      const v = argv[++i];
      if (v !== 'racing' && v !== 'snes' && v !== 'ppo') throw new Error(`Unknown algo ${v}`);
      algo = v;
    } else if (arg === '--minutes') {
      totalMinutes = Number(argv[++i]);
    } else if (arg === '--phase1-fraction') {
      phase1Fraction = Number(argv[++i]);
    } else if (arg === '--workers') {
      workers = Number(argv[++i]);
    } else if (arg === '--seed') {
      seed = Number(argv[++i]);
    } else if (arg === '--arch') {
      arch = argv[++i].split(',').map(Number);
    } else if (arg === '--lr') {
      lr = Number(argv[++i]);
    } else if (arg === '--pop') {
      stage1Pop = Number(argv[++i]);
    } else if (arg === '--out') {
      outBotPath = resolve(ROOT_DIR, argv[++i]);
    } else if (arg === '--log') {
      logPath = resolve(ROOT_DIR, argv[++i]);
    }
  }

  if (workers < 1 || workers > 10) throw new Error(`Workers must be 1..10, got ${workers}`);
  if (official && totalMinutes > 89.0) throw new Error('Official run must self-stop inside 90 minutes');

  return {
    official,
    algo,
    totalMinutes,
    phase1Fraction,
    workers,
    seed,
    arch,
    lr,
    stage1Pop,
    outBotPath,
    logPath,
  };
}

async function main() {
  const wallStartMs = Date.now();
  const perfStartMs = performance.now();
  const opts = parseArgs(process.argv.slice(2));

  mkdirSync(dirname(opts.outBotPath), { recursive: true });
  mkdirSync(dirname(opts.logPath), { recursive: true });
  writeFileSync(opts.logPath, '');

  const log = (msg: string) => {
    const ts = new Date().toISOString();
    const line = `[${ts}] ${msg}`;
    console.log(line);
    appendFileSync(opts.logPath, line + EOL);
  };

  log(`====================================================================`);
  log(`Starting ${opts.official ? 'OFFICIAL' : 'TRIAL'} Sumo Training Run (${opts.algo.toUpperCase()}, fresh random weights)`);
  log(`Seed=${opts.seed} | Arch=15-${opts.arch.join('-')}-2 | Workers=${opts.workers} | Budget=${opts.totalMinutes.toFixed(2)} min`);
  log(`====================================================================`);

  const pool = new WorkerPool(opts.workers);
  try {
    const phase1Minutes = opts.totalMinutes * opts.phase1Fraction;
    let actorSizes: number[];
    let elites: EliteCandidate[];
    let hof: HofSnapshot[];
    let currentAgents: { tag: string; params: Float64Array }[];
    let phase1SummaryLine = '';

    if (opts.algo === 'racing') {
      const trainer = new EvoRacingTrainer(
        {
          seed: opts.seed,
          actorHidden: opts.arch,
          stage1Pop: opts.stage1Pop,
          stage2Finalists: opts.workers,
          endgameProb: 0.20,
          evalEveryGens: 25,
          hofEveryGens: 12,
          maxHofSize: 120,
          maxWallMinutes: phase1Minutes,
          onLog: log,
        },
        pool,
      );
      await trainer.train();
      actorSizes = trainer.actorSizes;
      elites = trainer.elites;
      hof = trainer.hof;
      currentAgents = trainer.getCurrentFullCandidates();
      phase1SummaryLine = `2-Stage Racing Co-Evolution: ${trainer.gen} generations (${opts.stage1Pop} screened -> ${opts.workers} deep-verified/gen, ${trainer.totalMatches.toLocaleString()} matches)`;
    } else if (opts.algo === 'snes') {
      const trainer = new SnesLeagueTrainer(
        {
          seed: opts.seed,
          actorHidden: opts.arch,
          popPairs: Math.floor(opts.stage1Pop / 2),
          lrMu: opts.lr,
          lrSigma: 0.08,
          endgameProb: 0.20,
          evalEveryGens: 25,
          hofEveryGens: 12,
          maxHofSize: 90,
          maxWallMinutes: phase1Minutes,
          onLog: log,
        },
        pool,
      );
      await trainer.train();
      actorSizes = trainer.actorSizes;
      elites = trainer.elites;
      hof = trainer.hof;
      currentAgents = trainer.getCurrentFullCandidates();
      phase1SummaryLine = `SNES + Neuro-Genetic League: ${trainer.gen} generations (${trainer.totalMatches.toLocaleString()} matches)`;
    } else {
      const trainer = new PpoLeagueTrainer(
        {
          seed: opts.seed,
          actorHidden: opts.arch,
          criticHidden: [96, 96],
          actorLr: opts.lr,
          criticLr: 1.0e-3,
          gamma: 0.995,
          gaeLambda: 0.95,
          clipEps: 0.2,
          vfCoef: 0.5,
          entCoefStart: 0.01,
          entCoefEnd: 0.0005,
          targetKl: 0.03,
          apexEpochs: 4,
          specialistEpochs: 3,
          numMinibatches: 6,
          apexMatchesPerIter: 22,
          specialistMatchesPerIter: 6,
          endgameCurriculumProb: 0.18,
          hofSnapshotInterval: 15,
          evalInterval: 35,
          maxHofSize: 80,
          maxWallMinutes: phase1Minutes,
          onLog: log,
        },
        pool,
      );
      await trainer.train();
      actorSizes = trainer.actorSizes;
      elites = trainer.elites;
      hof = trainer.hof;
      currentAgents = trainer.agents.map((a) => ({
        tag: `final_${a.name}_it${trainer.iter}`,
        params: a.actor.getParams(),
      }));
      phase1SummaryLine = `PPO League: ${trainer.iter} iterations (${trainer.totalMatches.toLocaleString()} matches)`;
    }

    const elapsedAfterPhase1Min = (performance.now() - perfStartMs) / 60000;
    const remainingForPolishMin = Math.max(0.15, opts.totalMinutes - elapsedAfterPhase1Min - 0.15);

    log(`--------------------------------------------------------------------`);
    log(`Phase 1 Complete in ${elapsedAfterPhase1Min.toFixed(2)}m: ${phase1SummaryLine}`);
    log(`Starting Phase 2 Gauntlet Selection + Surgical Tournament Polish (${remainingForPolishMin.toFixed(2)}m budget)...`);
    log(`--------------------------------------------------------------------`);

    const champ = await selectAndPolishChampion(
      {
        seed: (opts.seed + 99991) >>> 0,
        actorSizes,
        maxWallMinutes: remainingForPolishMin,
        popSize: 50,
        onLog: log,
      },
      pool,
      elites,
      hof,
      currentAgents,
    );

    const finalMlp = new FastMLP(actorSizes, true);
    finalMlp.setParams(champ.bestParams);
    const botJsonObj = finalMlp.toNetworkJson();
    const botJsonString = JSON.stringify(botJsonObj);
    writeFileSync(opts.outBotPath, botJsonString + EOL);

    const rawBytes = readFileSync(opts.outBotPath);
    const sha256 = createHash('sha256').update(rawBytes).digest('hex');
    const loadedPolicy = networkPolicy(JSON.parse(rawBytes.toString('utf8')));

    // Verify official networkPolicy loader directly, then evaluate full 300-seed DEV holdout across all 10 workers
    evaluateAgainstPracticePolicies(loadedPolicy, getDevSeeds(5, 9900));
    const devHoldoutSeeds = getDevSeeds(300, 10000);
    const policyNames = ['Dummy', 'Charger', 'Circler', 'Guardian'];
    const holdoutTasks = policyNames.flatMap((pol) =>
      Array.from({ length: 6 }, (_, c) => ({
        candidateIdx: 0,
        opponentKind: 'policy' as const,
        opponentId: pol,
        seeds: devHoldoutSeeds.slice(c * 50, (c + 1) * 50),
      })),
    );
    const holdoutRaw = await pool.evalMatchesParallel(actorSizes, [champ.bestParams], holdoutTasks);
    const byOpponent = policyNames.map((pol) => {
      const m = holdoutRaw.filter((r) => r.opponentId === `policy:${pol}`);
      const games = m.reduce((s, r) => s + r.games, 0);
      const wins = m.reduce((s, r) => s + r.wins, 0);
      const draws = m.reduce((s, r) => s + r.draws, 0);
      const losses = m.reduce((s, r) => s + r.losses, 0);
      const points = m.reduce((s, r) => s + r.points, 0);
      const ticks = m.reduce((s, r) => s + r.totalTicks, 0);
      return {
        opponent: pol,
        games,
        wins,
        draws,
        losses,
        points,
        scoreRate: points / games,
        avgSeconds: ticks / games / 60,
      };
    });
    const totalGames = byOpponent.reduce((s, r) => s + r.games, 0);
    const totalPoints = byOpponent.reduce((s, r) => s + r.points, 0);

    const totalWallMinutes = (Date.now() - wallStartMs) / 60000;
    log(`====================================================================`);
    log(`Selected Champion: ${champ.bestTag}`);
    log(
      `Gauntlet Dev Combined=${(100 * champ.devCombinedScore).toFixed(2)}% | Phase 2 Polish Gens=${champ.esGenerations} (${champ.esMatches.toLocaleString()} polish games)`,
    );
    log(`Dev Holdout (300 seeds x 2 sides = 600 games/bot, 2400 total):`);
    for (const r of byOpponent) {
      log(
        `  vs ${r.opponent.padEnd(8)}: ${r.points.toFixed(1)}/${r.games} (${(100 * r.scoreRate).toFixed(2)}%) [W:${r.wins} D:${r.draws} L:${r.losses}, avg=${r.avgSeconds.toFixed(1)}s]`,
      );
    }
    log(`  OVERALL DEV PRACTICE: ${totalPoints.toFixed(1)}/${totalGames} (${((100 * totalPoints) / totalGames).toFixed(2)}%)`);
    log(`Saved bot to ${opts.outBotPath}`);
    log(`SHA-256: ${sha256}`);
    log(`Total wall-clock training time: ${totalWallMinutes.toFixed(2)} minutes`);
    log(`====================================================================`);

    if (opts.official) {
      writeFileSync(resolve(ROOT_DIR, 'bot.sha256'), `${sha256}  bot.json` + EOL);
      const methodObj = {
        summary:
          'Evolved from random weights using a 4-island 2-stage racing neuro-genetic co-evolutionary league with coupled hidden-neuron mutations, heavy-tailed Cauchy jumps, neuron-wise cross-island crossover, and directional momentum extrapolation. Four distinct islands (Apex generalist, Vanguard flank/knockout specialist, Matador counter-puncher, and Sentinel shrink-ring specialist) co-evolved against the four practice policies and a mirrored Prioritized Fictitious Self-Play Hall-of-Fame archive, followed by surgical elitist tournament polish.',
        details: [
          {
            label: 'Algorithm',
            value:
              'Two-stage Successive-Halving Racing Neuro-Genetic League (coupled hidden-neuron reflex mutation + Cauchy jumps + neuron crossover + directional line-search) -> Surgical Elitist Tournament Polish',
          },
          {
            label: 'Candidates per generation',
            value: `${opts.stage1Pop} candidates screened -> ${opts.workers} finalists deep-verified/gen in Phase 1 (${phase1SummaryLine}); 50 surgical candidates/gen in Phase 2 (${champ.esGenerations} generations)`,
          },
          {
            label: 'Trained against',
            value:
              'The 4 POLICIES bots (PFSP-weighted), 4 live co-evolving neural islands (plus their exact bilateral mirror twins), and a PFSP Hall-of-Fame archive of up to 120 historical own-network snapshots',
          },
          {
            label: 'What it is rewarded for',
            value:
              'Minimax-robust match score (72% weighted mean + 28% worst-quartile opponent CVaR floor) combining fast knockouts (+100 + speed bonus), post-spawn radial ring dominance, and flanking contact momentum',
          },
          {
            label: 'Self-play',
            value:
              '4-island adversarial co-evolution + bilateral mirror twin archiving + Prioritized Fictitious Self-Play (quadratic weighting toward hardest opponents) + 20% shrinking-ring endgame curriculum',
          },
          {
            label: 'How the final network was picked',
            value:
              'Highest minimax-balanced composite score (50% head-to-head neural gauntlet + 30% practice policies + 20% worst-quartile opponent floor) on held-out development seeds with strict elitist gating',
          },
          {
            label: 'Workers',
            value: `${opts.workers} Node worker_threads`,
          },
        ],
        network: actorSizes.join('-'),
        trainingMinutes: Number(totalWallMinutes.toFixed(1)),
      };
      writeFileSync(resolve(ROOT_DIR, 'method.json'), JSON.stringify(methodObj, null, 2) + EOL);
    }
  } finally {
    await pool.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
