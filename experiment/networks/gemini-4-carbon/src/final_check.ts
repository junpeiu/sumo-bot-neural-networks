import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
import { EOL } from 'node:os';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { POLICIES, networkPolicy } from '../../../src/simulation.ts';
import { getFinalSeeds } from './seeds.ts';
import { WorkerPool } from './worker_pool.ts';
import { FastMLP } from './mlp.ts';
import type { EvalTaskSpec } from './protocol.ts';

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = resolve(__dirname, '..');
const BOT_PATH = resolve(ROOT_DIR, 'bot.json');
const HASH_PATH = resolve(ROOT_DIR, 'bot.sha256');
const OUT_REPORT_JSON = resolve(ROOT_DIR, 'logs/final_self_check.json');

/**
 * Rule 7 Final Self-Check:
 * ONLY run AFTER `bot.json` is frozen and its SHA-256 recorded.
 * Plays all 500 final seeds (4190900000..4190900499) from both sides against each of the 4 POLICIES.
 */
async function main() {
  const rawBefore = readFileSync(BOT_PATH);
  const shaBefore = createHash('sha256').update(rawBefore).digest('hex');
  const recordedHashLine = readFileSync(HASH_PATH, 'utf8').trim().split(/\s+/)[0];

  if (shaBefore !== recordedHashLine) {
    throw new Error(`Frozen hash mismatch! bot.json=${shaBefore} vs bot.sha256=${recordedHashLine}`);
  }

  // Validate official arena networkPolicy loader directly
  const parsed = JSON.parse(rawBefore.toString('utf8'));
  if ('memory' in parsed || 'recovery' in parsed || 'opening_selector' in parsed) {
    throw new Error('bot.json must be a plain dense network without memory, recovery, or opening_selector');
  }
  const officialPolicy = networkPolicy(parsed);
  // Smoke-test 1 call to officialPolicy
  const testOut = officialPolicy(new Array(15).fill(0));
  if (testOut.length !== 2 || !testOut.every(Number.isFinite)) {
    throw new Error('Invalid output from networkPolicy(bot.json)');
  }

  const mlp = FastMLP.fromNetworkJson(parsed);
  const finalSeeds = getFinalSeeds();
  if (finalSeeds.length !== 500) {
    throw new Error(`Expected 500 final seeds, got ${finalSeeds.length}`);
  }

  console.log(`Running Final Self-Check on frozen bot.json (SHA-256: ${shaBefore})`);
  console.log(`Seeds: ${finalSeeds[0]}..${finalSeeds[finalSeeds.length - 1]} (${finalSeeds.length} seeds x 2 sides = 1000 games/opponent)`);

  const pool = new WorkerPool(10);
  try {
    const policyNames = Object.keys(POLICIES);
    const tasks: EvalTaskSpec[] = [];
    // Chunk 500 seeds into 10 chunks of 50 seeds per policy so all 10 workers share load evenly
    for (const pol of policyNames) {
      for (let c = 0; c < 10; c++) {
        tasks.push({
          candidateIdx: 0,
          opponentKind: 'policy',
          opponentId: pol,
          seeds: finalSeeds.slice(c * 50, (c + 1) * 50),
        });
      }
    }

    const rawResults = await pool.evalMatchesParallel([...mlp.sizes], [mlp.getParams()], tasks);

    const summaryByOpponent = policyNames.map((pol) => {
      const matching = rawResults.filter((r) => r.opponentId === `policy:${pol}`);
      const games = matching.reduce((s, r) => s + r.games, 0);
      const wins = matching.reduce((s, r) => s + r.wins, 0);
      const draws = matching.reduce((s, r) => s + r.draws, 0);
      const losses = matching.reduce((s, r) => s + r.losses, 0);
      const points = matching.reduce((s, r) => s + r.points, 0);
      const totalTicks = matching.reduce((s, r) => s + r.totalTicks, 0);
      return {
        opponent: pol,
        games,
        wins,
        draws,
        losses,
        points,
        winRate: wins / games,
        scoreRate: points / games,
        avgSeconds: Number((totalTicks / games / 60).toFixed(2)),
      };
    });

    const totalGames = summaryByOpponent.reduce((s, r) => s + r.games, 0);
    const totalWins = summaryByOpponent.reduce((s, r) => s + r.wins, 0);
    const totalDraws = summaryByOpponent.reduce((s, r) => s + r.draws, 0);
    const totalLosses = summaryByOpponent.reduce((s, r) => s + r.losses, 0);
    const totalPoints = summaryByOpponent.reduce((s, r) => s + r.points, 0);

    // Re-verify frozen bot.json was completely untouched
    const shaAfter = createHash('sha256').update(readFileSync(BOT_PATH)).digest('hex');
    if (shaAfter !== shaBefore) {
      throw new Error('CRITICAL: bot.json changed during final check!');
    }

    const report = {
      timestamp: new Date().toISOString(),
      sha256: shaBefore,
      architecture: mlp.sizes.join('-'),
      totalWeights: mlp.totalWeights,
      seedRange: [finalSeeds[0], finalSeeds[finalSeeds.length - 1]],
      byOpponent: summaryByOpponent,
      overall: {
        games: totalGames,
        wins: totalWins,
        draws: totalDraws,
        losses: totalLosses,
        points: totalPoints,
        scoreRate: totalPoints / totalGames,
      },
    };

    writeFileSync(OUT_REPORT_JSON, JSON.stringify(report, null, 2) + EOL);

    console.log(`--------------------------------------------------------------------`);
    for (const r of summaryByOpponent) {
      console.log(
        `vs ${r.opponent.padEnd(8)}: ${r.points.toFixed(1)} / ${r.games} (${(100 * r.scoreRate).toFixed(2)}%) | W:${r.wins} D:${r.draws} L:${r.losses} | avg=${r.avgSeconds}s`,
      );
    }
    console.log(
      `TOTAL        : ${totalPoints.toFixed(1)} / ${totalGames} (${((100 * totalPoints) / totalGames).toFixed(2)}%) | W:${totalWins} D:${totalDraws} L:${totalLosses}`,
    );
    console.log(`Verified frozen SHA-256 unchanged: ${shaAfter}`);
    console.log(`--------------------------------------------------------------------`);
  } finally {
    await pool.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
