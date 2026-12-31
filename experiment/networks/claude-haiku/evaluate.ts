// Scores a bot.json against the four POLICIES bots, from both seats, on a seed range.
// The bot is loaded through the arena's own networkPolicy, so validation is the arena's.
//
// Usage (from the project root):
//   node --import tsx competitors/claude-haiku/evaluate.ts --range development --count 200
//   node --import tsx competitors/claude-haiku/evaluate.ts --range final --count 500 --out competitors/claude-haiku/selfcheck.json
//
// The final range is refused unless bot.sha256 exists and matches the current bot.json.
import { createHash } from 'node:crypto';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { networkPolicy, POLICIES, type Policy } from '../../src/simulation.ts';
import { outcomeFor, playMatch } from './core.ts';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '..', '..');

function parseArgs(argv: string[]): Record<string, string> {
  const out: Record<string, string> = {};
  for (let i = 0; i < argv.length; i += 2) out[argv[i].replace(/^--/, '')] = argv[i + 1];
  return out;
}
const A = parseArgs(process.argv.slice(2));
const range = A.range ?? 'final';
const count = Number(A.count ?? 500);
const botPath = path.resolve(A.bot ?? path.join(here, 'bot.json'));
const outPath = path.resolve(A.out ?? path.join(here, range === 'final' ? 'selfcheck.json' : `eval-${range}.json`));

const reservation = JSON.parse(readFileSync(path.join(root, 'reservation.json'), 'utf8')) as Record<string, [number, number]>;
if (!['training', 'development', 'final'].includes(range)) throw Error('Only training, development or final ranges can be evaluated');
const [lo, hi] = reservation[range];

const raw = readFileSync(botPath, 'utf8');
const sha256 = createHash('sha256').update(raw).digest('hex');
if (range === 'final') {
  const hashFile = path.join(here, 'bot.sha256');
  if (!existsSync(hashFile) || readFileSync(hashFile, 'utf8').trim().split(/\s+/)[0] !== sha256)
    throw Error('Final range is only for the frozen bot: bot.sha256 is missing or does not match bot.json');
}

const bot: Policy = networkPolicy(JSON.parse(raw));
// Consecutive seeds from the start of the range. The final range is exactly 500 seeds long.
if (hi - lo + 1 < count) throw Error(`Range ${range} holds ${hi - lo + 1} seeds, fewer than --count ${count}`);
const seeds = Array.from({ length: count }, (_, i) => lo + i);

const opponents = Object.keys(POLICIES);
const table: Record<string, { games: number; wins: number; draws: number; losses: number; winRate: number; pointsPerGame: number }> = {};
let totalPoints = 0;
let totalGames = 0;
const t0 = Date.now();
for (const name of opponents) {
  let wins = 0;
  let draws = 0;
  let losses = 0;
  for (const s of seeds) {
    for (const seat of [0, 1] as const) {
      const r = seat === 0 ? playMatch(bot, POLICIES[name], s) : playMatch(POLICIES[name], bot, s);
      const oc = outcomeFor(r, seat);
      if (oc === 1) wins++;
      else if (oc === 0.5) draws++;
      else losses++;
    }
  }
  const games = wins + draws + losses;
  const points = wins + 0.5 * draws;
  totalPoints += points;
  totalGames += games;
  table[name] = { games, wins, draws, losses, winRate: wins / games, pointsPerGame: points / games };
  console.log(`${name.padEnd(9)} W/D/L ${wins}/${draws}/${losses}  points ${points}/${games}`);
}
const result = {
  botPath: path.relative(root, botPath),
  sha256,
  range,
  seedRange: [lo, lo + count - 1],
  seeds: count,
  seats: 'both',
  opponents: table,
  totalPoints,
  totalGames,
  pointsShare: totalPoints / totalGames,
  seconds: (Date.now() - t0) / 1000,
};
writeFileSync(outPath, JSON.stringify(result, null, 2));
console.log(`total points ${totalPoints}/${totalGames} (share ${(totalPoints / totalGames).toFixed(3)}) sha256 ${sha256}`);
console.log(`wrote ${path.relative(root, outPath)}`);
