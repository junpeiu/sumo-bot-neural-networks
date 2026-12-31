import { createHash } from 'node:crypto';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { readFileSync, appendFileSync, writeFileSync } from 'node:fs';
import { POLICIES, Simulation, networkPolicy, type Policy } from '../../src/simulation.ts';

const OUT = dirname(fileURLToPath(import.meta.url));
const args = process.argv.slice(2);
function arg(name: string): number {
  const i = args.indexOf(name);
  if (i < 0 || !Number.isFinite(Number(args[i + 1]))) throw new Error(`Pass ${name} <number>`);
  return Number(args[i + 1]);
}
const startSeed = arg('--start');
const count = arg('--count');
const reservation = JSON.parse(readFileSync(join(OUT, '../../reservation.json'), 'utf8')) as { final: [number, number]; doNotUse: [number, number] };
const [finalStart, finalEnd] = reservation.final;
if (startSeed !== finalStart || count !== finalEnd - finalStart + 1 || count !== 500) {
  throw new Error('Self-check must use exactly the reserved 500 final seeds.');
}
const botPath = join(OUT, 'bot.json');
const hashPath = join(OUT, 'bot.sha256');
const bytes = readFileSync(botPath);
const frozenHash = readFileSync(hashPath, 'utf8').trim().split(/\s+/)[0];
const actualHash = createHash('sha256').update(bytes).digest('hex');
if (actualHash !== frozenHash) throw new Error('bot.json does not match its recorded frozen SHA-256.');
const own = networkPolicy(JSON.parse(bytes.toString('utf8')));
const names = Object.keys(POLICIES);
const tallies: Record<string, { wins: number; draws: number; losses: number }> = Object.fromEntries(names.map((name) => [name, { wins: 0, draws: 0, losses: 0 }]));
const logPath = join(OUT, 'selfcheck-results.jsonl');
writeFileSync(logPath, '');

function outcome(seed: number, opponent: Policy, ownSeat: 0 | 1): 'W' | 'D' | 'L' {
  const sim = new Simulation(seed, 2);
  const policies = ownSeat === 0 ? [own, opponent] : [opponent, own];
  while (!sim.done) sim.step(policies);
  if (sim.winner === ownSeat) return 'W';
  if (sim.winner === null) return 'D';
  return 'L';
}

for (let seed = startSeed; seed < startSeed + count; seed++) {
  for (const name of names) {
    const opponent = POLICIES[name];
    for (const seat of [0, 1] as const) {
      const result = outcome(seed, opponent, seat);
      const tally = tallies[name];
      if (result === 'W') tally.wins++;
      else if (result === 'D') tally.draws++;
      else tally.losses++;
      appendFileSync(logPath, `${JSON.stringify({ seed, opponent: name, ownSeat: seat, result })}\n`);
    }
  }
  if ((seed - startSeed + 1) % 100 === 0) console.log(`checked ${seed - startSeed + 1}/${count} seeds`);
}

const result = Object.fromEntries(names.map((name) => {
  const { wins, draws, losses } = tallies[name];
  return [name, { wins, draws, losses, points: wins + 0.5 * draws, score: (wins + 0.5 * draws) / (2 * count) }];
}));
const afterHash = createHash('sha256').update(readFileSync(botPath)).digest('hex');
if (afterHash !== frozenHash) throw new Error('The frozen bot changed during self-check.');
writeFileSync(join(OUT, 'selfcheck-summary.json'), `${JSON.stringify({ botSha256: frozenHash, seedStart: startSeed, seedCount: count, results: result }, null, 2)}\n`);
console.log(JSON.stringify({ botSha256: frozenHash, seedStart: startSeed, seedCount: count, results: result }, null, 2));
