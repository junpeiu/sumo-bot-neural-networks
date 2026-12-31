import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { POLICIES, networkPolicy } from '../../src/simulation.ts';
import { playMatch } from './match.ts';

const here = dirname(fileURLToPath(import.meta.url));
const botPath = join(here, 'bot.json');
const raw = readFileSync(botPath);
const hash = createHash('sha256').update(raw).digest('hex');
const bot = networkPolicy(JSON.parse(raw.toString('utf8')));

const FINAL0 = 4191300000;
const FINAL1 = 4191300499;
if (FINAL1 - FINAL0 + 1 !== 500) throw Error('final range must contain 500 seeds');

const results: Record<string, { wins: number; draws: number; losses: number; points: number }> = {};
for (const name of ['Dummy', 'Charger', 'Circler', 'Guardian'] as const) {
  let wins = 0, draws = 0, losses = 0;
  for (let seed = FINAL0; seed <= FINAL1; seed++) {
    const a = playMatch(bot, POLICIES[name], seed);
    const b = playMatch(POLICIES[name], bot, seed);
    if (a.winner === 0) wins++; else if (a.winner === 1) losses++; else draws++;
    if (b.winner === 1) wins++; else if (b.winner === 0) losses++; else draws++;
  }
  results[name] = { wins, draws, losses, points: wins + 0.5 * draws };
  console.log(JSON.stringify({ name, ...results[name], matches: wins + draws + losses }));
}

const summary = { hash, results, seeds: [FINAL0, FINAL1], sides: 'both' };
writeFileSync(join(here, 'selfcheck.json'), JSON.stringify(summary, null, 2));
writeFileSync(join(here, 'bot.sha256'), hash + '\n');
console.log(JSON.stringify(summary, null, 2));
