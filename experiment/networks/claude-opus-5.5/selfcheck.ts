// Self-check with the OFFICIAL arena code only: loads bot.json through networkPolicy and plays
// the 500 final seeds from both sides against each practice bot using src/simulation.ts.
// Usage: npx tsx competitors/claude-opus-5.5/selfcheck.ts [path/to/bot.json] [--range final|dev]
import { readFileSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { Simulation, POLICIES, networkPolicy } from '../../src/simulation.ts';

const DIR = new URL('.', import.meta.url).pathname;
const argv = process.argv.slice(2);
const botPath = argv.find(a => a.endsWith('.json')) ?? DIR + 'bot.json';
const range = argv.includes('dev') ? 'dev' : 'final';
const reservation = JSON.parse(readFileSync(DIR + '../../reservation.json', 'utf8'));
const [lo, hi] = range === 'final' ? reservation.final : [reservation.development[0] + 5000000, reservation.development[0] + 5000499];
const text = readFileSync(botPath, 'utf8');
const sha = createHash('sha256').update(text).digest('hex');
const bot = JSON.parse(text);
networkPolicy(bot); // validates
console.log(`bot ${botPath}\nsha256 ${sha}\nseeds ${lo}..${hi} (${range}), both sides`);
const out: Record<string, any> = {};
for (const name of Object.keys(POLICIES)) {
  let w = 0, d = 0, l = 0; const t0 = Date.now();
  for (let seed = lo; seed <= hi; seed++) for (const side of [0, 1]) {
    const me = networkPolicy(bot), opp = POLICIES[name]; // fresh policy per match
    const sim = new Simulation(seed, 2); const pols = side === 0 ? [me, opp] : [opp, me];
    while (!sim.done) sim.step(pols);
    if (sim.winner === side) w++; else if (sim.winner === null) d++; else l++;
  }
  const n = w + d + l, score = (w + 0.5 * d) / n;
  out[name] = { wins: w, draws: d, losses: l, matches: n, score };
  console.log(`${name.padEnd(9)} W ${w} D ${d} L ${l}  score ${(100 * score).toFixed(1)}%  (${((Date.now() - t0) / 1000).toFixed(1)}s)`);
}
if (range === 'final') writeFileSync(DIR + 'selfcheck.json', JSON.stringify({ sha256: sha, seeds: [lo, hi], sides: 'both', results: out }, null, 1));
