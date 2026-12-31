/**
 * Self-check with the OFFICIAL arena code: loads bot.json through networkPolicy and plays every seed from both
 * sides against each of the four POLICIES bots.
 *   npx tsx competitors/claude-sonnet-5.5/selfcheck.ts --range final          (after bot.json is frozen)
 *   npx tsx competitors/claude-sonnet-5.5/selfcheck.ts --range development --n 20   (dry run on dev seeds)
 */
import { readFileSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { Simulation, POLICIES, networkPolicy, type Policy } from '../../src/simulation.ts';

const arg = (k: string, d: string) => { const i = process.argv.indexOf('--' + k); return i >= 0 ? process.argv[i + 1] : d; };
const dir = new URL('.', import.meta.url).pathname;
const botPath = arg('bot', dir + 'bot.json');
const rangeName = arg('range', 'development') as 'final' | 'development';
const reservation = JSON.parse(readFileSync(new URL('../../reservation.json', import.meta.url), 'utf8'));
const [lo, hi] = reservation[rangeName] as [number, number];
const n = Math.min(+arg('n', String(hi - lo + 1)), hi - lo + 1);
const raw = readFileSync(botPath, 'utf8');
const sha = createHash('sha256').update(raw).digest('hex');
const mine: Policy = networkPolicy(JSON.parse(raw));

function play(a: Policy, b: Policy, seed: number): number {
  const sim = new Simulation(seed, 2);
  while (!sim.done) sim.step([a, b]);
  return sim.winner === null ? -1 : sim.winner;
}
const result: Record<string, { wins: number; draws: number; losses: number; matches: number; asFirst: string; asSecond: string }> = {};
let W = 0, D = 0, L = 0;
for (const name of ['Dummy', 'Charger', 'Circler', 'Guardian']) {
  const opp = POLICIES[name];
  let w = 0, d = 0, l = 0, w1 = 0, d1 = 0, l1 = 0, w2 = 0, d2 = 0, l2 = 0;
  for (let i = 0; i < n; i++) {
    const seed = lo + i;
    const a = play(mine, opp, seed); // bot is id 0
    if (a === -1) { d++; d1++; } else if (a === 0) { w++; w1++; } else { l++; l1++; }
    const b = play(opp, mine, seed); // bot is id 1
    if (b === -1) { d++; d2++; } else if (b === 1) { w++; w2++; } else { l++; l2++; }
  }
  result[name] = { wins: w, draws: d, losses: l, matches: 2 * n, asFirst: `${w1}/${d1}/${l1}`, asSecond: `${w2}/${d2}/${l2}` };
  W += w; D += d; L += l;
  console.log(`${name.padEnd(9)} W/D/L ${w}/${d}/${l} of ${2 * n}  (as id0 ${w1}/${d1}/${l1}, as id1 ${w2}/${d2}/${l2})  points ${(w + d / 2)}/${2 * n}`);
}
console.log(`TOTAL    W/D/L ${W}/${D}/${L} of ${8 * n}  points ${W + D / 2}/${8 * n}`);
console.log(`bot.json sha256 ${sha}  range ${rangeName} [${lo}, ${lo + n - 1}]`);
if (rangeName === 'final') writeFileSync(dir + 'selfcheck.json', JSON.stringify({ sha256: sha, seeds: [lo, lo + n - 1], sidesPerSeed: 2, result, total: { wins: W, draws: D, losses: L } }, null, 1));
