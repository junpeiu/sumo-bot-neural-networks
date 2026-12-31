// Head-to-head between two bot.json files with the official simulator (both sides, dev seeds).
// Usage: npx tsx competitors/claude-opus-5.5/h2h.ts a.json b.json [n]
import { readFileSync } from 'node:fs';
import { Simulation, networkPolicy } from '../../src/simulation.ts';
const [a, b, nS] = process.argv.slice(2); const n = Number(nS ?? 100);
const A = JSON.parse(readFileSync(a, 'utf8')), B = JSON.parse(readFileSync(b, 'utf8'));
let w = 0, d = 0, l = 0;
for (let k = 0; k < n; k++) for (const side of [0, 1]) {
  const sim = new Simulation(2416000000 + k, 2); const pa = networkPolicy(A), pb = networkPolicy(B);
  const pols = side === 0 ? [pa, pb] : [pb, pa]; while (!sim.done) sim.step(pols);
  if (sim.winner === side) w++; else if (sim.winner === null) d++; else l++;
}
console.log(`${a} vs ${b}: W ${w} D ${d} L ${l} score ${((w + d / 2) / (w + d + l)).toFixed(3)}`);
