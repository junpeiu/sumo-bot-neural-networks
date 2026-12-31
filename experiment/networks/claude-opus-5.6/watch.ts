/** Print one match second by second with the official arena. npx tsx watch.ts a.json b.json|Charger [seed] */
import { readFileSync } from 'node:fs'; import { Simulation, POLICIES, networkPolicy } from '../../src/simulation.ts';
const P = (s: string) => POLICIES[s] ?? networkPolicy(JSON.parse(readFileSync(s, 'utf8'))), [a, b, seed] = process.argv.slice(2);
const s = new Simulation(+(seed ?? 2541000000)), ps = [P(a), P(b)]; let contact = 0, n = 0;
while (!s.done) { s.step(ps); const [p, q] = s.bots; n++; if (Math.hypot(p.x - q.x, p.y - q.y) < .88) contact++;
  if (s.tick % 60 === 0 && (s.tick < 900 || s.tick % 300 === 0) || s.done) console.log(s.time.toFixed(1), 'R', s.radius.toFixed(2), ...s.bots.map(b => `(${b.x.toFixed(2)},${b.y.toFixed(2)}) v${Math.hypot(b.vx, b.vy).toFixed(1)} w${b.omega.toFixed(1)} a[${b.action.map(v => v.toFixed(2))}]`), 'gap', (Math.hypot(p.x - q.x, p.y - q.y) - .86).toFixed(2)); }
console.log('winner', s.winner, s.reason, 'contact', (contact / n * 100).toFixed(0) + '%');
