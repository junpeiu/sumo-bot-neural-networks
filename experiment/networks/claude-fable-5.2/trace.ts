// Diagnostic: print a coarse trace of one official match (bot file vs a POLICIES bot).
import * as fs from 'node:fs';
import { Simulation, POLICIES, networkPolicy } from '../../src/simulation';
const [file, opp, seedArg] = process.argv.slice(2);
const bot = networkPolicy(JSON.parse(fs.readFileSync(file, 'utf8')));
const sim = new Simulation(+(seedArg ?? 2400009000), 2);
while (!sim.done) {
  if (sim.tick % 180 === 0) { const [a, b] = sim.bots; console.log(`t=${(sim.tick / 60).toFixed(0).padStart(2)} R=${sim.radius.toFixed(2)} me r=${Math.hypot(a.x, a.y).toFixed(2)} (${a.x.toFixed(2)},${a.y.toFixed(2)}) act=${a.action.map(v => v.toFixed(2))} | opp r=${Math.hypot(b.x, b.y).toFixed(2)} (${b.x.toFixed(2)},${b.y.toFixed(2)}) act=${b.action.map(v => v.toFixed(2))} gap=${Math.hypot(a.x - b.x, a.y - b.y).toFixed(2)}`); }
  sim.step([bot, POLICIES[opp]]);
}
console.log(`end tick=${sim.tick} winner=${sim.winner} ${sim.reason}`);
