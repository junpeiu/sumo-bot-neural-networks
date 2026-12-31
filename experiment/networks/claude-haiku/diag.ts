// Diagnostic: prints one match trace for a checkpoint against one POLICIES bot.
import { readFileSync } from 'node:fs';
import { RULES, Simulation, POLICIES } from '../../src/simulation.ts';
import { makePolicy } from './core.ts';

const [ckpt, oppName = 'Charger', seedArg = '730000001'] = process.argv.slice(2);
const c = JSON.parse(readFileSync(ckpt, 'utf8')) as { theta: number[]; sizes: number[]; gen: number };
const me = makePolicy(c.theta, c.sizes);
const opp = POLICIES[oppName];
const sim = new Simulation(Number(seedArg), 2);
let lastLog = -1;
const rows: string[] = [];
while (!sim.done) {
  sim.step([me, opp]);
  if (sim.tick % 120 === 0 && sim.tick !== lastLog) {
    lastLog = sim.tick;
    const [a, b] = sim.bots;
    rows.push(
      `t=${sim.time.toFixed(1).padStart(5)} r=${sim.radius.toFixed(2)} me(${a.x.toFixed(2)},${a.y.toFixed(2)}) |p|=${Math.hypot(a.x, a.y).toFixed(2)} act=[${a.action.map((v) => v.toFixed(2)).join(',')}] | opp |p|=${Math.hypot(b.x, b.y).toFixed(2)} act=[${b.action.map((v) => v.toFixed(2)).join(',')}]`,
    );
  }
}
console.log(rows.join('\n'));
console.log(`gen ${c.gen} vs ${oppName}: winner=${sim.winner} reason=${sim.reason} outAt=${sim.bots.map((b) => b.outAt)} duration=${RULES.duration}`);
