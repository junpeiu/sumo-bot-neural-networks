import { Simulation, POLICIES } from '../../src/simulation.ts';
import { teacherPolicy } from './teacher.ts';

function trace(oppName: keyof typeof POLICIES, seed: number, swap = false) {
  const sim = new Simulation(seed);
  const opp = POLICIES[oppName];
  const policies = swap ? [opp, teacherPolicy] : [teacherPolicy, opp];
  const me = swap ? 1 : 0;
  console.log('---', oppName, 'seed', seed, 'swap', swap);
  while (!sim.done) {
    if (sim.tick % 30 === 0) {
      const b = sim.bots[me], o = sim.bots[1 - me];
      const obs = sim.observe(me);
      const act = teacherPolicy(obs);
      console.log([
        sim.time.toFixed(2),
        'r=' + sim.radius.toFixed(2),
        'meD=' + Math.hypot(b.x, b.y).toFixed(2),
        'opD=' + Math.hypot(o.x, o.y).toFixed(2),
        'edge=' + obs[3].toFixed(3),
        'dist=' + obs[6].toFixed(3),
        'oCos=' + obs[8].toFixed(2),
        'oSin=' + obs[7].toFixed(2),
        'act=' + act.map(v => v.toFixed(2)).join(','),
      ].join(' '));
    }
    sim.step(policies);
  }
  console.log('result', { winner: sim.winner, reason: sim.reason, t: sim.time.toFixed(2), me });
}

trace('Charger', 2530000200, false);
trace('Charger', 2530000200, true);
trace('Guardian', 2530000200, false);
trace('Circler', 2530000200, false);
