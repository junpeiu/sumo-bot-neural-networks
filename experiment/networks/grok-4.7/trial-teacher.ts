import { POLICIES } from '../../src/simulation.ts';
import { evalVsPractice, playMatch } from './match.ts';
import { teacherPolicy } from './teacher.ts';

const seeds = Array.from({ length: 50 }, (_, i) => 2530000000 + i);
const teacher = evalVsPractice(teacherPolicy, seeds);
console.log(JSON.stringify(teacher, null, 2));

for (const name of ['Dummy', 'Charger', 'Circler', 'Guardian'] as const) {
  let w = 0, d = 0, l = 0, tw = 0;
  for (let i = 0; i < 25; i++) {
    const seed = 2530000200 + i;
    const a = playMatch(teacherPolicy, POLICIES[name], seed);
    const b = playMatch(POLICIES[name], teacherPolicy, seed);
    if (a.winner === 0) w++; else if (a.winner === 1) l++; else d++;
    if (b.winner === 1) w++; else if (b.winner === 0) l++; else d++;
    tw += a.ticks + b.ticks;
  }
  console.log(name, { w, d, l, avgSec: (tw / 50 / 60).toFixed(2) });
}

console.log('practice baselines');
for (const a of ['Charger', 'Circler', 'Guardian'] as const) {
  for (const b of ['Charger', 'Circler', 'Guardian'] as const) {
    if (a >= b) continue;
    let w = 0, d = 0, l = 0;
    for (let i = 0; i < 20; i++) {
      const seed = 2530000300 + i;
      const r0 = playMatch(POLICIES[a], POLICIES[b], seed);
      const r1 = playMatch(POLICIES[b], POLICIES[a], seed);
      if (r0.winner === 0) w++; else if (r0.winner === 1) l++; else d++;
      if (r1.winner === 1) w++; else if (r1.winner === 0) l++; else d++;
    }
    console.log(`${a} vs ${b}`, { w, d, l });
  }
}
