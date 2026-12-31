import { readFileSync } from 'node:fs';
import { networkPolicy, POLICIES, Simulation } from '../../src/simulation.ts';
import { decode, fastPolicy, initial, Rng } from './network.ts';
import { randomConditional } from './conditional.ts';
import { randomEndgame } from './endgame.ts';
import { material, randomTactic } from './tactics.ts';
import { randomBurst } from './bursts.ts';
import { randomBlend, randomDense } from './composition.ts';
import { Pool, points, type Player, type Fixture } from './matches.ts';
import { styles, warmup } from './warmup.ts';

const ranges = JSON.parse(readFileSync(new URL('../../reservation.json', import.meta.url), 'utf8'));
const rng = new Rng(ranges.training[0] + 813);
let comparisons = 0;
const cases=[...[0,2,5,8].map(n=>initial(n,rng)), randomConditional(rng),
  material(randomTactic(rng)),material(randomBurst(rng)),randomEndgame(randomConditional(rng),rng),
  randomEndgame(initial(0,rng),rng),randomEndgame(initial(4,rng),rng),randomDense(rng),
  randomBlend(initial(0,rng),initial(0,rng),rng),randomBlend(randomConditional(rng),initial(0,rng),rng),
  randomBlend(randomEndgame(initial(5,rng),rng),randomConditional(rng),rng),
  randomEndgame(randomBlend(randomConditional(rng),initial(3,rng),rng),rng)];
for (const net of cases) {
  const fast = fastPolicy(net), reference = networkPolicy(decode(net));
  const sim = new Simulation(ranges.training[0] + 19);
  while (!sim.done) {
    if (sim.tick % 3 === 0) {
      const x = sim.observe(0), a = reference(x), b = fast(x);
      if (a[0] !== b[0] || a[1] !== b[1]) throw Error('Forward pass differs from networkPolicy');
      comparisons++;
    }
    sim.step([reference, POLICIES.Charger]);
  }
}
console.log(JSON.stringify({ exactForwardComparisons: comparisons }));
if (process.argv.includes('--forward-only')) process.exit(0);
const pool = new Pool(6), players: Player[] = [];
try {
  for (const [i, style] of styles.entries()) {
    const w = warmup(style, [4,6,5,7,5,2,7,0][i], rng, ranges.training);
    players.push({ id: style, net: w.net, family: style });
  }
  const panel: Fixture[] = [...Object.keys(POLICIES), ...players].map(foe => ({
    foe, seeds: Array.from({length:10}, (_,i) => ranges.development[0] + i + 915), side: 2,
  }));
  const result = await pool.score(players, panel);
  console.log(['candidate', ...panel.map(f => typeof f.foe === 'string' ? f.foe : f.foe.id)].join('\t'));
  for (let i=0; i<players.length; i++)
    console.log([players[i].id, ...result[i].map(r => points(r).toFixed(2))].join('\t'));
  console.log(JSON.stringify({ matches: pool.matches, workerCpuSeconds: pool.cpuUs/1e6 }));
} finally { pool.close(); }
