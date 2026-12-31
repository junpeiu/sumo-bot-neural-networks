// Debug helper: play a checkpoint against a practice bot and print a coarse trajectory.
// Usage: npx tsx competitors/claude-opus-5.5/inspect.ts <ckpt.json> <Charger|Circler|Guardian|Dummy|ckpt2.json> [seed] [side]
import { readFileSync } from 'node:fs';
import { FastSim, MLP, expand, PRACTICE, type Pol } from './lib.ts';

const load = (p: string): Pol => { const c = JSON.parse(readFileSync(p, 'utf8')); return new MLP(c.sizes, expand(c.sizes, new Float64Array(c.free))).policy(); };
const [ck, oppName, seedS, sideS] = process.argv.slice(2);
const me = load(ck), opp = oppName.endsWith('.json') ? load(oppName) : PRACTICE[oppName];
const seed = Number(seedS ?? 2410000001), side = Number(sideS ?? 0);
const sim = new FastSim(seed); const [p0, p1] = side === 0 ? [me, opp] : [opp, me];
while (!sim.done) {
  if (sim.tick % 30 === 0) {
    const f = (i: number) => `(${sim.x[i].toFixed(2)},${sim.y[i].toFixed(2)} a${(((sim.ang[i] * 180 / Math.PI) % 360 + 360) % 360).toFixed(0)} v${Math.hypot(sim.vx[i], sim.vy[i]).toFixed(1)} act ${sim.act[2 * i].toFixed(2)},${sim.act[2 * i + 1].toFixed(2)})`;
    console.log(`t=${(sim.tick / 60).toFixed(1)} R=${sim.radius.toFixed(2)} me${f(side)} opp${f(1 - side)}`);
  }
  sim.step(p0, p1);
}
console.log('done tick', sim.tick, 'winner', sim.winner, 'me side', side, sim.winner === side ? 'WIN' : sim.winner === -1 ? 'DRAW' : 'LOSS');
