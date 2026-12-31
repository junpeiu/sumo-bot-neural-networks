/** Checks that engine.ts reproduces the official Simulation + networkPolicy exactly. Run: npx tsx competitors/claude-sonnet-5.5/verify.ts */
import { Simulation, POLICIES, networkPolicy, type Policy } from '../../src/simulation.ts';
import { Net, BotCtl, initParams, toBotJson, playMatch, type Controller, practiceBot } from './engine.ts';

function official(p0: Policy, p1: Policy, seed: number) {
  const sim = new Simulation(seed, 2);
  const traj: number[][] = [];
  while (!sim.done) { sim.step([p0, p1]); const [a, b] = sim.bots; traj.push([a.x, a.y, a.vx, a.vy, a.angle, a.omega, b.x, b.y, b.vx, b.vy, b.angle, b.omega]); }
  return { winner: sim.winner === null ? -1 : sim.winner, ticks: sim.tick, traj };
}
let bad = 0, total = 0, maxDev = 0;
const sizesList = [[15, 16, 2], [15, 32, 32, 2], [15, 64, 64, 2], [15, 24, 24, 24, 2]];
const names = ['Dummy', 'Charger', 'Circler', 'Guardian'];
for (let k = 0; k < 40; k++) {
  const sizes = sizesList[k % sizesList.length];
  const pa = initParams(sizes, 1000 + k, 1.5), pb = initParams(sizes, 5000 + k, 1.5);
  const ja = toBotJson(sizes, pa), jb = toBotJson(sizes, pb);
  let c0: Controller = new Net(sizes, pa), c1: Controller = new Net(sizes, pb);
  let p0: Policy = networkPolicy(ja), p1: Policy = networkPolicy(jb);
  if (k % 4 === 1) { c1 = practiceBot(names[k % 4]); p1 = POLICIES[names[k % 4]]; }
  if (k % 4 === 2) { c0 = practiceBot('Charger'); p0 = POLICIES.Charger; }
  const seed = 720000000 + k * 7919;
  const o = official(p0, p1, seed);
  const traj: number[][] = [];
  const f = playMatch(c0, c1, seed, (_t, s) => traj.push(s));
  total++;
  let dev = 0;
  for (let i = 0; i < Math.min(traj.length, o.traj.length); i++) for (let j = 0; j < 12; j++) dev = Math.max(dev, Math.abs(traj[i][j] - o.traj[i][j]));
  maxDev = Math.max(maxDev, dev);
  const ok = f.winner === o.winner && f.ticks === o.ticks;
  if (!ok) { bad++; console.log('MISMATCH', k, sizes.join('-'), 'official', o.winner, o.ticks, 'fast', f.winner, f.ticks, 'dev', dev); }
  else console.log('ok', k, sizes.join('-'), 'winner', o.winner, 'ticks', o.ticks, 'maxdev', dev.toExponential(2));
}
console.log(`mismatches ${bad}/${total}, max trajectory deviation ${maxDev.toExponential(3)}`);
