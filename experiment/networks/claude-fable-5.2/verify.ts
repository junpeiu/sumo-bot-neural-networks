// Checks that fastsim.ts reproduces src/simulation.ts exactly (same end tick, winner and final positions),
// and measures speed. Uses a handful of training-range seeds only.
import { Simulation, POLICIES, networkPolicy, type Policy } from '../../src/simulation';
import { setFast, runMatch, newOut, netActor, SCRIPTED_ACTORS, SCRIPTED_NAMES, paramCount, gaussFill, toJSON, type Actor } from './fastsim';

const sizes = [15, 32, 32, 2];
const mk = (seed: number, scale: number) => { const w = new Float64Array(paramCount(sizes)); gaussFill(seed, w); for (let i = 0; i < w.length; i++) w[i] *= scale; return w; };
const nets = [mk(700000001, 0.3), mk(700000002, 0.6), mk(700000003, 1.0)];
const fast: Actor[] = [...SCRIPTED_ACTORS, ...nets.map(w => netActor(sizes, w))];
const official: Policy[] = [...SCRIPTED_NAMES.map(n => POLICIES[n]), ...nets.map(w => networkPolicy(JSON.parse(JSON.stringify(toJSON(sizes, w)))))];
const out = newOut();
let bad = 0, n = 0, wins = [0, 0, 0];
for (let i = 0; i < fast.length; i++) for (let j = 0; j < fast.length; j++) for (let s = 0; s < 6; s++) {
  const seed = 700000100 + s + 7 * i + 31 * j;
  const sim = new Simulation(seed, 2);
  while (!sim.done) sim.step([official[i], official[j]]);
  runMatch(fast[i], fast[j], seed, 0, -1, 0, out);
  const w = sim.winner === null ? -1 : sim.winner;
  n++; wins[w + 1]++;
  if (w !== out.winner || sim.tick !== out.tick || sim.bots[0].x !== out.x0 || sim.bots[0].y !== out.y0 || sim.bots[1].x !== out.x1 || sim.bots[1].y !== out.y1) {
    bad++; if (bad < 5) console.log('MISMATCH', i, j, seed, w, out.winner, sim.tick, out.tick, sim.bots[0].x, out.x0);
  }
}
console.log(`compared ${n} matches, mismatches: ${bad}; outcomes draw/p0/p1 = ${wins}`);
// speed
const t = Date.now(); let m = 0;
for (let k = 0; k < 400; k++) { runMatch(fast[4 + k % 3], fast[4 + (k + 1) % 3], 700001000 + k, 0, -1, 0, out); m++; }
const dtNet = (Date.now() - t) / m;
const t2 = Date.now(); m = 0;
for (let k = 0; k < 400; k++) { runMatch(fast[4 + k % 3], fast[1 + k % 3], 700002000 + k, 0, -1, 0, out); m++; }
console.log(`net-vs-net ${dtNet.toFixed(2)} ms/match, net-vs-scripted ${((Date.now() - t2) / m).toFixed(2)} ms/match`);
// fast (re-associated) forward pass: speed and how often the outcome differs from the exact one
let diff = 0; const o2 = newOut();
for (let k = 0; k < 300; k++) { setFast(false); runMatch(fast[4 + k % 3], fast[1 + k % 3], 700003000 + k, 0, -1, 0, out); setFast(true); runMatch(fast[4 + k % 3], fast[1 + k % 3], 700003000 + k, 0, -1, 0, o2); if (out.winner !== o2.winner) diff++; }
setFast(true); const t3 = Date.now(); m = 0;
for (let k = 0; k < 400; k++) { runMatch(fast[4 + k % 3], fast[4 + (k + 1) % 3], 700001000 + k, 0, -1, 0, out); m++; }
console.log(`fast forward: net-vs-net ${((Date.now() - t3) / m).toFixed(2)} ms/match; outcome differs from exact in ${diff}/300 matches`);
