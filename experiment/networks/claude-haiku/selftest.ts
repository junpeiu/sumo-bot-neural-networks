// Sanity checks: the fast forward pass must match the arena's networkPolicy, and matches must run.
import { networkPolicy, POLICIES, random } from '../../src/simulation.ts';
import { makePolicy, paramCount, playMatch, toBotJson } from './core.ts';

const sizes = [15, 32, 32, 2];
const rng = random(99);
const theta = Float64Array.from({ length: paramCount(sizes) }, () => (rng() - 0.5) * 2);
const bot = toBotJson(theta, sizes);
const arena = networkPolicy(JSON.parse(JSON.stringify(bot)));
const mine = makePolicy(theta, sizes);

let maxDiff = 0;
for (let t = 0; t < 2000; t++) {
  const obs = Array.from({ length: 15 }, () => rng() * 2 - 1);
  const a = arena(obs);
  const b = mine(obs);
  maxDiff = Math.max(maxDiff, Math.abs(a[0] - b[0]), Math.abs(a[1] - b[1]));
}
console.log(`forward-pass max abs diff vs networkPolicy: ${maxDiff}`);
console.log(`params=${paramCount(sizes)}`);

const t0 = Date.now();
let n = 0;
for (let s = 0; s < 300; s++) {
  for (const seat of [0, 1] as const) {
    const r = seat === 0 ? playMatch(mine, POLICIES.Charger, 730000000 + s) : playMatch(POLICIES.Charger, mine, 730000000 + s);
    n++;
    if (s === 0 && seat === 0) console.log('sample match winner', r.winner, r.alive);
  }
}
const ms = Date.now() - t0;
console.log(`${n} matches in ${ms} ms => ${((n / ms) * 1000).toFixed(0)} matches/s per core`);
