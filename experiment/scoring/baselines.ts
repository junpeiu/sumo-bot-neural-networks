// Baselines: an untrained network and the four practice bots, played against every entrant
// on the same 100 held-out starts as the round-robin, both sides. They are not ranked.
// usage: npx tsx experiment/scoring/baselines.ts [--fresh]   (run after tournament.ts)
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Simulation, POLICIES, networkPolicy, random, type Policy } from '../../engine/simulation.ts';
import { installExactMath } from '../../src/replay/exact-math.ts';
import { madeWith, noteMade } from './reuse.ts';
installExactMath();

const data = join(dirname(fileURLToPath(import.meta.url)), '../../public');
const index = JSON.parse(readFileSync(join(data, 'index.json'), 'utf8'));
const entrants = index.leagues.open as { id: string; botFile: string; sha256: string }[];
const [lo, hi] = index.seeds.roundRobin as [number, number];

// untrained 15-32-32-2 network, Xavier uniform start, fixed seed
function randomNetwork(seed: number) {
  const rand = random(seed);
  const sizes = [15, 32, 32, 2];
  const layers = sizes.slice(1).map((out, i) => {
    const inp = sizes[i];
    const limit = Math.sqrt(6 / (inp + out));
    return {
      weights: Array.from({ length: out }, () =>
        Array.from({ length: inp }, () => +((rand() * 2 - 1) * limit).toFixed(6)),
      ),
      biases: Array.from({ length: out }, () => 0),
    };
  });
  return { layers };
}

const net = randomNetwork(1);
const text = JSON.stringify(net);
const sha = createHash('sha256').update(text).digest('hex');
const randomFile = `bots/baseline-random-${sha.slice(0, 8)}.json`;
writeFileSync(join(data, randomFile), text);

const baselines = [
  {
    id: 'random',
    name: 'Untrained network',
    note: 'A 15-32-32-2 network with random starting weights and no training.',
    botFile: randomFile,
    policy: () => networkPolicy(net),
  },
  ...['Dummy', 'Charger', 'Circler', 'Guardian'].map((name) => ({
    id: name.toLowerCase(),
    name,
    note: {
      Dummy: 'Stands still.',
      Charger: 'Drives straight at you, always.',
      Circler: 'Orbits the ring, then charges late.',
      Guardian: 'Charges, but retreats from the edge.',
    }[name]!,
    botFile: null,
    policy: () => POLICIES[name],
  })),
];

const bots = new Map(
  entrants.map((e) => [e.id, JSON.parse(readFileSync(join(data, e.botFile), 'utf8'))]),
);

function play(a: Policy, b: Policy, seed: number, aSlot: number) {
  const sim = new Simulation(seed, 2);
  const p = aSlot === 0 ? [a, b] : [b, a];
  while (!sim.done) sim.step(p);
  return sim.winner === null ? 0 : sim.winner === aSlot ? 1 : -1;
}

const t0 = Date.now();
const path = join(data, 'results/baselines-open.json'),
  made = madeWith('baselines'),
  old = existsSync(path) ? JSON.parse(readFileSync(path, 'utf8')).baselines : [];
const out = baselines.map((base) => {
  const vs: Record<string, [number, number, number]> = {};
  for (const e of entrants) {
    const before = old.find((b: { id: string }) => b.id === base.id)?.vs[e.id];
    if (before && made[e.id] === e.sha256) {
      vs[e.id] = before; // the same network as last time
      continue;
    }
    const rec: [number, number, number] = [0, 0, 0];
    for (let seed = lo; seed <= hi; seed++)
      for (const aSlot of [0, 1]) {
        // fresh policies each match, networks with memory keep state
        const r = play(base.policy(), networkPolicy(bots.get(e.id)), seed, aSlot);
        rec[r === 1 ? 0 : r === 0 ? 1 : 2]++;
      }
    vs[e.id] = rec;
  }
  console.log(`${base.name.padEnd(18)} done (${((Date.now() - t0) / 1000).toFixed(0)} s)`);
  return { id: base.id, name: base.name, note: base.note, botFile: base.botFile, vs };
});

writeFileSync(
  path,
  JSON.stringify({ generated: new Date().toISOString(), seeds: [lo, hi], baselines: out }, null, 1),
);
noteMade('baselines', Object.fromEntries(entrants.map((e) => [e.id, e.sha256])));
console.log('wrote results/baselines-open.json');
