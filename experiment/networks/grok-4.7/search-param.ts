import { POLICIES } from '../../src/simulation.ts';
import { playBothSides } from './match.ts';
import { clipParams, DEFAULT_PARAMS, policyFromParams, type Params } from './param.ts';
import { mulberry32, gaussian } from './fastnn.ts';

function fitness(p: Params, seeds: number[]): number {
  const pol = policyFromParams(p);
  let score = 0;
  for (const name of ['Dummy', 'Charger', 'Circler', 'Guardian'] as const) {
    for (const seed of seeds) {
      const r = playBothSides(pol, POLICIES[name], seed);
      score += r.wins * 1 + r.draws * 0.15 - r.losses * 1.15;
    }
  }
  return score;
}

const rng = mulberry32(830000001);
const trainSeeds = Array.from({ length: 8 }, (_, i) => 830000100 + i);
let mean = DEFAULT_PARAMS.slice();
let sigma = DEFAULT_PARAMS.map((_, i) => (i === 5 || i === 14 ? 0.25 : 0.08));
const pop = 24;
const elite = 6;

let best = mean.slice();
let bestFit = fitness(best, trainSeeds);
console.log('start', bestFit, best);

for (let gen = 0; gen < 40; gen++) {
  const cand: { p: Params; f: number }[] = [];
  for (let i = 0; i < pop; i++) {
    const p = clipParams(mean.map((m, j) => m + gaussian(rng) * sigma[j]));
    cand.push({ p, f: fitness(p, trainSeeds) });
  }
  cand.sort((a, b) => b.f - a.f);
  if (cand[0].f > bestFit) {
    bestFit = cand[0].f;
    best = cand[0].p.slice();
  }
  const elites = cand.slice(0, elite);
  mean = mean.map((_, j) => elites.reduce((s, e) => s + e.p[j], 0) / elite);
  sigma = sigma.map((s, j) => {
    const v = elites.reduce((acc, e) => acc + (e.p[j] - mean[j]) ** 2, 0) / elite;
    return Math.max(0.015, 0.7 * s + 0.3 * Math.sqrt(v));
  });
  if (gen % 5 === 0 || gen === 39) console.log(JSON.stringify({ gen, bestFit, top: cand[0].f, meanFit: cand.reduce((s, c) => s + c.f, 0) / pop }));
}

const devSeeds = Array.from({ length: 30 }, (_, i) => 2530000000 + i);
const pol = policyFromParams(best);
const by: Record<string, { w: number; d: number; l: number }> = {};
for (const name of ['Dummy', 'Charger', 'Circler', 'Guardian'] as const) {
  by[name] = { w: 0, d: 0, l: 0 };
  for (const seed of devSeeds) {
    const r = playBothSides(pol, POLICIES[name], seed);
    by[name].w += r.wins; by[name].d += r.draws; by[name].l += r.losses;
  }
}
console.log(JSON.stringify({ best, bestFit, dev: by }, null, 2));
