import { Simulation, POLICIES, networkPolicy, type Policy, type Network } from '../../src/simulation.ts';

function play(a: Policy, b: Policy, seed: number): { winner: number | null; ticks: number } {
  const sim = new Simulation(seed);
  while (!sim.done) sim.step([a, b]);
  return { winner: sim.winner, ticks: sim.tick };
}

function randomNet(sizes: number[], seed: number): Network {
  let s = seed >>> 0;
  const rnd = () => {
    s += 0x6D2B79F5;
    let t = s;
    t = Math.imul(t ^ t >>> 15, t | 1);
    t ^= t + Math.imul(t ^ t >>> 7, t | 61);
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  };
  const layers = [];
  for (let i = 1; i < sizes.length; i++) {
    const inn = sizes[i - 1], out = sizes[i];
    const scale = Math.sqrt(2 / inn);
    const weights = Array.from({ length: out }, () => Array.from({ length: inn }, () => (rnd() * 2 - 1) * scale));
    const biases = Array.from({ length: out }, () => 0);
    layers.push({ weights, biases });
  }
  return { layers };
}

function bench(name: string, a: Policy, b: Policy, n: number) {
  const t0 = performance.now();
  let ticks = 0;
  for (let i = 0; i < n; i++) ticks += play(a, b, 830000000 + i).ticks;
  const ms = performance.now() - t0;
  console.log(JSON.stringify({ name, n, ms, msPerMatch: ms / n, matchesPerSec: n / (ms / 1000), avgTicks: ticks / n }));
}

const net = networkPolicy(randomNet([15, 64, 64, 2], 1));
const big = networkPolicy(randomNet([15, 128, 128, 64, 2], 2));
bench('dummy-dummy', POLICIES.Dummy, POLICIES.Dummy, 80);
bench('charger-circler', POLICIES.Charger, POLICIES.Circler, 80);
bench('guardian-circler', POLICIES.Guardian, POLICIES.Circler, 80);
bench('net64-charger', net, POLICIES.Charger, 80);
bench('net128-circler', big, POLICIES.Circler, 40);
bench('net64-net64', net, net, 40);
