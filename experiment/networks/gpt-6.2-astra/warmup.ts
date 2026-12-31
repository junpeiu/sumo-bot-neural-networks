import { POLICIES, Simulation } from '../../src/simulation.ts';
import { fastPolicy, initial, mirror, randomSparring, Rng, scale, width, type Genome } from './network.ts';

export const styles = ['pursuit', 'intercept', 'flank', 'anchor', 'reverse', 'pressure', 'sweep', 'linear'] as const;
export type Style = typeof styles[number];
const clip = (n: number, a = 0, b = 1) => Math.max(a, Math.min(b, n));
type Teacher = { gain: number; damping: number; lead: number; thrust: number; flank: number;
  guard: number; anchor: number; reversible: boolean; slip: number };

function teacher(style: Style, rng: Rng): Teacher {
  const p = { gain: rng.between(10, 24), damping: rng.between(0.11, 0.22),
    lead: 0.1, thrust: rng.between(3.6, 5.5), flank: 0, guard: 0.55,
    anchor: 0, reversible: false, slip: 0.1 };
  if (style === 'pursuit') { p.lead = 0; p.guard = 0.25; }
  if (style === 'intercept') { p.lead = 0.30; p.slip = 0.24; p.reversible = true; }
  if (style === 'flank') { p.flank = rng.between(0.30, 0.55); p.lead = 0.22; }
  if (style === 'anchor') { p.anchor = rng.between(0.45, 0.85); p.guard = 1; p.reversible = true; }
  if (style === 'reverse') { p.reversible = true; p.lead = 0.04; p.guard = 0.85; }
  if (style === 'pressure') { p.thrust = 6; p.gain *= 0.85; p.guard = 0.1; p.slip = 0; }
  if (style === 'sweep') { p.flank = -0.80; p.guard = 0.85; p.lead = 0.24; p.reversible = true; }
  return p;
}

// This function supplies supervised targets only. Every action taken in an
// arena match is from a dense network or one of the four supplied policies.
function labels(o: number[], p: Teacher): [number, number] {
  const range = Math.max(0.6, 10 * o[6]), c = o[8], s = o[7];
  const transverse = -(10 * o[9] + 5 * o[0]) * s + (10 * o[10] + 5 * o[1]) * c;
  const enemyFacing = -(o[12] * c + o[11] * s);
  const deflection = clip(p.lead * transverse / range, -0.9, 0.9) +
    p.flank * clip((range - 0.92) / 1.5) * (0.4 + 0.6 * clip(enemyFacing));
  let x = c - s * deflection, y = s + c * deflection;
  const outwardSpeed = -5 * (o[0] * o[5] + o[1] * o[4]);
  const contact = clip((1.6 - range) / 0.60);
  const opponentOutward = -(o[5] * c + o[4] * s);
  const rim = clip((0.68 + 0.27 * Math.max(0, outwardSpeed) - 5 * o[3]) / 0.50) *
    (1 - contact * clip(opponentOutward)) * p.guard;
  const anchor = p.anchor * clip((range - 1.4) / 2.0) * clip((0.74 - o[3]) * 3);
  const home = Math.max(rim, anchor);
  x = (1 - home) * x + home * o[5];
  y = (1 - home) * y + home * o[4] - p.slip * o[1];
  const length = Math.max(0.1, Math.hypot(x, y));
  x /= length; y /= length;
  const reverse = p.reversible && x < -0.12;
  const drive = p.thrust * (reverse ? -1 : 1) * (0.55 + 0.45 * Math.abs(x));
  const error = reverse ? -y : Math.atan2(y, x);
  const turn = p.gain * (error - p.damping * 10 * o[2]);
  return [8 * Math.tanh((drive - turn) / 8), 8 * Math.tanh((drive + turn) / 8)];
}

function synthetic(r: Rng): number[] {
  const mode = r.int(5), angle = () => r.between(-Math.PI, Math.PI);
  const tight = mode < 3;
  const bearing = tight ? r.normal() * (mode === 0 ? 0.05 : 0.35) : angle();
  const centre = mode === 0 ? bearing + r.normal() * 0.08 : angle();
  const heading = tight ? Math.PI + r.normal() * (mode === 0 ? 0.1 : 0.6) : angle();
  const time = r.next(), radius = 1 - 0.65 * clip(1 - 3 * time);
  const range = mode === 1 ? r.between(0.085, 0.099) : r.between(0.086, 0.75 * radius);
  return [tight ? r.between(-0.04, 1) : r.between(-0.8, 1), r.normal() * 0.12,
    r.normal() * (mode === 0 ? 0.02 : tight ? 0.12 : 0.47), radius * r.next(),
    Math.sin(centre), Math.cos(centre), range, Math.sin(bearing), Math.cos(bearing),
    tight ? r.between(-0.9, 0.08) : r.normal() * 0.3, r.normal() * (tight ? 0.055 : 0.19),
    Math.sin(heading), Math.cos(heading), radius, time].map(v => clip(v, -1, 1));
}

function observations(net: Genome, rng: Rng, trainRange: number[]) {
  const samples: number[][] = [], actor = fastPolicy(net);
  const foes = [...Object.values(POLICIES),
    ...Array.from({ length: 8 }, (_, i) => fastPolicy(randomSparring(rng, i % 4)))];
  for (let i = 0; i < 56; i++) {
    const sim = new Simulation(trainRange[0] + rng.int(trainRange[1] - trainRange[0] + 1));
    const side = i % 2, foe = rng.pick(foes), policies = side ? [foe, actor] : [actor, foe];
    while (!sim.done) {
      if (sim.tick % (sim.tick < 120 ? 6 : 24) === 0) samples.push(sim.observe(side));
      sim.step(policies);
    }
  }
  return samples;
}

export function warmup(style: Style, pairs: number, rng: Rng, trainRange: number[]) {
  const net = initial(pairs, rng), p = teacher(style, rng);
  const g = net.genes, n = g.length;
  const first = new Float64Array(n), second = new Float64Array(n), grad = new Float64Array(n);
  const h = new Float64Array(pairs), hm = new Float64Array(pairs);
  let real: number[][] = [], steps = 0, loss = 0;
  const batch = 48, iterations = 920;
  for (let it = 1; it <= iterations; it++) {
    if (it === 461 || it === 711) real = observations(net, rng, trainRange);
    grad.fill(0);
    loss = 0;
    for (let b = 0; b < batch; b++) {
      const o = real.length && rng.next() < 0.48 ? rng.pick(real) : synthetic(rng);
      const [l, r] = labels(o, p);
      const x = o.map((v, j) => v * scale[j]);
      let left = g[n - 2] + g[n - 1], right = g[n - 2] - g[n - 1];
      if (pairs === 0) {
        for (let j = 0; j < 15; j++) { left += g[j] * x[j]; right += g[j] * x[j] * mirror[j]; }
      }
      for (let i = 0; i < pairs; i++) {
        const k = i * width;
        let a = g[k + 15], z = a;
        for (let j = 0; j < 15; j++) { const v = g[k + j] * x[j]; a += v; z += v * mirror[j]; }
        h[i] = Math.tanh(a); hm[i] = Math.tanh(z);
        const m = (h[i] + hm[i]) / 2, u = (h[i] - hm[i]) / 2;
        left += (g[k + 16] + g[k + 18]) * m + g[k + 17] * u;
        right += (g[k + 16] - g[k + 18]) * m - g[k + 17] * u;
      }
      // Embed extra precision where wheel power changes fast with the logit.
      const eL = (left - l) * (1 + 1.8 * Math.exp(-Math.abs(l)));
      const eR = (right - r) * (1 + 1.8 * Math.exp(-Math.abs(r)));
      loss += ((Math.tanh(left) - Math.tanh(l))**2 + (Math.tanh(right) - Math.tanh(r))**2) / 2;
      const s = eL + eR, a = eL - eR;
      grad[n - 2] += s; grad[n - 1] += a;
      if (!pairs) for (let j = 0; j < 15; j++) grad[j] += x[j] * (eL + mirror[j] * eR);
      for (let i = 0; i < pairs; i++) {
        const k = i * width, m = (h[i] + hm[i]) / 2, u = (h[i] - hm[i]) / 2;
        grad[k + 16] += s * m; grad[k + 17] += a * u; grad[k + 18] += a * m;
        const even = s * g[k + 16] + a * g[k + 18], odd = a * g[k + 17];
        const f = (even + odd) * (1 - h[i]**2) / 2, z = (even - odd) * (1 - hm[i]**2) / 2;
        grad[k + 15] += f + z;
        for (let j = 0; j < 15; j++) grad[k + j] += x[j] * (f + z * mirror[j]);
      }
    }
    steps++;
    const rate = (pairs ? 0.028 : 0.045) * (it > 710 ? 0.5 : 1) *
      Math.sqrt(1 - 0.999**steps) / (1 - 0.9**steps);
    for (let j = 0; j < n; j++) {
      const v = grad[j] / batch;
      first[j] = 0.9 * first[j] + 0.1 * v;
      second[j] = 0.999 * second[j] + 0.001 * v * v;
      g[j] -= rate * first[j] / (Math.sqrt(second[j]) + 1e-8);
    }
  }
  return { net, wheelMse: loss / batch, steps, matches: 112 };
}
