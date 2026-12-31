/**
 * Fast two-bot re-implementation of src/simulation.ts for training.
 * Physics, sensors and match rules are copied operation-for-operation from the official
 * Simulation (verified against it by verify.ts). Networks are plain dense tanh networks.
 */
import { RULES, POLICIES, random, type Policy } from '../../src/simulation.ts';

const MOTOR = RULES.motor, DRAG = RULES.drag, LAT = RULES.lateralDrag, WB = RULES.wheelBase, ADRAG = RULES.angularDrag;
const BR = RULES.botRadius, DIAM = BR * 2;
const INERTIA = 0.5 * BR ** 2;
const DT = 1 / (RULES.hz * RULES.substeps);
export const MAXTICKS = RULES.duration * RULES.hz;

const cl = (n: number) => Math.max(-1, Math.min(1, n));
function ringRadius(t: number) {
  return RULES.radius - (RULES.radius - RULES.finalRadius) * Math.max(0, Math.min(1, (t - RULES.shrinkAt) / (RULES.duration - RULES.shrinkAt)));
}

export interface Controller { act(obs: Float64Array, out: Float64Array): void }

/** Dense tanh network, flat parameter layout: per layer [weights(out*in, row-major [out][in]), biases(out)]. */
export function paramCount(sizes: number[]) {
  let n = 0;
  for (let l = 0; l + 1 < sizes.length; l++) n += sizes[l] * sizes[l + 1] + sizes[l + 1];
  return n;
}
export class Net implements Controller {
  bufs: Float64Array[];
  constructor(public sizes: number[], public params: Float64Array) {
    this.bufs = sizes.slice(1).map(n => new Float64Array(n));
  }
  act(obs: Float64Array, out: Float64Array) {
    const sizes = this.sizes, p = this.params;
    let x: Float64Array = obs, off = 0;
    for (let l = 0; l + 1 < sizes.length; l++) {
      const nin = sizes[l], nout = sizes[l + 1], y = this.bufs[l], bOff = off + nin * nout;
      for (let i = 0; i < nout; i++) {
        let s = p[bOff + i];
        const base = off + i * nin;
        for (let j = 0; j < nin; j++) s += p[base + j] * x[j];
        y[i] = Math.tanh(s);
      }
      off = bOff + nout;
      x = y;
    }
    out[0] = x[0]; out[1] = x[1];
  }
}
export class BotCtl implements Controller {
  constructor(public fn: Policy) {}
  act(obs: Float64Array, out: Float64Array) {
    const a = this.fn(obs as unknown as number[]);
    out[0] = a[0]; out[1] = a[1];
  }
}
export const practiceBot = (name: string) => new BotCtl(POLICIES[name]);
export const PRACTICE = ['Dummy', 'Charger', 'Circler', 'Guardian'];

export function gaussian(rng: () => number) {
  let spare = NaN;
  return () => {
    if (!Number.isNaN(spare)) { const s = spare; spare = NaN; return s; }
    const u = Math.max(rng(), 1e-12), v = rng();
    const r = Math.sqrt(-2 * Math.log(u)), a = 2 * Math.PI * v;
    spare = r * Math.sin(a);
    return r * Math.cos(a);
  };
}
export function initParams(sizes: number[], seed: number, outScale = 0.5): Float64Array {
  const g = gaussian(random(seed)), p = new Float64Array(paramCount(sizes));
  let off = 0;
  for (let l = 0; l + 1 < sizes.length; l++) {
    const nin = sizes[l], nout = sizes[l + 1], last = l + 2 === sizes.length;
    const std = (last ? outScale : 1) / Math.sqrt(nin);
    for (let k = 0; k < nin * nout; k++) p[off + k] = g() * std;
    off += nin * nout + nout; // biases stay 0
  }
  return p;
}
export function toBotJson(sizes: number[], params: Float64Array) {
  const layers: { weights: number[][]; biases: number[] }[] = [];
  let off = 0;
  for (let l = 0; l + 1 < sizes.length; l++) {
    const nin = sizes[l], nout = sizes[l + 1];
    const weights = Array.from({ length: nout }, (_, i) => Array.from(params.subarray(off + i * nin, off + (i + 1) * nin)));
    const biases = Array.from(params.subarray(off + nin * nout, off + nin * nout + nout));
    layers.push({ weights, biases });
    off += nin * nout + nout;
  }
  return { layers };
}
export function fromBotJson(bot: { layers: { weights: number[][]; biases: number[] }[] }) {
  const sizes = [bot.layers[0].weights[0].length, ...bot.layers.map(l => l.biases.length)];
  const params = new Float64Array(paramCount(sizes));
  let off = 0;
  for (const layer of bot.layers) {
    for (const row of layer.weights) { params.set(row, off); off += row.length; }
    params.set(layer.biases, off); off += layer.biases.length;
  }
  return { sizes, params };
}

export type MatchResult = { winner: -1 | 0 | 1; ticks: number; adv: number };
const o0 = new Float64Array(15), o1 = new Float64Array(15), act = new Float64Array(2);

function observe(o: Float64Array, bx: number, by: number, bvx: number, bvy: number, bang: number, bom: number,
  ex: number, ey: number, evx: number, evy: number, eang: number, radius: number, tick: number) {
  const c = Math.cos(bang), s = Math.sin(bang), d = Math.hypot(bx, by);
  const centre = Math.atan2(-by, -bx) - bang;
  const dx = ex - bx, dy = ey - by;
  const bearing = Math.atan2(dy, dx) - bang;
  const vx = evx - bvx, vy = evy - bvy;
  const time = tick / RULES.hz;
  o[0] = cl((bvx * c + bvy * s) / 5);
  o[1] = cl((-bvx * s + bvy * c) / 5);
  o[2] = cl(bom / 10);
  o[3] = cl((radius - d) / RULES.radius);
  o[4] = cl(d > 1e-9 ? Math.sin(centre) : 0);
  o[5] = cl(d > 1e-9 ? Math.cos(centre) : 0);
  o[6] = cl(Math.hypot(dx, dy) / 10);
  o[7] = cl(Math.sin(bearing));
  o[8] = cl(Math.cos(bearing));
  o[9] = cl((vx * c + vy * s) / 10);
  o[10] = cl((-vx * s + vy * c) / 10);
  o[11] = cl(Math.sin(eang - bang));
  o[12] = cl(Math.cos(eang - bang));
  o[13] = cl(radius / RULES.radius);
  o[14] = cl(1 - time / RULES.duration);
}

/** Plays one 45 s match (bot 0 = c0, bot 1 = c1). `adv` = mean (opponent centre distance - own)/ring for bot 0. */
export function playMatch(c0: Controller, c1: Controller, seed: number, trace?: (t: number, s: number[]) => void): MatchResult {
  const rng = random(seed);
  const init = (id: number) => {
    const a = Math.PI + id * 2 * Math.PI / 2, r = 3.2;
    const x = Math.cos(a) * r + (rng() - .5) * .16, y = Math.sin(a) * r + (rng() - .5) * .16, angle = a + Math.PI + (rng() - .5) * .18;
    return [x, y, angle];
  };
  const i0 = init(0), i1 = init(1);
  let x0 = i0[0], y0 = i0[1], a0 = i0[2], vx0 = 0, vy0 = 0, om0 = 0, l0 = 0, r0 = 0;
  let x1 = i1[0], y1 = i1[1], a1 = i1[2], vx1 = 0, vy1 = 0, om1 = 0, l1 = 0, r1 = 0;
  let tick = 0, radius: number = RULES.radius, winner: -1 | 0 | 1 = -1, advSum = 0, advN = 0;
  for (;;) {
    if (tick % 3 === 0) {
      observe(o0, x0, y0, vx0, vy0, a0, om0, x1, y1, vx1, vy1, a1, radius, tick);
      observe(o1, x1, y1, vx1, vy1, a1, om1, x0, y0, vx0, vy0, a0, radius, tick);
      c0.act(o0, act); l0 = cl(act[0]); r0 = cl(act[1]);
      c1.act(o1, act); l1 = cl(act[0]); r1 = cl(act[1]);
      if (!(Number.isFinite(l0) && Number.isFinite(r0) && Number.isFinite(l1) && Number.isFinite(r1))) throw Error('invalid wheel powers');
      advSum += Math.max(-1, Math.min(1, (Math.hypot(x1, y1) - Math.hypot(x0, y0)) / radius)); advN++;
    }
    for (let sub = 0; sub < RULES.substeps; sub++) {
      {
        const c = Math.cos(a0), s = Math.sin(a0), f = vx0 * c + vy0 * s, l = -vx0 * s + vy0 * c, force = (l0 + r0) * MOTOR;
        vx0 += (c * (force - DRAG * f) + s * LAT * l) * DT; vy0 += (s * (force - DRAG * f) - c * LAT * l) * DT;
        om0 += ((r0 - l0) * MOTOR * WB / 2 / INERTIA - ADRAG * om0) * DT;
        x0 += vx0 * DT; y0 += vy0 * DT; a0 += om0 * DT;
      }
      {
        const c = Math.cos(a1), s = Math.sin(a1), f = vx1 * c + vy1 * s, l = -vx1 * s + vy1 * c, force = (l1 + r1) * MOTOR;
        vx1 += (c * (force - DRAG * f) + s * LAT * l) * DT; vy1 += (s * (force - DRAG * f) - c * LAT * l) * DT;
        om1 += ((r1 - l1) * MOTOR * WB / 2 / INERTIA - ADRAG * om1) * DT;
        x1 += vx1 * DT; y1 += vy1 * DT; a1 += om1 * DT;
      }
      const dx = x1 - x0, dy = y1 - y0, d = Math.hypot(dx, dy);
      if (d < DIAM) {
        const nx = d > 1e-9 ? dx / d : 1, ny = d > 1e-9 ? dy / d : 0, correction = (DIAM - d) / 2;
        x0 -= nx * correction; y0 -= ny * correction; x1 += nx * correction; y1 += ny * correction;
        const rel = (vx1 - vx0) * nx + (vy1 - vy0) * ny;
        if (rel < 0) {
          const impulse = -rel * 1.05 / 2;
          vx0 -= nx * impulse; vy0 -= ny * impulse; vx1 += nx * impulse; vy1 += ny * impulse;
          const tangent = (vx1 - vx0) * -ny + (vy1 - vy0) * nx - (om0 + om1) * BR;
          const jt = Math.max(-.25 * impulse, Math.min(.25 * impulse, -tangent / (2 + 2 * BR ** 2 / INERTIA)));
          vx0 += ny * jt; vy0 -= nx * jt; vx1 -= ny * jt; vy1 += nx * jt;
          om0 -= BR * jt / INERTIA; om1 -= BR * jt / INERTIA;
        }
      }
    }
    tick++; radius = ringRadius(tick / RULES.hz);
    if (trace) trace(tick, [x0, y0, vx0, vy0, a0, om0, x1, y1, vx1, vy1, a1, om1]);
    const out0 = Math.hypot(x0, y0) > radius, out1 = Math.hypot(x1, y1) > radius;
    if (out0 || out1) { winner = out0 && out1 ? -1 : out0 ? 1 : 0; break; }
    if (tick >= MAXTICKS) { winner = -1; break; }
  }
  return { winner, ticks: tick, adv: advN ? advSum / advN : 0 };
}

/** Shaped training score from the perspective of the first controller (side = +1) or second (side = -1). */
export function shapedScore(r: MatchResult, side: 1 | -1, drawW = 0.35, speedW = 0.3): number {
  const t = 1 - r.ticks / MAXTICKS;
  if (r.winner === -1) return drawW * r.adv * side;
  const won = (r.winner === 0) === (side === 1);
  return won ? 1 + speedW * t : -1 - speedW * t;
}
/** Plain points from the perspective of side: 1 / 0.5 / 0. */
export function points(r: MatchResult, side: 1 | -1): number {
  if (r.winner === -1) return 0.5;
  return (r.winner === 0) === (side === 1) ? 1 : 0;
}

/** Deterministic Gaussian perturbation vector for ES pair `p` of a generation with base seed `base`. */
export function noiseVec(base: number, p: number, out: Float64Array) {
  const g = gaussian(random((Math.imul((base + p) | 0, 0x9E3779B1) ^ 0x85EBCA6B) >>> 0));
  for (let i = 0; i < out.length; i++) out[i] = g();
}
