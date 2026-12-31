// Fast, bit-exact clone of src/simulation.ts (2-bot case) plus a flat MLP and a
// mirror-symmetric parameterisation. Verified against the official Simulation in verify.ts.
import { RULES, random, ringRadius, POLICIES } from '../../src/simulation.ts';

const clamp = (n: number) => Math.max(-1, Math.min(1, n));

export type Pol = (obs: Float64Array) => [number, number] | readonly [number, number];

export class FastSim {
  x = new Float64Array(2); y = new Float64Array(2); vx = new Float64Array(2); vy = new Float64Array(2);
  ang = new Float64Array(2); om = new Float64Array(2); act = new Float64Array(4);
  alive = [true, true]; tick = 0; radius: number = RULES.radius; done = false; winner = -1; // -1 = draw
  obs0 = new Float64Array(15); obs1 = new Float64Array(15);
  constructor(seed: number) {
    const rng = random(seed), count = 2;
    for (let id = 0; id < 2; id++) {
      const a = Math.PI + id * 2 * Math.PI / count; const r = 3.2;
      this.x[id] = Math.cos(a) * r + (rng() - .5) * .16;
      this.y[id] = Math.sin(a) * r + (rng() - .5) * .16;
      this.ang[id] = a + Math.PI + (rng() - .5) * .18;
    }
  }
  // Training-only curriculum: random positions/headings inside the ring (never used for evaluation).
  randomize(seed: number) {
    const rng = random(seed ^ 0x5bd1e995);
    for (let tries = 0; tries < 50; tries++) {
      for (let i = 0; i < 2; i++) { const r = 3.9 * Math.sqrt(rng()), a = rng() * 2 * Math.PI; this.x[i] = r * Math.cos(a); this.y[i] = r * Math.sin(a); this.ang[i] = rng() * 2 * Math.PI; }
      if (Math.hypot(this.x[1] - this.x[0], this.y[1] - this.y[0]) > 1.3) break;
    }
  }
  observe(id: number, out: Float64Array) {
    const o = 1 - id;
    const bx = this.x[id], by = this.y[id], ba = this.ang[id], bvx = this.vx[id], bvy = this.vy[id];
    const c = Math.cos(ba), s = Math.sin(ba), d = Math.hypot(bx, by);
    const centre = Math.atan2(-by, -bx) - ba;
    const dx = this.x[o] - bx, dy = this.y[o] - by;
    const bearing = Math.atan2(dy, dx) - ba;
    const vx = this.vx[o] - bvx, vy = this.vy[o] - bvy;
    out[0] = clamp((bvx * c + bvy * s) / 5);
    out[1] = clamp((-bvx * s + bvy * c) / 5);
    out[2] = clamp(this.om[id] / 10);
    out[3] = clamp((this.radius - d) / RULES.radius);
    out[4] = clamp(d > 1e-9 ? Math.sin(centre) : 0);
    out[5] = clamp(d > 1e-9 ? Math.cos(centre) : 0);
    out[6] = clamp(Math.hypot(dx, dy) / 10);
    out[7] = clamp(Math.sin(bearing));
    out[8] = clamp(Math.cos(bearing));
    out[9] = clamp((vx * c + vy * s) / 10);
    out[10] = clamp((-vx * s + vy * c) / 10);
    out[11] = clamp(Math.sin(this.ang[o] - ba));
    out[12] = clamp(Math.cos(this.ang[o] - ba));
    out[13] = clamp(this.radius / RULES.radius);
    out[14] = clamp(1 - (this.tick / RULES.hz) / RULES.duration);
  }
  step(p0: Pol, p1: Pol) {
    if (this.done) return;
    if (this.tick % 3 === 0) {
      this.observe(0, this.obs0); this.observe(1, this.obs1);
      const a0 = p0(this.obs0), a1 = p1(this.obs1);
      this.act[0] = clamp(a0[0]); this.act[1] = clamp(a0[1]); this.act[2] = clamp(a1[0]); this.act[3] = clamp(a1[1]);
    }
    const dt = 1 / (RULES.hz * RULES.substeps), inertia = .5 * RULES.botRadius ** 2;
    const X = this.x, Y = this.y, VX = this.vx, VY = this.vy, A = this.ang, OM = this.om, ACT = this.act;
    for (let sub = 0; sub < RULES.substeps; sub++) {
      for (let i = 0; i < 2; i++) {
        const c = Math.cos(A[i]), s = Math.sin(A[i]), f = VX[i] * c + VY[i] * s, l = -VX[i] * s + VY[i] * c;
        const al = ACT[2 * i], ar = ACT[2 * i + 1];
        const force = (al + ar) * RULES.motor;
        VX[i] += (c * (force - RULES.drag * f) + s * RULES.lateralDrag * l) * dt;
        VY[i] += (s * (force - RULES.drag * f) - c * RULES.lateralDrag * l) * dt;
        OM[i] += ((ar - al) * RULES.motor * RULES.wheelBase / 2 / inertia - RULES.angularDrag * OM[i]) * dt;
        X[i] += VX[i] * dt; Y[i] += VY[i] * dt; A[i] += OM[i] * dt;
      }
      {
        const dx = X[1] - X[0], dy = Y[1] - Y[0], d = Math.hypot(dx, dy), diam = RULES.botRadius * 2;
        if (d < diam) {
          const nx = d > 1e-9 ? dx / d : 1, ny = d > 1e-9 ? dy / d : 0; const correction = (diam - d) / 2;
          X[0] -= nx * correction; Y[0] -= ny * correction; X[1] += nx * correction; Y[1] += ny * correction;
          const rel = (VX[1] - VX[0]) * nx + (VY[1] - VY[0]) * ny;
          if (rel < 0) {
            const impulse = -rel * 1.05 / 2;
            VX[0] -= nx * impulse; VY[0] -= ny * impulse; VX[1] += nx * impulse; VY[1] += ny * impulse;
            const tangent = (VX[1] - VX[0]) * -ny + (VY[1] - VY[0]) * nx - (OM[0] + OM[1]) * RULES.botRadius;
            const lim = .25 * impulse;
            const jt = Math.max(-lim, Math.min(lim, -tangent / (2 + 2 * RULES.botRadius ** 2 / inertia)));
            VX[0] += ny * jt; VY[0] -= nx * jt; VX[1] -= ny * jt; VY[1] += nx * jt;
            OM[0] -= RULES.botRadius * jt / inertia; OM[1] -= RULES.botRadius * jt / inertia;
          }
        }
      }
    }
    this.tick++; this.radius = ringRadius(this.tick / RULES.hz);
    for (let i = 0; i < 2; i++) if (this.alive[i] && Math.hypot(X[i], Y[i]) > this.radius) this.alive[i] = false;
    const n = (this.alive[0] ? 1 : 0) + (this.alive[1] ? 1 : 0);
    if (n <= 1) { this.done = true; this.winner = this.alive[0] ? 0 : this.alive[1] ? 1 : -1; }
    else if (this.tick >= RULES.duration * RULES.hz) { this.done = true; }
  }
}

export type MatchResult = { winner: number; tick: number; d0: number; d1: number };
export function playMatch(seed: number, p0: Pol, p1: Pol, randStart = false): MatchResult {
  const sim = new FastSim(seed); if (randStart) sim.randomize(seed);
  while (!sim.done) sim.step(p0, p1);
  return { winner: sim.winner, tick: sim.tick, d0: Math.hypot(sim.x[0], sim.y[0]), d1: Math.hypot(sim.x[1], sim.y[1]) };
}

// ---------- Dense tanh MLP, flat params, layout per layer: W[out][in] row-major then b[out] ----------
export class MLP {
  sizes: number[]; params: Float64Array; bufs: Float64Array[]; out: [number, number] = [0, 0];
  constructor(sizes: number[], params?: Float64Array) {
    this.sizes = sizes; this.params = params ?? new Float64Array(MLP.count(sizes));
    this.bufs = sizes.map(n => new Float64Array(n));
  }
  static count(sizes: number[]) { let n = 0; for (let l = 1; l < sizes.length; l++) n += sizes[l] * sizes[l - 1] + sizes[l]; return n; }
  forward(x: Float64Array): [number, number] {
    const P = this.params, S = this.sizes; let off = 0, inp: Float64Array = x;
    for (let l = 1; l < S.length; l++) {
      const nin = S[l - 1], nout = S[l], o = this.bufs[l], bOff = off + nout * nin;
      for (let i = 0; i < nout; i++) {
        let s = P[bOff + i]; const r = off + i * nin;
        for (let j = 0; j < nin; j++) s = s + P[r + j] * inp[j];
        o[i] = Math.tanh(s);
      }
      off = bOff + nout; inp = o;
    }
    this.out[0] = inp[0]; this.out[1] = inp[1]; return this.out;
  }
  policy(): Pol { return (obs) => this.forward(obs); }
  toJSON() {
    const layers = []; const P = this.params, S = this.sizes; let off = 0;
    for (let l = 1; l < S.length; l++) {
      const nin = S[l - 1], nout = S[l]; const weights: number[][] = [];
      for (let i = 0; i < nout; i++) weights.push(Array.from(P.subarray(off + i * nin, off + (i + 1) * nin)));
      off += nout * nin; const biases = Array.from(P.subarray(off, off + nout)); off += nout;
      layers.push({ weights, biases });
    }
    return { layers };
  }
}

// ---------- Mirror-symmetric parameterisation ----------
// Mirroring the world left<->right flips the sign of these sensors and swaps the wheels.
export const MIRROR = [1, -1, -1, 1, -1, 1, 1, -1, 1, 1, -1, -1, 1, 1, 1];
// Hidden layers hold units in pairs (k, k+H/2) that are mirror images of each other.
// Free params: first hidden: H1/2 rows of (15+1); deeper hidden: H/2 rows of (Hprev+1); output: 1 row of (Hlast+1).
export function freeCount(sizes: number[]) {
  let n = 0;
  for (let l = 1; l < sizes.length; l++) {
    const rows = l === sizes.length - 1 ? 1 : sizes[l] / 2;
    n += rows * (sizes[l - 1] + 1);
  }
  return n;
}
// Index of the mirror partner of unit j in a layer of size n (hidden layers only).
const partner = (j: number, n: number) => (j < n / 2 ? j + n / 2 : j - n / 2);
export function expand(sizes: number[], free: Float64Array, out?: Float64Array): Float64Array {
  const full = out ?? new Float64Array(MLP.count(sizes));
  let fo = 0, off = 0;
  for (let l = 1; l < sizes.length; l++) {
    const nin = sizes[l - 1], nout = sizes[l], last = l === sizes.length - 1, bOff = off + nout * nin;
    const mirrorIn = (j: number) => (l === 1 ? j : partner(j, nin));
    const signIn = (j: number) => (l === 1 ? MIRROR[j] : 1);
    const rows = last ? 1 : nout / 2;
    for (let k = 0; k < rows; k++) {
      const twin = last ? 1 : k + nout / 2;
      for (let j = 0; j < nin; j++) {
        const w = free[fo + j];
        full[off + k * nin + j] = w;
        // twin row: W[twin][j] = sign_j * W[k][mirror(j)]  =>  W[twin][mirror(j)] = sign * w
        full[off + twin * nin + mirrorIn(j)] = signIn(j) * w;
      }
      full[bOff + k] = free[fo + nin]; full[bOff + twin] = free[fo + nin];
      fo += nin + 1;
    }
    off = bOff + nout;
  }
  return full;
}

export function gaussFill(seed: number, out: Float64Array) {
  const rng = random(seed);
  for (let i = 0; i < out.length; i += 2) {
    let u = rng(); if (u < 1e-12) u = 1e-12; const v = rng();
    const r = Math.sqrt(-2 * Math.log(u)), t = 2 * Math.PI * v;
    out[i] = r * Math.cos(t); if (i + 1 < out.length) out[i + 1] = r * Math.sin(t);
  }
  return out;
}

export const PRACTICE: Record<string, Pol> = Object.fromEntries(
  Object.entries(POLICIES).map(([k, f]) => [k, (o: Float64Array) => f(o as unknown as number[])]),
);
export const PRACTICE_NAMES = ['Dummy', 'Charger', 'Circler', 'Guardian'];
