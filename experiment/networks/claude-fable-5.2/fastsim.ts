// Fast 2-bot re-implementation of src/simulation.ts (bit-exact for mode 0; see verify.ts).
// The arena source is only imported, never modified.
import { RULES, POLICIES, random, ringRadius, type Policy } from '../../src/simulation';

export type Actor = { sizes: number[] | null; w: Float64Array | null; fn: Policy | null };
export const netActor = (sizes: number[], w: Float64Array): Actor => ({ sizes, w, fn: null });
export const SCRIPTED_NAMES = ['Dummy', 'Charger', 'Circler', 'Guardian'];
export const SCRIPTED_ACTORS: Actor[] = SCRIPTED_NAMES.map(n => ({ sizes: null, w: null, fn: POLICIES[n] }));

export function paramCount(sizes: number[]) { let n = 0; for (let l = 1; l < sizes.length; l++) n += sizes[l] * sizes[l - 1] + sizes[l]; return n; }

/** Standard normal vector, deterministic in seed. */
export function gaussFill(seed: number, out: Float64Array) {
  const r = random(seed);
  for (let i = 0; i < out.length; i += 2) {
    const u = Math.max(r(), 1e-12), v = r();
    const m = Math.sqrt(-2 * Math.log(u)), a = 2 * Math.PI * v;
    out[i] = m * Math.cos(a); if (i + 1 < out.length) out[i + 1] = m * Math.sin(a);
  }
}

const bufA = new Float64Array(512), bufB = new Float64Array(512);
/** Flat layout per layer: weights [out][in] row-major, then biases. Same summation order as traceNetwork. */
export function forward(sizes: number[], w: Float64Array, input: Float64Array): Float64Array {
  let p = 0, inp = input, nIn = sizes[0];
  for (let l = 1; l < sizes.length; l++) {
    const nOut = sizes[l], outBuf = (l & 1) ? bufA : bufB, bOff = p + nOut * nIn;
    for (let o = 0; o < nOut; o++) {
      let s = w[bOff + o];
      const base = p + o * nIn;
      for (let j = 0; j < nIn; j++) s += w[base + j] * inp[j];
      outBuf[o] = Math.tanh(s);
    }
    p = bOff + nOut; inp = outBuf; nIn = nOut;
  }
  return inp;
}

/** Same network, but each dot product uses 4 accumulators (about 2x faster; differs from forward() only by
 *  floating-point rounding). Used for training matches only; selection and the self-check use the exact order. */
export function forwardFast(sizes: number[], w: Float64Array, input: Float64Array): Float64Array {
  let p = 0, inp = input, nIn = sizes[0];
  for (let l = 1; l < sizes.length; l++) {
    const nOut = sizes[l], outBuf = (l & 1) ? bufA : bufB, bOff = p + nOut * nIn, n4 = nIn & ~3;
    for (let o = 0; o < nOut; o++) {
      const base = p + o * nIn; let s0 = w[bOff + o], s1 = 0, s2 = 0, s3 = 0, j = 0;
      for (; j < n4; j += 4) { s0 += w[base + j] * inp[j]; s1 += w[base + j + 1] * inp[j + 1]; s2 += w[base + j + 2] * inp[j + 2]; s3 += w[base + j + 3] * inp[j + 3]; }
      for (; j < nIn; j++) s0 += w[base + j] * inp[j];
      outBuf[o] = Math.tanh((s0 + s1) + (s2 + s3));
    }
    p = bOff + nOut; inp = outBuf; nIn = nOut;
  }
  return inp;
}
let fwd = forward;
export const setFast = (fast: boolean) => { fwd = fast ? forwardFast : forward; };

export function toJSON(sizes: number[], w: Float64Array) {
  const layers: { weights: number[][]; biases: number[] }[] = []; let p = 0;
  for (let l = 1; l < sizes.length; l++) {
    const nIn = sizes[l - 1], nOut = sizes[l]; const weights: number[][] = [];
    for (let o = 0; o < nOut; o++) weights.push(Array.from(w.subarray(p + o * nIn, p + (o + 1) * nIn)));
    p += nOut * nIn; const biases = Array.from(w.subarray(p, p + nOut)); p += nOut;
    layers.push({ weights, biases });
  }
  return { layers };
}
export function fromJSON(j: { layers: { weights: number[][]; biases: number[] }[] }) {
  const sizes = [j.layers[0].weights[0].length, ...j.layers.map(l => l.biases.length)];
  const w = new Float64Array(paramCount(sizes)); let p = 0;
  for (const l of j.layers) { for (const row of l.weights) for (const v of row) w[p++] = v; for (const b of l.biases) w[p++] = b; }
  return { sizes, w };
}

const cl = (v: number) => Math.max(-1, Math.min(1, v));
function observe(bx: number, by: number, bvx: number, bvy: number, ba: number, bo: number, ox: number, oy: number, ovx: number, ovy: number, oa: number, radius: number, time: number, o: Float64Array): number {
  const c = Math.cos(ba), s = Math.sin(ba), d = Math.hypot(bx, by);
  const centre = Math.atan2(-by, -bx) - ba;
  const dx = ox - bx, dy = oy - by;
  const bearing = Math.atan2(dy, dx) - ba;
  const vx = ovx - bvx, vy = ovy - bvy;
  o[0] = cl((bvx * c + bvy * s) / 5); o[1] = cl((-bvx * s + bvy * c) / 5); o[2] = cl(bo / 10); o[3] = cl((radius - d) / RULES.radius);
  o[4] = cl(d > 1e-9 ? Math.sin(centre) : 0); o[5] = cl(d > 1e-9 ? Math.cos(centre) : 0);
  o[6] = cl(Math.hypot(dx, dy) / 10); o[7] = cl(Math.sin(bearing)); o[8] = cl(Math.cos(bearing));
  o[9] = cl((vx * c + vy * s) / 10); o[10] = cl((-vx * s + vy * c) / 10); o[11] = cl(Math.sin(oa - ba)); o[12] = cl(Math.cos(oa - ba));
  o[13] = cl(radius / RULES.radius); o[14] = cl(1 - time / RULES.duration);
  return d;
}

export type MatchOut = { winner: number; tick: number; startTick: number; adv: number; steps: number; dng0: number; dng1: number; endAdv: number; x0: number; y0: number; x1: number; y1: number };
export const newOut = (): MatchOut => ({ winner: -1, tick: 0, startTick: 0, adv: 0, steps: 0, dng0: 0, dng1: 0, endAdv: 0, x0: 0, y0: 0, x1: 0, y1: 0 });
const obs0 = new Float64Array(15), obs1 = new Float64Array(15);
const MAX_TICK = RULES.duration * RULES.hz;

/**
 * mode 0: official start (identical to Simulation). mode 1: official geometry with much wider noise, often a later clock.
 * mode 2: random positions/headings/velocities at a random time. noisyBot (0/1/-1) gets random action
 * bursts with per-decision start probability noiseP.
 */
export function runMatch(A: Actor, B: Actor, seed: number, mode: number, noisyBot: number, noiseP: number, out: MatchOut) {
  const rng = random(seed);
  let x0 = 0, y0 = 0, vx0 = 0, vy0 = 0, an0 = 0, om0 = 0, x1 = 0, y1 = 0, vx1 = 0, vy1 = 0, an1 = 0, om1 = 0, tick = 0;
  if (mode === 0) {
    const a0 = Math.PI + 0 * 2 * Math.PI / 2, a1 = Math.PI + 1 * 2 * Math.PI / 2, r = 3.2;
    x0 = Math.cos(a0) * r + (rng() - .5) * .16; y0 = Math.sin(a0) * r + (rng() - .5) * .16; an0 = a0 + Math.PI + (rng() - .5) * .18;
    x1 = Math.cos(a1) * r + (rng() - .5) * .16; y1 = Math.sin(a1) * r + (rng() - .5) * .16; an1 = a1 + Math.PI + (rng() - .5) * .18;
  } else if (mode === 1) {
    const a0 = Math.PI, a1 = 2 * Math.PI;
    if (rng() >= 0.4) tick = 3 * Math.floor(rng() * 600); // 60%: start later (0-30 s) so the shrink phase comes sooner
    const r0 = 3.2 + (rng() - .5) * 1.6, r1 = 3.2 + (rng() - .5) * 1.6;
    x0 = Math.cos(a0) * r0 + (rng() - .5) * 1.0; y0 = Math.sin(a0) * r0 + (rng() - .5) * 1.0; an0 = a0 + Math.PI + (rng() - .5) * 1.4;
    x1 = Math.cos(a1) * r1 + (rng() - .5) * 1.0; y1 = Math.sin(a1) * r1 + (rng() - .5) * 1.0; an1 = a1 + Math.PI + (rng() - .5) * 1.4;
  } else {
    tick = 3 * Math.floor(rng() * 800);
    const R0 = ringRadius(tick / RULES.hz) * 0.85;
    let rr = R0 * Math.sqrt(rng()), ph = 2 * Math.PI * rng();
    x0 = rr * Math.cos(ph); y0 = rr * Math.sin(ph);
    for (let k = 0; k < 30; k++) { rr = R0 * Math.sqrt(rng()); ph = 2 * Math.PI * rng(); x1 = rr * Math.cos(ph); y1 = rr * Math.sin(ph); if (Math.hypot(x1 - x0, y1 - y0) >= 0.95) break; }
    if (Math.hypot(x1 - x0, y1 - y0) < 0.95) { x0 = -0.6; y0 = 0; x1 = 0.6; y1 = 0; }
    an0 = 2 * Math.PI * rng(); an1 = 2 * Math.PI * rng();
    const f0 = -1 + 5 * rng(), f1 = -1 + 5 * rng();
    vx0 = f0 * Math.cos(an0); vy0 = f0 * Math.sin(an0); vx1 = f1 * Math.cos(an1); vy1 = f1 * Math.sin(an1);
    om0 = (rng() - .5) * 6; om1 = (rng() - .5) * 6;
  }
  out.startTick = tick; const dngFrom = tick + 120;
  let radius: number = tick === 0 ? RULES.radius : ringRadius(tick / RULES.hz);
  const dt = 1 / (RULES.hz * RULES.substeps), inertia = .5 * RULES.botRadius ** 2, diam = RULES.botRadius * 2;
  const diamHi2 = (diam + 1e-9) * (diam + 1e-9);
  let l0 = 0, r0 = 0, l1 = 0, r1 = 0, force0 = 0, torq0 = 0, force1 = 0, torq1 = 0;
  let advSum = 0, steps = 0, winner = -1, burst = 0, bl = 0, br = 0, dng0 = 0, dng1 = 0;
  for (;;) {
    if (tick % 3 === 0) {
      const time = tick / RULES.hz;
      const d0 = observe(x0, y0, vx0, vy0, an0, om0, x1, y1, vx1, vy1, an1, radius, time, obs0);
      const d1 = observe(x1, y1, vx1, vy1, an1, om1, x0, y0, vx0, vy0, an0, radius, time, obs1);
      if (A.w !== null) { const o = fwd(A.sizes!, A.w, obs0); l0 = o[0]; r0 = o[1]; } else { const a = A.fn!(obs0 as unknown as number[]); l0 = a[0]; r0 = a[1]; }
      if (B.w !== null) { const o = fwd(B.sizes!, B.w, obs1); l1 = o[0]; r1 = o[1]; } else { const a = B.fn!(obs1 as unknown as number[]); l1 = a[0]; r1 = a[1]; }
      if (noisyBot >= 0) {
        if (burst > 0) { burst--; if (noisyBot === 0) { l0 = bl; r0 = br; } else { l1 = bl; r1 = br; } }
        else if (rng() < noiseP) { burst = 3 + Math.floor(rng() * 10); bl = rng() * 2 - 1; br = rng() * 2 - 1; }
      }
      l0 = cl(l0); r0 = cl(r0); l1 = cl(l1); r1 = cl(r1);
      force0 = (l0 + r0) * RULES.motor; torq0 = (r0 - l0) * RULES.motor * RULES.wheelBase / 2 / inertia;
      force1 = (l1 + r1) * RULES.motor; torq1 = (r1 - l1) * RULES.motor * RULES.wheelBase / 2 / inertia;
      advSum += (d1 - d0) / radius; steps++;
      if (tick >= dngFrom) { if (d0 > dng0 * radius) dng0 = d0 / radius; if (d1 > dng1 * radius) dng1 = d1 / radius; }
    }
    for (let sub = 0; sub < RULES.substeps; sub++) {
      {
        const c = Math.cos(an0), s = Math.sin(an0), f = vx0 * c + vy0 * s, l = -vx0 * s + vy0 * c;
        vx0 += (c * (force0 - RULES.drag * f) + s * RULES.lateralDrag * l) * dt; vy0 += (s * (force0 - RULES.drag * f) - c * RULES.lateralDrag * l) * dt;
        om0 += (torq0 - RULES.angularDrag * om0) * dt; x0 += vx0 * dt; y0 += vy0 * dt; an0 += om0 * dt;
      }
      {
        const c = Math.cos(an1), s = Math.sin(an1), f = vx1 * c + vy1 * s, l = -vx1 * s + vy1 * c;
        vx1 += (c * (force1 - RULES.drag * f) + s * RULES.lateralDrag * l) * dt; vy1 += (s * (force1 - RULES.drag * f) - c * RULES.lateralDrag * l) * dt;
        om1 += (torq1 - RULES.angularDrag * om1) * dt; x1 += vx1 * dt; y1 += vy1 * dt; an1 += om1 * dt;
      }
      const dx = x1 - x0, dy = y1 - y0;
      if (dx * dx + dy * dy < diamHi2) {
        const d = Math.hypot(dx, dy);
        if (d < diam) {
          const nx = d > 1e-9 ? dx / d : 1, ny = d > 1e-9 ? dy / d : 0; const correction = (diam - d) / 2;
          x0 -= nx * correction; y0 -= ny * correction; x1 += nx * correction; y1 += ny * correction;
          const rel = (vx1 - vx0) * nx + (vy1 - vy0) * ny;
          if (rel < 0) {
            const impulse = -rel * 1.05 / 2; vx0 -= nx * impulse; vy0 -= ny * impulse; vx1 += nx * impulse; vy1 += ny * impulse;
            const tangent = (vx1 - vx0) * -ny + (vy1 - vy0) * nx - (om0 + om1) * RULES.botRadius;
            const jt = Math.max(-.25 * impulse, Math.min(.25 * impulse, -tangent / (2 + 2 * RULES.botRadius ** 2 / inertia)));
            vx0 += ny * jt; vy0 -= nx * jt; vx1 -= ny * jt; vy1 += nx * jt; om0 -= RULES.botRadius * jt / inertia; om1 -= RULES.botRadius * jt / inertia;
          }
        }
      }
    }
    tick++; radius = ringRadius(tick / RULES.hz);
    const rlo = radius - 1e-9, rlo2 = rlo * rlo;
    let out0 = false, out1 = false;
    if (x0 * x0 + y0 * y0 > rlo2) out0 = Math.hypot(x0, y0) > radius;
    if (x1 * x1 + y1 * y1 > rlo2) out1 = Math.hypot(x1, y1) > radius;
    if (out0 || out1) { winner = out0 && out1 ? -1 : out0 ? 1 : 0; break; }
    if (tick >= MAX_TICK) break;
  }
  out.winner = winner; out.tick = tick; out.adv = advSum; out.steps = steps; out.dng0 = dng0; out.dng1 = dng1; out.endAdv = cl((Math.hypot(x1, y1) - Math.hypot(x0, y0)) / radius); out.x0 = x0; out.y0 = y0; out.x1 = x1; out.y1 = y1;
}
