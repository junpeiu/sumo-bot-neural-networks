/** Allocation-free 2-bot copy of src/simulation.ts (parity-checked against it by parity.ts). State: 13 doubles per env. */
export const STATE = 13; // bot0 x,y,vx,vy,angle,omega ; bot1 same ; tick
const HZ = 60, SUB = 4, DUR = 45, RAD = 5, FIN = 1.75, BR = .43, MOTOR = 6, DRAG = 2.4, LAT = 9, WB = .64, AD = 2.5;
const DT = 1 / (HZ * SUB), INERTIA = .5 * BR ** 2, DIAM = BR * 2, JD = 2 + 2 * BR ** 2 / INERTIA;
export const ringRadius = (t: number) => RAD - (RAD - FIN) * Math.max(0, Math.min(1, (t - 30) / 15));
export function mulberry(seed: number) { let a = seed >>> 0; return () => { a += 0x6D2B79F5; let t = a; t = Math.imul(t ^ t >>> 15, t | 1); t ^= t + Math.imul(t ^ t >>> 7, t | 61); return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
export function resetOfficial(S: Float64Array, o: number, seed: number) {
  const r = mulberry(seed);
  for (let id = 0; id < 2; id++) { const a = Math.PI + id * 2 * Math.PI / 2, q = o + id * 6; S[q] = Math.cos(a) * 3.2 + (r() - .5) * .16; S[q + 1] = Math.sin(a) * 3.2 + (r() - .5) * .16; S[q + 2] = 0; S[q + 3] = 0; S[q + 4] = a + Math.PI + (r() - .5) * .18; S[q + 5] = 0; }
  S[o + 12] = 0;
}
/** Anywhere, any heading, any speed, any clock: covers states that only an unfamiliar opponent would create. */
export function resetRandom(S: Float64Array, o: number, seed: number) {
  const r = mulberry(seed); r(); const tick = r() < .5 ? 0 : 3 * Math.floor(r() * 860), R = ringRadius(tick / HZ), close = r() < .6, lock = close && r() < .4;
  for (;;) {
    for (let id = 0; id < 2; id++) {
      const q = o + id * 6;
      if (id === 1 && close) { const t = r() * 2 * Math.PI, d = .87 + r() * .8; S[q] = S[o] + Math.cos(t) * d; S[q + 1] = S[o + 1] + Math.sin(t) * d; }
      else { const t = r() * 2 * Math.PI, d = Math.sqrt(r()) * R * .95; S[q] = Math.cos(t) * d; S[q + 1] = Math.sin(t) * d; }
      const v = r() * 3.5, h = r() * 2 * Math.PI; S[q + 4] = r() * 2 * Math.PI; S[q + 2] = Math.cos(h) * v; S[q + 3] = Math.sin(h) * v; S[q + 5] = (r() - .5) * 16;
    }
    if (lock) { // face to face, nearly touching, slow: the head-on pushing deadlock that has to be broken to win
      const h = Math.atan2(S[o + 7] - S[o + 1], S[o + 6] - S[o]), v = r() * 1.5; for (let id = 0; id < 2; id++) { const q = o + id * 6, w = h + id * Math.PI + (r() - .5) * .8; S[q + 4] = w; S[q + 2] = Math.cos(w) * v; S[q + 3] = Math.sin(w) * v; S[q + 5] = (r() - .5) * 3; }
    }
    if (Math.hypot(S[o] - S[o + 6], S[o + 1] - S[o + 7]) > DIAM && Math.hypot(S[o + 6], S[o + 7]) < R * .96) break;
  }
  S[o + 12] = tick;
}
/** One 20 Hz decision (3 ticks). Returns 0 running, 1 bot0 wins, 2 bot1 wins, 3 draw. */
export function step(S: Float64Array, o: number, l0: number, r0: number, l1: number, r1: number): number {
  let ax = S[o], ay = S[o + 1], avx = S[o + 2], avy = S[o + 3], aa = S[o + 4], aw = S[o + 5], bx = S[o + 6], by = S[o + 7], bvx = S[o + 8], bvy = S[o + 9], ba = S[o + 10], bw = S[o + 11], tick = S[o + 12], res = 0;
  const f0 = (l0 + r0) * MOTOR, f1 = (l1 + r1) * MOTOR, t0 = (r0 - l0) * MOTOR * WB / 2 / INERTIA, t1 = (r1 - l1) * MOTOR * WB / 2 / INERTIA;
  for (let k = 0; k < 3 && res === 0; k++) {
    for (let s4 = 0; s4 < SUB; s4++) {
      let c = Math.cos(aa), s = Math.sin(aa), f = avx * c + avy * s, l = -avx * s + avy * c;
      avx += (c * (f0 - DRAG * f) + s * LAT * l) * DT; avy += (s * (f0 - DRAG * f) - c * LAT * l) * DT; aw += (t0 - AD * aw) * DT; ax += avx * DT; ay += avy * DT; aa += aw * DT;
      c = Math.cos(ba); s = Math.sin(ba); f = bvx * c + bvy * s; l = -bvx * s + bvy * c;
      bvx += (c * (f1 - DRAG * f) + s * LAT * l) * DT; bvy += (s * (f1 - DRAG * f) - c * LAT * l) * DT; bw += (t1 - AD * bw) * DT; bx += bvx * DT; by += bvy * DT; ba += bw * DT;
      const dx = bx - ax, dy = by - ay, d2 = dx * dx + dy * dy;
      if (d2 >= DIAM * DIAM) continue;
      const d = Math.sqrt(d2), nx = d > 1e-9 ? dx / d : 1, ny = d > 1e-9 ? dy / d : 0, co = (DIAM - d) / 2;
      ax -= nx * co; ay -= ny * co; bx += nx * co; by += ny * co;
      const rel = (bvx - avx) * nx + (bvy - avy) * ny;
      if (rel < 0) {
        const im = -rel * 1.05 / 2; avx -= nx * im; avy -= ny * im; bvx += nx * im; bvy += ny * im;
        const tg = (bvx - avx) * -ny + (bvy - avy) * nx - (aw + bw) * BR; const jt = Math.max(-.25 * im, Math.min(.25 * im, -tg / JD));
        avx += ny * jt; avy -= nx * jt; bvx -= ny * jt; bvy += nx * jt; aw -= BR * jt / INERTIA; bw -= BR * jt / INERTIA;
      }
    }
    tick++;
    const R = ringRadius(tick / HZ), oa = ax * ax + ay * ay > R * R, ob = bx * bx + by * by > R * R;
    if (oa || ob) res = oa && ob ? 3 : oa ? 2 : 1; else if (tick >= DUR * HZ) res = 3;
  }
  S[o] = ax; S[o + 1] = ay; S[o + 2] = avx; S[o + 3] = avy; S[o + 4] = aa; S[o + 5] = aw; S[o + 6] = bx; S[o + 7] = by; S[o + 8] = bvx; S[o + 9] = bvy; S[o + 10] = ba; S[o + 11] = bw; S[o + 12] = tick;
  return res;
}
const cl = (v: number) => v > 1 ? 1 : v < -1 ? -1 : v;
/** The 15 official sensors for `side`, plus [15] = opponent spin (critic only). */
export function observe(S: Float64Array, o: number, side: number, out: Float64Array) {
  const p = o + side * 6, q = o + (1 - side) * 6, x = S[p], y = S[p + 1], vx = S[p + 2], vy = S[p + 3], an = S[p + 4], c = Math.cos(an), s = Math.sin(an), d = Math.sqrt(x * x + y * y), t = S[o + 12] / HZ, R = ringRadius(t);
  const dx = S[q] - x, dy = S[q + 1] - y, D = Math.sqrt(dx * dx + dy * dy), rx = S[q + 2] - vx, ry = S[q + 3] - vy, da = S[q + 4] - an;
  out[0] = cl((vx * c + vy * s) / 5); out[1] = cl((-vx * s + vy * c) / 5); out[2] = cl(S[p + 5] / 10); out[3] = cl((R - d) / RAD);
  out[4] = d > 1e-9 ? (-y * c + x * s) / d : 0; out[5] = d > 1e-9 ? (-x * c - y * s) / d : 0; out[6] = cl(D / 10); out[7] = (dy * c - dx * s) / D; out[8] = (dx * c + dy * s) / D;
  out[9] = cl((rx * c + ry * s) / 10); out[10] = cl((-rx * s + ry * c) / 10); out[11] = Math.sin(da); out[12] = Math.cos(da); out[13] = R / RAD; out[14] = 1 - t / DUR; out[15] = cl(S[q + 5] / 10);
}
const steer = (s: number, c: number, th: number, a: Float32Array, i: number) => { const t = cl(Math.atan2(s, c) * 1.25), d = th * Math.max(0, c); a[i] = cl(d - t); a[i + 1] = cl(d + t); };
/** The four practice bots: 0 Dummy, 1 Charger, 2 Circler, 3 Guardian. */
export function practice(k: number, o: Float64Array, a: Float32Array, i: number) {
  if (k === 0) { a[i] = 0; a[i + 1] = 0; }
  else if (k === 1) steer(o[7], o[8], 1, a, i);
  else if (k === 2) { if (o[3] < .17) steer(o[4], o[5], 1, a, i); else if (o[6] < .23 || o[14] < .5) steer(o[7], o[8], 1, a, i); else steer(o[5], -o[4], .78, a, i); }
  else if (o[3] < .2) steer(o[4], o[5], 1, a, i); else steer(o[7], o[8], 1, a, i);
}
