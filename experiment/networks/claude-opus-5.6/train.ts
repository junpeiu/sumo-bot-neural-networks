/**
 * League PPO for robot sumo. Every worker runs this same program in lock-step (SPMD) over one shared WASM memory.
 * node train.ts --minutes 90 --out runs/official
 */
import { Worker, isMainThread, workerData, threadId } from 'node:worker_threads';
import { appendFileSync, mkdirSync, writeFileSync } from 'node:fs';
import { makeMemory, kernels } from './kernels.ts';
import { Net, COBS, ROW, OBS, OFF, SC } from './net.ts';
import * as F from './fastsim.ts';

const arg = (k: string, d: string) => { const i = process.argv.indexOf('--' + k); return i < 0 ? d : process.argv[i + 1]; };
type Cfg = { minutes: number; selectMinutes: number; out: string; workers: number; hidden: number[]; chidden: number[]; seed: number; chunks: number; mb: number; epochs: number; gamma0: number; gamma1: number; ent: number; kl: number; league: number; shape: number; shapeEnd: number; draw: number; boot: number; draw1: number; stallSteps: number };
const PAGES = 12000;
if (isMainThread) {
  const cfg: Cfg = { minutes: +arg('minutes', '90'), selectMinutes: +arg('select', '5'), out: arg('out', 'runs/dev'), workers: +arg('workers', '10'), hidden: arg('hidden', '128,128').split(',').map(Number), chidden: arg('chidden', '128,128').split(',').map(Number), seed: +arg('seed', '840000001'), chunks: +arg('chunks', '64'), mb: +arg('mb', '8192'), epochs: +arg('epochs', '3'), gamma0: +arg('gamma0', '0.985'), gamma1: +arg('gamma1', '0.995'), ent: +arg('ent', '0.005'), kl: +arg('kl', '0.01'), shape: +arg('shape', '1'), shapeEnd: +arg('shapeEnd', '0.15'), draw: +arg('draw', '0.9'), boot: +arg('boot', '0.2'), draw1: +arg('draw1', '0.3'), stallSteps: +arg('stallSteps', '80'), league: +arg('league', '1') };
  mkdirSync(cfg.out, { recursive: true }); writeFileSync(cfg.out + '/log.txt', ''); writeFileSync(cfg.out + '/config.json', JSON.stringify({ ...cfg, started: new Date().toISOString() }, null, 1));
  const memory = makeMemory(PAGES), t0 = Date.now();
  let left = cfg.workers; for (let id = 0; id < cfg.workers; id++) new Worker(new URL(import.meta.url), { workerData: { id, memory, cfg, t0 } }).on('error', e => { console.error(e); appendFileSync(cfg.out + '/log.txt', 'ERROR ' + e.stack + '\n'); process.exit(1); }).on('exit', () => { if (!--left) console.log('finished', ((Date.now() - t0) / 60000).toFixed(2), 'min'); });
} else main();

function main() {
  const { id, memory, cfg, t0 } = workerData as { id: number; memory: WebAssembly.Memory; cfg: Cfg; t0: number };
  const K = kernels(memory, PAGES), buf = memory.buffer, f = new Float32Array(buf), NW = cfg.workers;
  let top = 64; const alloc = (floats: number) => { const o = top; top += (floats + 31) & ~31; if (top * 4 > buf.byteLength) throw Error('out of memory'); return o; };
  const f64 = (n: number) => new Float64Array(buf, alloc(n * 2) * 4, n), i32 = (n: number) => new Int32Array(buf, alloc(n) * 4, n);
  // ---------- synchronisation ----------
  const sync = i32(64); // 0 generation, 1 arrived, 2 task counter, 16 start-seed counter
  const barrier = () => {
    const g = Atomics.load(sync, 0);
    if (Atomics.add(sync, 1, 1) === NW - 1) { Atomics.store(sync, 2, 0); Atomics.store(sync, 1, 0); Atomics.add(sync, 0, 1); Atomics.notify(sync, 0); return; }
    for (let i = 0; i < 3000; i++) if (Atomics.load(sync, 0) !== g) return;
    while (Atomics.load(sync, 0) === g) Atomics.wait(sync, 0, g, 1000);
  };
  const serial = (fn: () => void) => { barrier(); if (id === 0) fn(); barrier(); };
  const pfor = (n: number, fn: (i: number) => void) => { barrier(); for (let i; (i = Atomics.add(sync, 2, 1)) < n;) fn(i); barrier(); };
  // ---------- randomness ----------
  let xs = (cfg.seed ^ Math.imul(id + 1, 0x9E3779B1)) | 1; const rnd = () => { xs ^= xs << 13; xs ^= xs >>> 17; xs ^= xs << 5; return (xs >>> 0) / 4294967296; }; for (let i = 0; i < 20; i++) rnd();
  let spare = NaN; const gauss = () => { if (spare === spare) { const v = spare; spare = NaN; return v; } const r = Math.sqrt(-2 * Math.log(rnd() + 1e-12)), a = 2 * Math.PI * rnd(); spare = r * Math.sin(a); return r * Math.cos(a); };
  // ---------- memory ----------
  const T = 64, N = 32, NC = cfg.chunks, SLAB = T * N, NL = 3, POOL = 48, B = 256;
  const A = new Net([OBS, ...cfg.hidden, 2], true), C = new Net([COBS, ...cfg.chidden, 1], false), PA = A.size + 4, PC = C.size, PT = PA + PC; // logstd is at A.size
  const th = alloc(PT * NL), ema = alloc(PA * NL), m1 = alloc(PT * NL), m2 = alloc(PT * NL), grad = alloc(PT), wg = alloc(PT * NW), pool = alloc(PA * POOL), cand = alloc(PA * 40), tr = alloc(A.tsize + C.tsize);
  const rows = alloc(NC * 2 * SLAB * ROW), env = f64(NC * N * F.STATE), startT = i32(NC * N), anc = f64(NC * N * 5), cc = i32(NC * 8), order = i32(NL * NC * 2 * SLAB), ctl = f64(64), cs = f64(NC * 16), wst = f64(NW * 16), poolWr = f64(POOL * NL), poolMeta = i32(POOL * 2), scrWr = f64(NL * 4);
  const maxB = 512, ws = alloc(0) + 0; void ws;
  const allWs = alloc(NW * 2 * Math.max(A.actFloats(maxB), C.actFloats(maxB))), wsz = Math.max(A.actFloats(maxB), C.actFloats(maxB)), W1 = allWs + id * 2 * wsz, W2 = W1 + wsz;
  const allX = alloc(NW * maxB * ROW), X = allX + id * maxB * ROW;
  const evalRes = f64(8192);
  const CT = { stop: 0, gamma: 1, shape: 2, ent: 3, clip: 4, nmb: 5, off: 6, official: 7, lr: 8 /*..10*/, n: 12 /*..14*/, step: 16 /*..18*/, mean: 20 /*..*/, std: 24, emaDecay: 28, lamb: 29, stall: 30 };
  const TH = (l: number) => th + l * PT, EMA = (l: number) => ema + l * PA, POOLT = (k: number) => pool + k * PA;
  const start = 840000000, el = () => (Date.now() - t0) / 60000, trainMin = cfg.minutes - cfg.selectMinutes;
  const nextSeed = () => start + (Atomics.add(sync, 16, 1) >>> 0) % 10000000;
  const log = (s: string) => { const l = `[${el().toFixed(2)}m] ${s}`; console.log(l); appendFileSync(cfg.out + '/log.txt', l + '\n'); };
  const ob = new Float64Array(16), act = new Float32Array(N * 4), raw = new Float64Array(16);
  const resetEnv = (c: number, e: number) => { const o = (c * N + e) * F.STATE, off = rnd() < ctl[CT.official]; if (off) F.resetOfficial(env, o, nextSeed()); else F.resetRandom(env, o, nextSeed()); startT[c * N + e] = off ? 1 : 0; anchor(c * N + e); };
  /** Stall detector: true when neither robot has moved half a metre for `stallSteps` decisions (a head-on lock). */
  const anchor = (i: number) => { const o = i * F.STATE, a = i * 5; anc[a] = env[o]; anc[a + 1] = env[o + 1]; anc[a + 2] = env[o + 6]; anc[a + 3] = env[o + 7]; anc[a + 4] = 0; };
  const stalled = (i: number) => { const o = i * F.STATE, a = i * 5; if (Math.hypot(env[o] - anc[a], env[o + 1] - anc[a + 1]) > .5 || Math.hypot(env[o + 6] - anc[a + 2], env[o + 7] - anc[a + 3]) > .5) { anchor(i); return false; } return ++anc[a + 4] > cfg.stallSteps; };
  /** Potential for one side: opponent far out (good), self far out (mildly bad), close to and facing the opponent (good). Faded to zero during training. */
  const pot = (o: number, side: number) => { const p = o + side * 6, q = o + (1 - side) * 6, dx = env[q] - env[p], dy = env[q + 1] - env[p + 1], D = Math.hypot(dx, dy) + 1e-9;
    return (Math.hypot(env[q], env[q + 1]) - .3 * Math.hypot(env[p], env[p + 1]) - .4 * D) / 5 + .1 * (dx * Math.cos(env[p + 4]) + dy * Math.sin(env[p + 4])) / D; };
  // chunk config: 0 learner A, 1 opponent type (0 learner live, 1 pool, 2 practice, 3 EMA of learner), 2 index, 3 noise on frozen opponent
  function draw(c: number) {
    const o = c * 8, u = c / NC, r = rnd(), p = Math.min(1, el() / trainMin);
    const pick = (l: number, only: number) => { // prioritised by how badly learner l does
      let s = 0; const w: number[] = []; for (let k = 0; k < POOL; k++) { const v = poolMeta[k * 2] && (only < 0 || poolMeta[k * 2 + 1] === only) ? (1 - poolWr[l * POOL + k]) ** 2 + .03 : 0; w.push(v); s += v; }
      if (!s) return -1; let q = rnd() * s; for (let k = 0; k < POOL; k++) { q -= w[k]; if (q <= 0 && w[k]) return k; } return -1; };
    const scr = (l: number) => { let q = 0; for (let k = 0; k < 4; k++) q += 1.05 - scrWr[l * 4 + k]; q *= rnd(); for (let k = 0; k < 4; k++) { q -= 1.05 - scrWr[l * 4 + k]; if (q <= 0) return k; } return 3; };
    let a = 0, t = 0, k = 0;
    // bootstrap: mostly practice bots first (learn to win at all), fading into self-play and the league
    const boot = .75 * Math.max(0, Math.min(1, (cfg.boot - p) / (cfg.boot * .6)));
    if (cfg.league > 0 && rnd() < boot) { a = u < .55 ? 0 : u < .8 ? 1 : 2; t = 2; k = scr(a); }
    else if (cfg.league < 0) { t = 2; k = -cfg.league - 1; if (k > 3) k = (r * 4) | 0; }
    else if (cfg.league === 0) { if (u < .7) { } else if (u < .95) { t = 1; k = pick(0, -1); } else { t = 2; k = (r * 4) | 0; } }
    else if (u < .30) { } // main self-play
    else if (u < .40) { k = 1; } else if (u < .47) { k = 2; } // main v rival, main v exploiter (both learn)
    else if (u < .50) { t = 3; k = 1; }
    else if (u < .72) { if (p < .2 && r < .6) { t = 2; k = scr(0); } else { t = 1; k = pick(0, -1); } }
    else if (u < .80) { t = 2; k = scr(0); }
    else if (u < .87) { a = 1; k = 1; } else if (u < .91) { a = 1; if (p < .2) { t = 2; k = scr(1); } else { t = 1; k = pick(1, -1); } } else if (u < .93) { a = 1; t = 2; k = scr(1); }
    else { a = 2; t = 3; k = 0; } // exploiter v the deterministic averaged main bot, i.e. what would be deployed
    if (k < 0) { t = 0; k = a; }
    cc[o] = a; cc[o + 1] = t; cc[o + 2] = k; cc[o + 3] = rnd() < .3 ? 1 : 0;
    for (let e = 0; e < N; e++) resetEnv(c, e);
  }
  function putObs(o: number, side: number, r: number, flag: number) {
    F.observe(env, o, side, ob); for (let j = 0; j < 16; j++) f[r + j] = (ob[j] - OFF[j]) * SC[j]; for (let j = 16; j < 24; j++) f[r + j] = 0; f[r + 16 + flag] = 1;
  }
  const R0 = (c: number, side: number) => rows + (c * 2 + side) * SLAB * ROW;
  const rew = new Float32Array(SLAB), dn = new Uint8Array(SLAB), rew1 = new Float32Array(SLAB), vEnd = new Float32Array(N);
  function rollout(c: number, iter: number) {
    if (iter === 0 || (iter + c) % 15 === 0) draw(c);
    const la = cc[c * 8], bt = cc[c * 8 + 1], bk = cc[c * 8 + 2], noisy = cc[c * 8 + 3], two = bt === 0, g = ctl[CT.gamma], sh = ctl[CT.shape], stall = ctl[CT.stall], s0 = c * 16; cs.fill(0, s0, s0 + 16);
    const flagA = bt === 0 ? (bk === la ? 0 : 1) : bt === 1 ? 2 : bt === 3 ? 3 : 4 + bk, flagB = bk === la ? 0 : 1;
    const thB = bt === 0 ? TH(bk) : bt === 1 ? POOLT(bk) : bt === 3 ? EMA(bk) : 0;
    const sample = (t: number, thp: number, r0: number, col: number) => {
      const o = A.forward(K, f, thp, r0, ROW, N, W1), ls = f[thp + A.size], sd = Math.exp(ls);
      for (let e = 0; e < N; e++) { let lp = 0; for (let k = 0; k < 2; k++) { const n = gauss(), u = f[o + e * 4 + k] + sd * n; f[r0 + e * ROW + 24 + k] = u; lp -= .5 * n * n + ls; act[e * 4 + col + k] = Math.tanh(u); } f[r0 + e * ROW + 26] = lp; }
    };
    for (let t = 0; t < T; t++) {
      const ra = R0(c, 0) + t * N * ROW, rb = R0(c, 1) + t * N * ROW;
      for (let e = 0; e < N; e++) { const o = (c * N + e) * F.STATE; putObs(o, 0, ra + e * ROW, flagA); if (bt === 2) { F.observe(env, o, 1, raw); F.practice(bk, raw, act, e * 4 + 2); } else putObs(o, 1, rb + e * ROW, flagB); }
      sample(t, TH(la), ra, 0);
      if (two) sample(t, thB, rb, 2);
      else if (bt !== 2) { const o = A.forward(K, f, thB, rb, ROW, N, W1); for (let e = 0; e < N; e++) for (let k = 0; k < 2; k++) act[e * 4 + 2 + k] = Math.tanh(f[o + e * 4 + k] + (noisy ? .5 * gauss() : 0)); }
      for (let e = 0; e < N; e++) {
        const o = (c * N + e) * F.STATE, p0 = pot(o, 0), q0 = pot(o, 1), res = F.step(env, o, act[e * 4], act[e * 4 + 1], act[e * 4 + 2], act[e * 4 + 3]) || (stalled(c * N + e) ? 3 : 0), i = t * N + e;
        const z = res === 1 ? 1 : res === 2 ? -1 : 0, p1 = res ? 0 : pot(o, 0), q1 = res ? 0 : pot(o, 1); const dr = res === 3 ? stall : res ? 0 : stall * (1 - g); rew[i] = z - dr + sh * (g * p1 - p0); rew1[i] = -z - dr + sh * (g * q1 - q0); dn[i] = res ? 1 : 0;
        if (res) { if (startT[c * N + e]) { cs[s0 + (res === 1 ? 0 : res === 2 ? 1 : 2)]++; cs[s0 + 3] += env[o + 12] / 60; } resetEnv(c, e); }
      }
    }
    for (let side = 0; side < (two ? 2 : 1); side++) {
      const r0 = R0(c, side), thc = TH(side ? bk : la) + PA, rw = side ? rew1 : rew;
      for (let i = 0; i < SLAB; i += B) { const o = C.forward(K, f, thc, r0 + i * ROW, ROW, B, W1); for (let j = 0; j < B; j++) f[r0 + (i + j) * ROW + 29] = f[o + j * 4]; }
      for (let e = 0; e < N; e++) putObs((c * N + e) * F.STATE, side, X + e * ROW, side ? flagB : flagA);
      const o = C.forward(K, f, thc, X, ROW, N, W1); for (let e = 0; e < N; e++) vEnd[e] = f[o + e * 4];
      const gl = g * ctl[CT.lamb]; let sum = 0, sq = 0;
      for (let e = 0; e < N; e++) { let adv = 0, vn = vEnd[e]; for (let t = T - 1; t >= 0; t--) { const i = t * N + e, r = r0 + i * ROW, v = f[r + 29], nd = 1 - dn[i]; adv = rw[i] + g * vn * nd - v + gl * nd * adv; f[r + 27] = adv; f[r + 28] = adv + v; vn = v; sum += adv; sq += adv * adv; } }
      cs[s0 + 8 + side * 2] = sum; cs[s0 + 9 + side * 2] = sq;
    }
  }
  // ---------- learning ----------
  const mbRows = (l: number) => l * NC * 2 * SLAB;
  function gradTask(l: number, i: number) {
    const base = mbRows(l) + ctl[CT.off] + i * B, g = wg + id * PT, tht = TH(l), mean = ctl[CT.mean + l], isd = 1 / ctl[CT.std + l], clip = ctl[CT.clip], s = id * 16, inv = 1 / cfg.mb;
    for (let j = 0; j < B; j++) { const r = rows + order[base + j] * ROW; f.copyWithin(X + j * ROW, r, r + ROW); }
    let o = A.forward(K, f, tht, X, ROW, B, W1), d = W2 + (o - W1); const ls = f[tht + A.size], iv = Math.exp(-2 * ls); let gls = 0, kl = 0, cf = 0, vl = 0;
    for (let j = 0; j < B; j++) {
      const x = X + j * ROW, m0 = f[o + j * 4], m1_ = f[o + j * 4 + 1], e0 = f[x + 24] - m0, e1 = f[x + 25] - m1_, q = (e0 * e0 + e1 * e1) * iv, lr = -.5 * q - 2 * ls - f[x + 26], ratio = Math.exp(lr), ad = (f[x + 27] - mean) * isd;
      const clipped = ad > 0 ? ratio > 1 + clip : ratio < 1 - clip, w = clipped ? 0 : -ad * ratio * inv; kl += ratio - 1 - lr; if (clipped) cf++;
      const reg = (m: number) => .002 * inv * (m > 2.5 ? m - 2.5 : m < -2.5 ? m + 2.5 : 0);
      f[d + j * 4] = w * e0 * iv + reg(m0); f[d + j * 4 + 1] = w * e1 * iv + reg(m1_); f[d + j * 4 + 2] = 0; f[d + j * 4 + 3] = 0; gls += w * (q - 2) - 2 * ctl[CT.ent] * inv;
    }
    A.backward(K, tr, g, X, ROW, B, W1, W2); f[g + A.size] += gls;
    o = C.forward(K, f, tht + PA, X, ROW, B, W1); d = W2 + (o - W1);
    for (let j = 0; j < B; j++) { const x = X + j * ROW, e = f[o + j * 4] - f[x + 28]; vl += e * e; f[d + j * 4] = e * inv; f[d + j * 4 + 1] = 0; f[d + j * 4 + 2] = 0; f[d + j * 4 + 3] = 0; }
    C.backward(K, tr + A.tsize, g + PA, X, ROW, B, W1, W2);
    wst[s] += kl; wst[s + 1] += cf; wst[s + 2] += vl; wst[s + 3] += B;
  }
  function adam(l: number, part: number) {
    const o = part ? PA : 0, n = part ? PC : PA, net = part ? C : A, g = grad + o; net.symmetrize(f, g, .5);
    let s = 0; for (let i = 0; i < n; i++) s += f[g + i] * f[g + i]; const c = Math.min(1, .7 / (Math.sqrt(s) + 1e-8)), lr = part ? Math.max(ctl[CT.lr + l], 2e-4 * Math.min(1, ctl[CT.lr + l] / 5e-5)) : ctl[CT.lr + l];
    const st = ctl[CT.step + l] + 1, b1 = 1 - .9 ** st, b2 = 1 / (1 - .999 ** st), a = TH(l) + o, m = m1 + l * PT + o, v = m2 + l * PT + o;
    for (let i = 0; i < n; i++) { const q = f[g + i] * c, mi = f[m + i] = .9 * f[m + i] + .1 * q, vi = f[v + i] = .999 * f[v + i] + .001 * q * q; f[a + i] -= lr / b1 * mi / (Math.sqrt(vi * b2) + 1e-5); }
    if (part) C.transpose(f, a, tr + A.tsize); else { f[a + A.size] = Math.max(-2.3, Math.min(.7, f[a + A.size])); A.transpose(f, a, tr); }
  }
  function initLearner(l: number, from: number) {
    if (from < 0) { A.init(f, TH(l), gauss, .02); f[TH(l) + A.size] = -.2; C.init(f, TH(l) + PA, gauss, .1); }
    else { f.copyWithin(TH(l), TH(from), TH(from) + PT); f[TH(l) + A.size] = Math.max(-.5, f[TH(l) + A.size]); }
    f.fill(0, m1 + l * PT, m1 + (l + 1) * PT); f.fill(0, m2 + l * PT, m2 + (l + 1) * PT); ctl[CT.step + l] = 0; ctl[CT.lr + l] = 3e-4; f.copyWithin(EMA(l), TH(l), TH(l) + PA);
  }
  function addPool(src: number, l: number) {
    let k = -1; for (let i = 0; i < POOL && k < 0; i++) if (!poolMeta[i * 2]) k = i;
    if (k < 0) { let best = -1; for (let i = 0; i < POOL; i++) { const w = poolWr[i] + rnd() * .1; if (w > best) { best = w; k = i; } } }
    f.copyWithin(POOLT(k), src, src + PA); poolMeta[k * 2] = 1; poolMeta[k * 2 + 1] = l; for (let q = 0; q < NL; q++) poolWr[q * POOL + k] = .5;
    for (let c = 0; c < NC; c++) if (cc[c * 8 + 1] === 1 && cc[c * 8 + 2] === k) cs[c * 16 + 4] = 1;
  }
  // ---------- deterministic evaluation (development seeds) ----------
  const eS = new Float64Array(B * F.STATE);
  /** Score of A (averaged over the listed actors) v opponent, seeds [s0,s0+B/2), both sides. neg index = practice bot. */
  function duel(aa: number[], bb: number[] | number, s0: number): number {
    const live: number[] = []; for (let i = 0; i < B; i++) { F.resetOfficial(eS, i * F.STATE, 2540000000 + s0 + (i >> 1)); live.push(i); }
    const pa = new Float32Array(B * 2), pb = new Float32Array(B * 2); let score = 0;
    const run = (ths: number[], flip: number, out: Float32Array) => { for (let q = 0; q < live.length; q++) { F.observe(eS, live[q] * F.STATE, (live[q] & 1) ^ flip, ob); for (let j = 0; j < 15; j++) f[X + q * ROW + j] = (ob[j] - OFF[j]) * SC[j]; }
      out.fill(0); for (const t of ths) { const o = A.forward(K, f, t, X, ROW, live.length, W1); for (let q = 0; q < live.length; q++) { out[q * 2] += f[o + q * 4] / ths.length; out[q * 2 + 1] += f[o + q * 4 + 1] / ths.length; } } for (let q = 0; q < live.length * 2; q++) out[q] = Math.tanh(out[q]); };
    while (live.length) {
      run(aa, 0, pa); if (typeof bb === 'number') for (let q = 0; q < live.length; q++) { F.observe(eS, live[q] * F.STATE, (live[q] & 1) ^ 1, ob); F.practice(bb, ob, pb, q * 2); } else run(bb, 1, pb);
      let w = 0; for (let q = 0; q < live.length; q++) { const i = live[q], z = i & 1, l = z ? pb : pa, r = z ? pa : pb, res = F.step(eS, i * F.STATE, l[q * 2], l[q * 2 + 1], r[q * 2], r[q * 2 + 1]); if (!res) live[w++] = i; else score += res === 3 ? .5 : (res === 1) === (z === 0) ? 1 : 0; }
      live.length = w;
    }
    return score / B;
  }
  const save = (name: string, ths: number[]) => writeFileSync(`${cfg.out}/${name}.json`, JSON.stringify(A.export(f, ths)));
  // ---------- main loop ----------
  serial(() => { for (let l = 0; l < NL; l++) initLearner(l, -1); ctl[CT.official] = .5; log(`actor ${A.sizes.join('-')} (${A.size}) critic ${C.sizes.join('-')} (${C.size}) memory ${(top / 262144).toFixed(0)}MB workers ${NW}`); });
  const LN = cfg.league > 0 ? NL : 1; let nextSnap = trainMin / 45, nextReset = trainMin * .16, nextLog = 0, nextSave = trainMin / 12, resets = 0, samples = 0, nCand = 0; const agg = new Map<string, number[]>(); const lk = [0, 0, 0, 0, 0, 0, 0, 0, 0];
  const candAt = [.7, .76, .82, .87, .91, .94, .97, .985, 1.1];
  for (let iter = 0; ; iter++) {
    serial(() => {
      const p = Math.min(1, el() / trainMin); if (p >= 1) ctl[CT.stop] = 1;
      ctl[CT.gamma] = cfg.gamma0 + (cfg.gamma1 - cfg.gamma0) * Math.min(1, p / .5); ctl[CT.shape] = cfg.shape * Math.max(0, 1 - p / cfg.shapeEnd); ctl[CT.ent] = cfg.ent * (1 - .9 * p); ctl[CT.clip] = .2; ctl[CT.stall] = cfg.draw + (cfg.draw1 - cfg.draw) * Math.max(0, Math.min(1, (p - .3) / .6)); ctl[CT.lamb] = .95; ctl[CT.official] = .5 + .1 * p;
      if (cfg.league > 0 && el() > nextReset && p < .93) { nextReset += trainMin * .085; addPool(TH(2), 2); initLearner(2, resets++ % 3 === 2 ? 1 : 0); }
      if (el() > nextSnap) { nextSnap += trainMin / 45; addPool(EMA(0), 0); if (cfg.league > 0) addPool(EMA(1), 1); }
      if (p > candAt[nCand] && nCand < 8) { for (let l = 0; l < 2; l++) { f.copyWithin(cand + (nCand * 4 + l * 2) * PA, EMA(l), EMA(l) + PA); f.copyWithin(cand + (nCand * 4 + l * 2 + 1) * PA, TH(l), TH(l) + PA); } nCand++; }
      if (el() > nextSave) { nextSave += trainMin / 12; save(`main-${Math.round(p * 100)}`, [EMA(0)]); }
    });
    if (ctl[CT.stop]) break;
    pfor(NC, c => { if (cs[c * 16 + 4]) { draw(c); } rollout(c, iter); });
    serial(() => {
      const n = [0, 0, 0], sm = [0, 0, 0], sq = [0, 0, 0];
      for (let c = 0; c < NC; c++) {
        const l = [cc[c * 8], cc[c * 8 + 2]], bt = cc[c * 8 + 1], s = c * 16;
        for (let side = 0; side < (bt === 0 ? 2 : 1); side++) { const q = l[side], b = (c * 2 + side) * SLAB, o = mbRows(q) + n[q]; for (let i = 0; i < SLAB; i++) order[o + i] = b + i; n[q] += SLAB; sm[q] += cs[s + 8 + side * 2]; sq[q] += cs[s + 9 + side * 2]; }
        const w = cs[s], lo = cs[s + 1], d = cs[s + 2], t = w + lo + d; if (!t) continue;
        const key = 'MRE'[l[0]] + ['v' + 'MRE'[l[1]], '-pool', '-' + ['Dum', 'Chg', 'Cir', 'Grd'][l[1]], '-ema' + 'MRE'[l[1]]][bt]; const a = agg.get(key) ?? [0, 0, 0, 0]; a[0] += w; a[1] += lo; a[2] += d; a[3] += cs[s + 3]; agg.set(key, a);
        if (bt === 2) { const k = l[0] * 4 + l[1]; scrWr[k] += Math.min(.3, t * .01) * ((w + .5 * d) / t - scrWr[k]); }
        if (bt === 1) { const k = l[0] * POOL + l[1], h = Math.min(.3, t * .01); poolWr[k] += h * ((w + .5 * d) / t - poolWr[k]); }
      }
      for (let l = 0; l < NL; l++) { ctl[CT.n + l] = n[l]; samples += n[l]; ctl[CT.mean + l] = sm[l] / n[l]; ctl[CT.std + l] = Math.sqrt(Math.max(1e-8, sq[l] / n[l] - (sm[l] / n[l]) ** 2)); }
    });
    for (let l = 0; l < LN; l++) {
      const nmb = Math.max(1, Math.floor(ctl[CT.n + l] / cfg.mb)), tasks = Math.floor(cfg.mb / B); if (ctl[CT.n + l] < cfg.mb) continue;
      serial(() => { A.transpose(f, TH(l), tr); C.transpose(f, TH(l) + PA, tr + A.tsize); });
      for (let ep = 0; ep < cfg.epochs; ep++) {
        serial(() => { wst.fill(0); const o = mbRows(l), n = ctl[CT.n + l]; for (let i = n - 1; i > 0; i--) { const j = (rnd() * (i + 1)) | 0, v = order[o + i]; order[o + i] = order[o + j]; order[o + j] = v; } });
        for (let b = 0; b < nmb; b++) {
          f.fill(0, wg + id * PT, wg + (id + 1) * PT);
          serial(() => { ctl[CT.off] = b * cfg.mb; });
          pfor(tasks, i => gradTask(l, i));
          const SL = 16, sz = (Math.ceil(PT / SL) + 3) & ~3; pfor(SL, i => { const a = i * sz, n = Math.min(sz, PT - a); if (n <= 0) return; f.fill(0, grad + a, grad + a + n); for (let w = 0; w < NW; w++) K.add((grad + a) * 4, (wg + w * PT + a) * 4, n); });
          pfor(2, i => adam(l, i)); serial(() => { ctl[CT.step + l]++; });
        }
        serial(() => { let kl = 0, cf = 0, vl = 0, n = 0; for (let w = 0; w < NW; w++) { kl += wst[w * 16]; cf += wst[w * 16 + 1]; vl += wst[w * 16 + 2]; n += wst[w * 16 + 3]; } kl /= n; lk[l * 3] = kl; lk[l * 3 + 1] = cf / n; lk[l * 3 + 2] = vl / n;
          const p = Math.min(1, el() / trainMin), cap = 1e-3 * Math.min(1, (1 - p) / .5) + 1e-5, tgt = cfg.kl; let lr = ctl[CT.lr + l]; if (kl > 1.6 * tgt) lr /= 1.3; else if (kl < tgt / 1.6) lr *= 1.3; ctl[CT.lr + l] = Math.max(1e-5, Math.min(cap, lr)); });
      }
      serial(() => { const d = Math.min(.985, 1 - 1 / (iter + 2)); for (let i = 0; i < PA; i++) f[EMA(l) + i] = d * f[EMA(l) + i] + (1 - d) * f[TH(l) + i]; });
    }
    serial(() => { if (el() > nextLog) { nextLog = el() + Math.max(.25, trainMin / 90); log(`it ${iter} samples ${(samples / 1e6).toFixed(1)}M  ` + [...Array(LN).keys()].map(l => `${'MRE'[l]} kl ${lk[l * 3].toFixed(4)} cf ${lk[l * 3 + 1].toFixed(2)} v ${lk[l * 3 + 2].toFixed(4)} as ${ctl[CT.std + l].toFixed(3)} lr ${ctl[CT.lr + l].toExponential(1)} sd ${Math.exp(f[TH(l) + A.size]).toFixed(2)}`).join(' | ')); log('   ' + [...agg].sort().map(([k, a]) => { const t = a[0] + a[1] + a[2]; return `${k} ${((a[0] + a[2] / 2) / t * 100).toFixed(0)}%(d${(a[2] / t * 100).toFixed(0)},${(a[3] / t).toFixed(0)}s)`; }).join(' ')); agg.clear(); } });
  }
  // ---------- final selection: round-robin on development seeds ----------
  const actorsOf: { name: string; ths: number[] }[] = [], panel: { name: string; b: number[] | number }[] = [];
  serial(() => { log(`training stopped after ${samples} samples; selecting`); save('main-final', [EMA(0)]); ctl[CT.nmb] = nCand; });
  const nc = ctl[CT.nmb], CA = (i: number, l: number, r: number) => cand + (i * 4 + l * 2 + r) * PA;
  for (let l = 0; l < (cfg.league > 0 ? 2 : 1); l++) {
    const nm = 'MR'[l]; actorsOf.push({ name: nm + '-ema-end', ths: [EMA(l)] }, { name: nm + '-raw-end', ths: [TH(l)] });
    for (let i = Math.max(0, nc - (l ? 2 : 4)); i < nc; i++) actorsOf.push({ name: `${nm}-ema-${candAt[i]}`, ths: [CA(i, l, 0)] });
    if (nc >= 3) { actorsOf.push({ name: nm + '-ens2', ths: [EMA(l), CA(nc - 2, l, 0)] }, { name: nm + '-ens3', ths: [EMA(l), CA(nc - 1, l, 0), CA(nc - 3, l, 0)] }); }
  }
  for (const a of actorsOf) panel.push({ name: a.name, b: a.ths });
  const poolList: number[] = []; for (let k = 0; k < POOL; k++) if (poolMeta[k * 2]) poolList.push(k); poolList.sort((a, b) => poolWr[a] - poolWr[b]);
  for (const k of poolList.slice(0, 16)) panel.push({ name: `pool-${'MRE'[poolMeta[k * 2 + 1]]}${k}`, b: [POOLT(k)] });
  if (cfg.league > 0) panel.push({ name: 'E-ema-end', b: [EMA(2)] }, { name: 'E-raw-end', b: [TH(2)] });
  for (let k = 0; k < 4; k++) panel.push({ name: ['Dummy', 'Charger', 'Circler', 'Guardian'][k], b: k });
  panel.reverse(); // practice bots, exploiters and past versions first
  const nA = actorsOf.length, nP = panel.length, blocks = 3;
  serial(() => evalRes.fill(-1));
  pfor(nA * nP * blocks, i => { const b = Math.floor(i / (nA * nP)), a = i % nA, p = Math.floor(i / nA) % nP; if (el() > cfg.minutes - Math.min(.5, cfg.selectMinutes * .1)) return; evalRes[i] = duel(actorsOf[a].ths, panel[p].b, b * B / 2); });
  serial(() => {
    // only opponents that every candidate has met count, so a time cut-off can never favour one candidate
    const full = panel.map((_, pi) => actorsOf.every((_, ai) => evalRes[pi * nA + ai] >= 0)), nf = full.filter(Boolean).length; log(`selection: ${nA} candidates, ${nf}/${nP} opponents complete, ${evalRes.filter(v => v >= 0).length} blocks of ${B} games`);
    const table = actorsOf.map((a, ai) => { const s = panel.map((_, pi) => { let v = 0, n = 0; for (let b = 0; b < blocks; b++) { const e = evalRes[(b * nP + pi) * nA + ai]; if (e >= 0) { v += e; n++; } } return n ? v / n : 0; }); const sf = s.filter((_, i) => full[i]), mean = sf.reduce((x, y) => x + y, 0) / nf; const sorted = [...sf].sort((x, y) => x - y), low = sorted.slice(0, 5).reduce((x, y) => x + y, 0) / 5; return { name: a.name, ai, mean, low, score: mean + .5 * low, s }; }).sort((x, y) => y.score - x.score);
    for (const t of table) log(`${t.name.padEnd(12)} score ${t.score.toFixed(4)} mean ${t.mean.toFixed(4)} worst5 ${t.low.toFixed(4)}  practice ${t.s.slice(0, 4).map(v => v.toFixed(3)).join(' ')}`);
    writeFileSync(cfg.out + '/selection.json', JSON.stringify({ panel: panel.map(p => p.name), table }));
    save('bot', actorsOf[table[0].ai].ths); log(`selected ${table[0].name}; run ended`);
  });
}
