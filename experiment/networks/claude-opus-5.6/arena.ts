/** Round-robin between any plain bot.json files on development seeds. node arena.ts [--seeds 200] a.json b.json ... (practice bots are always added) */
import { readFileSync } from 'node:fs'; import { kernels, makeMemory } from './kernels.ts'; import * as F from './fastsim.ts';
const M = makeMemory(4000), K = kernels(M, 4000), f = new Float32Array(M.buffer); let top = 64;
type P = { name: string; practice: number; layers: { i: number; o: number; O: number; w: number; b: number }[] };
export function load(path: string): P { const j = JSON.parse(readFileSync(path, 'utf8')); let i = 15; const layers = j.layers.map((l: any) => { const o = l.biases.length, O = (o + 3) & ~3, w = top; top += i * O + 4; top = (top + 3) & ~3; const b = top; top += O; for (let r = 0; r < o; r++) { f[b + r] = l.biases[r]; for (let c = 0; c < i; c++) f[w + c * O + r] = l.weights[r][c]; } const q = { i, o, O, w, b }; i = o; return q; }); return { name: path.replace(/^runs\//, '').replace('.json', ''), practice: -1, layers }; }
export const practiceBots: P[] = ['Dummy', 'Charger', 'Circler', 'Guardian'].map((name, practice) => ({ name, practice, layers: [] }));
const MAXB = 1000, X = 6000000, ACT = 6100000, ob = new Float64Array(16), S = new Float64Array(MAXB * F.STATE);
export function duel(a: P, b: P, seed0: number, seeds: number) {
  const out = [new Float32Array(MAXB * 2), new Float32Array(MAXB * 2)], live: number[] = []; let w = 0, l = 0, d = 0, time = 0;
  for (let i = 0; i < seeds * 2; i++) { F.resetOfficial(S, i * F.STATE, seed0 + (i >> 1)); live.push(i); }
  const run = (p: P, flip: number, o: Float32Array) => {
    for (let q = 0; q < live.length; q++) { F.observe(S, live[q] * F.STATE, (live[q] & 1) ^ flip, ob); if (p.practice >= 0) F.practice(p.practice, ob, o, q * 2); else for (let j = 0; j < 15; j++) f[X + q * 16 + j] = ob[j]; }
    if (p.practice >= 0) return; let x = X, rs = 16, y = ACT; const n = live.length;
    for (const L of p.layers) { for (let r = 0; r < n; r++) f.copyWithin(y + r * L.O, L.b, L.b + L.O); K.gemm(n, L.i, L.O, x * 4, rs * 4, 4, L.w * 4, L.O * 4, y * 4, L.O * 4, 1); K.tanh(y * 4, y * 4, n * L.O); x = y; rs = L.O; y += n * L.O; }
    for (let r = 0; r < n; r++) { o[r * 2] = f[x + r * rs]; o[r * 2 + 1] = f[x + r * rs + 1]; } };
  while (live.length) { run(a, 0, out[0]); run(b, 1, out[1]); let k = 0;
    for (let q = 0; q < live.length; q++) { const i = live[q], z = i & 1, A = out[z], B = out[1 - z], r = F.step(S, i * F.STATE, A[q * 2], A[q * 2 + 1], B[q * 2], B[q * 2 + 1]); if (!r) { live[k++] = i; continue; } time += S[i * F.STATE + 12] / 60; if (r === 3) d++; else if ((r === 1) === (z === 0)) w++; else l++; } live.length = k; }
  return { w, l, d, score: (w + d / 2) / (seeds * 2), time: time / seeds / 2 };
}
if (process.argv[1]?.endsWith('arena.ts')) {
  const av = process.argv.slice(2), si = av.indexOf('--seeds'), seeds = si < 0 ? 200 : +av.splice(si, 2)[1], bots = av.map(load), all = [...bots, ...practiceBots];
  for (const a of bots) { const r = all.map(b => a === b ? null : duel(a, b, 2545000000, seeds)); const peer = r.slice(0, bots.length).filter(x => x), m = peer.length ? peer.reduce((s, x) => s + x!.score, 0) / peer.length : NaN;
    console.log(a.name.padEnd(22), 'peers', (m * 100).toFixed(1).padStart(5), '|', r.map((x, i) => x ? `${all[i].name.slice(0, 12)} ${(x.score * 100).toFixed(0)}(d${(x.d / seeds * 50).toFixed(0)},${x.time.toFixed(0)}s)` : '--').join(' ')); }
}
