/** Tiny WebAssembly SIMD assembler + the three kernels the trainer needs. No dependencies: bytes are emitted here. */
type Code = number[];
const leb = (n: number): Code => { const o: Code = []; n >>>= 0; do { let b = n & 127; n >>>= 7; if (n) b |= 128; o.push(b); } while (n); return o; };
const sleb = (n: number): Code => { const o: Code = []; for (;;) { const b = n & 127; n >>= 7; if ((n === 0 && !(b & 64)) || (n === -1 && (b & 64))) { o.push(b); return o; } o.push(b | 128); } };
const get = (i: number): Code => [0x20, ...leb(i)], set = (i: number): Code => [0x21, ...leb(i)];
const i32 = (n: number): Code => [0x41, ...sleb(n)];
const ADD = 0x6a, SUB = 0x6b, MUL = 0x6c, SHL = 0x74, LT = 0x48, GE = 0x4e;
const simd = (op: number): Code => [0xfd, ...leb(op)];
const vload = (off: number): Code => [...simd(0), 2, ...leb(off)], vsplat = (off: number): Code => [...simd(9), 2, ...leb(off)], vstore = (off: number): Code => [...simd(11), 2, ...leb(off)];
const FADD = simd(228), FSUB = simd(229), FMUL = simd(230), FDIV = simd(231), FMIN = simd(232), FMAX = simd(233), MADD = simd(261);
const vconst = (x: number): Code => { const b = [...new Uint8Array(new Float32Array([x, x, x, x]).buffer)]; return [...simd(12), ...b]; };
const incr = (l: number, by: Code): Code => [...get(l), ...by, ADD, ...set(l)];
/** while(cond) body */
const loop = (cond: Code, body: Code): Code => [0x02, 0x40, 0x03, 0x40, ...cond, 0x45, 0x0d, 1, ...body, 0x0c, 0, 0x0b, 0x0b];

function gemm(): { params: number; i: number; v: number; code: Code } {
  // params: 0 m,1 k,2 n,3 A,4 rsA,5 csA,6 B,7 ldb,8 C,9 ldc,10 acc  (strides in bytes)
  const [m, k, n, A, rs, cs, B, ldb, C, ldc, acc] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
  const j = 11, i = 12, p = 13, bp = 14, a0 = 15 /*..18*/, c0 = 19 /*..22*/; const V = 23; // v128: 16 acc, 4 b, 1 splat
  const bv = V + 16, sp = V + 20;
  const micro = (mr: number, nv: number): Code => {
    const o: Code = [];
    for (let r = 0; r < mr; r++) {
      o.push(...get(A), ...get(i), ...i32(r), ADD, ...get(rs), MUL, ADD, ...set(a0 + r));
      o.push(...get(C), ...get(i), ...i32(r), ADD, ...get(ldc), MUL, ADD, ...get(j), ...i32(2), SHL, ADD, ...set(c0 + r));
    }
    o.push(...get(B), ...get(j), ...i32(2), SHL, ADD, ...set(bp), ...get(k), ...set(p));
    o.push(...get(acc), 0x04, 0x40);
    for (let r = 0; r < mr; r++) for (let v = 0; v < nv; v++) o.push(...get(c0 + r), ...vload(v * 16), ...set(V + r * 4 + v));
    o.push(0x05);
    for (let r = 0; r < mr; r++) for (let v = 0; v < nv; v++) o.push(...vconst(0), ...set(V + r * 4 + v));
    o.push(0x0b);
    const b: Code = [];
    for (let v = 0; v < nv; v++) b.push(...get(bp), ...vload(v * 16), ...set(bv + v));
    for (let r = 0; r < mr; r++) {
      b.push(...get(a0 + r), ...vsplat(0), ...set(sp));
      for (let v = 0; v < nv; v++) b.push(...get(sp), ...get(bv + v), ...get(V + r * 4 + v), ...MADD, ...set(V + r * 4 + v));
      b.push(...incr(a0 + r, get(cs)));
    }
    b.push(...incr(bp, get(ldb)), ...get(p), ...i32(1), SUB, ...set(p));
    o.push(...loop(get(p), b));
    for (let r = 0; r < mr; r++) for (let v = 0; v < nv; v++) o.push(...get(c0 + r), ...get(V + r * 4 + v), ...vstore(v * 16));
    return o;
  };
  const rows = (nv: number): Code => [...i32(0), ...set(i),
    ...loop([...get(i), ...i32(3), ADD, ...get(m), LT], [...micro(4, nv), ...incr(i, i32(4))]),
    ...loop([...get(i), ...get(m), LT], [...micro(1, nv), ...incr(i, i32(1))]), ...incr(j, i32(nv * 4))];
  const code = [...loop([...get(j), ...i32(16), ADD, ...i32(1), SUB, ...get(n), LT], rows(4)), ...loop([...get(j), ...get(n), LT], rows(1))];
  return { params: 11, i: 12, v: 21, code };
}
function tanhK() { // (src,dst,count multiple of 4)
  const [s, d, c] = [0, 1, 2], x = 3, x2 = 4, p = 5;
  const al = [4.89352455891786e-03, 6.37261928875436e-04, 1.48572235717979e-05, 5.12229709037114e-08, -8.60467152213735e-11, 2.00018790482477e-13, -2.76076847742355e-16];
  const be = [4.89352518554385e-03, 2.26843463243900e-03, 1.18534705686654e-04, 1.19825839466702e-06];
  const horner = (co: number[]): Code => { let o = vconst(co[co.length - 1]); for (let i = co.length - 2; i >= 0; i--) o = [...o, ...get(x2), ...vconst(co[i]), ...MADD]; return o; };
  const body = [...get(s), ...vload(0), ...vconst(7.905311), ...FMIN, ...vconst(-7.905311), ...FMAX, ...set(x), ...get(x), ...get(x), ...FMUL, ...set(x2),
    ...horner(al), ...get(x), ...FMUL, ...set(p), ...get(d), ...get(p), ...horner(be), ...FDIV, ...vstore(0),
    ...incr(s, i32(16)), ...incr(d, i32(16)), ...get(c), ...i32(4), SUB, ...set(c)];
  return { params: 3, i: 0, v: 3, code: loop([...i32(0), ...get(c), LT], body) };
}
function derivK() { // (d,y,count): d *= 1-y*y
  const [d, y, c] = [0, 1, 2], v = 3;
  const body = [...get(y), ...vload(0), ...set(v), ...get(d), ...get(d), ...vload(0), ...vconst(1), ...get(v), ...get(v), ...FMUL, ...FSUB, ...FMUL, ...vstore(0),
    ...incr(d, i32(16)), ...incr(y, i32(16)), ...get(c), ...i32(4), SUB, ...set(c)];
  return { params: 3, i: 0, v: 1, code: loop([...i32(0), ...get(c), LT], body) };
}
function addK() { // (dst,src,count): dst += src
  const [d, s, c] = [0, 1, 2];
  const body = [...get(d), ...get(d), ...vload(0), ...get(s), ...vload(0), ...FADD, ...vstore(0), ...incr(d, i32(16)), ...incr(s, i32(16)), ...get(c), ...i32(4), SUB, ...set(c)];
  return { params: 3, i: 0, v: 0, code: loop([...i32(0), ...get(c), LT], body) };
}
void GE;
export function buildModule(pages: number): Uint8Array {
  const fs = [gemm(), tanhK(), derivK(), addK()], names = ['gemm', 'tanh', 'deriv', 'add'];
  const vec = (a: Code[]): Code => [...leb(a.length), ...a.flat()], sec = (id: number, c: Code): Code => [id, ...leb(c.length), ...c], str = (s: string): Code => [...leb(s.length), ...Buffer.from(s)];
  return new Uint8Array([0, 0x61, 0x73, 0x6d, 1, 0, 0, 0,
    ...sec(1, vec(fs.map(f => [0x60, ...leb(f.params), ...Array(f.params).fill(0x7f), 0]))),
    ...sec(2, vec([[...str('e'), ...str('m'), 2, 3, ...leb(pages), ...leb(pages)]])),
    ...sec(3, vec(fs.map((_, i) => leb(i)))),
    ...sec(7, vec(names.map((s, i) => [...str(s), 0, ...leb(i)]))),
    ...sec(10, vec(fs.map(f => { const loc = vec([...(f.i ? [[...leb(f.i), 0x7f]] : []), ...(f.v ? [[...leb(f.v), 0x7b]] : [])]); const b = [...loc, ...f.code, 0x0b]; return [...leb(b.length), ...b]; })))]);
}
export type Kernels = {
  gemm(m: number, k: number, n: number, A: number, rsA: number, csA: number, B: number, ldb: number, C: number, ldc: number, acc: number): void;
  tanh(src: number, dst: number, n: number): void; deriv(d: number, y: number, n: number): void; add(dst: number, src: number, n: number): void;
};
export const makeMemory = (pages: number) => new WebAssembly.Memory({ initial: pages, maximum: pages, shared: true });
export function kernels(memory: WebAssembly.Memory, pages: number): Kernels {
  return new WebAssembly.Instance(new WebAssembly.Module(buildModule(pages) as unknown as BufferSource), { e: { m: memory } }).exports as unknown as Kernels;
}
