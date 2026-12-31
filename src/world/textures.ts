// rope texture made in code (the rest of the world is photos). tiles without seams
import * as T from 'three';

const hash = (x: number, y: number, s: number) => {
  let h = (Math.imul(x, 374761393) + Math.imul(y, 668265263) + Math.imul(s, 974711)) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
};
const smooth = (t: number) => t * t * (3 - 2 * t);
const wrap = (n: number, p: number) => ((n % p) + p) % p;

// value noise, repeats every `period` cells
function noise(x: number, y: number, period: number, seed: number) {
  const xi = Math.floor(x),
    yi = Math.floor(y),
    u = smooth(x - xi),
    v = smooth(y - yi);
  const a = hash(wrap(xi, period), wrap(yi, period), seed),
    b = hash(wrap(xi + 1, period), wrap(yi, period), seed);
  const c = hash(wrap(xi, period), wrap(yi + 1, period), seed),
    d = hash(wrap(xi + 1, period), wrap(yi + 1, period), seed);
  return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v;
}
// layered noise, 0..1. `cells` is the size of the biggest features
export function fbm(u: number, v: number, cells: number, seed: number, octaves = 5) {
  let sum = 0,
    amp = 0.5,
    norm = 0,
    f = cells;
  for (let o = 0; o < octaves; o++) {
    sum += amp * noise(u * f, v * f, f, seed + o * 17);
    norm += amp;
    amp *= 0.5;
    f *= 2;
  }
  return sum / norm;
}
// 3D version, for rocks
function finish(data: Uint8Array, n: number, srgb: boolean) {
  const t = new T.DataTexture(data, n, n, T.RGBAFormat);
  t.wrapS = t.wrapT = T.RepeatWrapping;
  t.magFilter = T.LinearFilter;
  t.minFilter = T.LinearMipmapLinearFilter;
  t.generateMipmaps = true;
  t.anisotropy = 8;
  if (srgb) t.colorSpace = T.SRGBColorSpace;
  t.needsUpdate = true;
  return t;
}
function colourMap(n: number, fn: (u: number, v: number) => [number, number, number]) {
  const data = new Uint8Array(n * n * 4);
  for (let y = 0; y < n; y++)
    for (let x = 0; x < n; x++) {
      const [r, g, b] = fn(x / n, y / n),
        i = (y * n + x) * 4;
      data[i] = Math.max(0, Math.min(255, r * 255));
      data[i + 1] = Math.max(0, Math.min(255, g * 255));
      data[i + 2] = Math.max(0, Math.min(255, b * 255));
      data[i + 3] = 255;
    }
  return finish(data, n, true);
}
// normal map from a height function
function normalMap(n: number, strength: number, height: (u: number, v: number) => number) {
  const h = new Float32Array(n * n);
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) h[y * n + x] = height(x / n, y / n);
  const at = (x: number, y: number) => h[wrap(y, n) * n + wrap(x, n)];
  const data = new Uint8Array(n * n * 4);
  for (let y = 0; y < n; y++)
    for (let x = 0; x < n; x++) {
      const dx = ((at(x + 1, y) - at(x - 1, y)) * strength * n) / 256,
        dy = ((at(x, y + 1) - at(x, y - 1)) * strength * n) / 256,
        len = Math.hypot(dx, dy, 1),
        i = (y * n + x) * 4;
      data[i] = ((-dx / len) * 0.5 + 0.5) * 255;
      data[i + 1] = ((-dy / len) * 0.5 + 0.5) * 255;
      data[i + 2] = ((1 / len) * 0.5 + 0.5) * 255;
      data[i + 3] = 255;
    }
  return finish(data, n, false);
}
function build() {
  const ropeH = (u: number, v: number) =>
    Math.pow(Math.abs(Math.sin((u * 6 + v * 2) * Math.PI)), 0.6) * 0.85 +
    fbm(u, v, 32, 61, 2) * 0.15;
  return {
    ropeN: normalMap(128, 5, ropeH),
    ropeAO: colourMap(128, (u, v) => {
      const k = 0.55 + ropeH(u, v) * 0.45;
      return [k, k, k];
    }),
  };
}
let cache: ReturnType<typeof build> | null = null;
// built once, shared by every view
export const textures = () => (cache ??= build());
