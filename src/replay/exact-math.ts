// sin, cos, atan2, tanh and hypot done by hand (fdlibm), so every browser gets the same last digit.
// replays must match the scored matches, and one digit off can flip a close match.
const f64 = new Float64Array(1),
  u32 = new Uint32Array(f64.buffer);
const hi = (x: number) => {
  f64[0] = x;
  return u32[1] | 0;
}; // top 32 bits of a double
const lo = (x: number) => {
  f64[0] = x;
  return u32[0] >>> 0;
};
const withHi = (x: number, h: number) => {
  f64[0] = x;
  u32[1] = h;
  return f64[0];
};
const fromWords = (h: number, l: number) => {
  u32[1] = h;
  u32[0] = l;
  return f64[0];
};

const S1 = -1.66666666666666324348e-1,
  S2 = 8.33333333332248946124e-3,
  S3 = -1.98412698298579493134e-4,
  S4 = 2.75573137070700676789e-6,
  S5 = -2.50507602534068634195e-8,
  S6 = 1.58969099521155010221e-10;
function kSin(x: number, y: number, iy: number) {
  const ix = hi(x) & 0x7fffffff;
  if (ix < 0x3e400000 && (x | 0) === 0) return x;
  const z = x * x,
    v = z * x,
    r = S2 + z * (S3 + z * (S4 + z * (S5 + z * S6)));
  return iy === 0 ? x + v * (S1 + z * r) : x - (z * (0.5 * y - v * r) - y - v * S1);
}
const C1 = 4.16666666666666019037e-2,
  C2 = -1.38888888888741095749e-3,
  C3 = 2.48015872894767294178e-5,
  C4 = -2.75573143513906633035e-7,
  C5 = 2.0875723212981748279e-9,
  C6 = -1.13596475577881948265e-11;
function kCos(x: number, y: number) {
  const ix = hi(x) & 0x7fffffff;
  if (ix < 0x3e400000 && (x | 0) === 0) return 1;
  const z = x * x,
    r = z * (C1 + z * (C2 + z * (C3 + z * (C4 + z * (C5 + z * C6)))));
  if (ix < 0x3fd33333) return 1 - (0.5 * z - (z * r - x * y));
  const qx = ix > 0x3fe90000 ? 0.28125 : fromWords(ix - 0x00200000, 0),
    iz = 0.5 * z - qx,
    a = 1 - qx;
  return a - (iz - (z * r - x * y));
}
const INV_PIO2 = 6.36619772367581382433e-1,
  P1 = 1.57079632673412561417,
  P1T = 6.07710050650619224932e-11,
  P2 = 6.0771005063039659766e-11,
  P2T = 2.02226624879595063154e-21,
  P3 = 2.0222662487111664558e-21,
  P3T = 8.47842766036889956997e-32;
const NPIO2_HW = [
  0x3ff921fb, 0x400921fb, 0x4012d97c, 0x401921fb, 0x401f6a7a, 0x4022d97c, 0x4025fdbb, 0x402921fb,
  0x402c463a, 0x402f6a7a, 0x4031475c, 0x4032d97c, 0x40346b9c, 0x4035fdbb, 0x40378fdb, 0x403921fb,
  0x403ab41b, 0x403c463a, 0x403dd85a, 0x403f6a7a, 0x40407e4c, 0x4041475c, 0x4042106c, 0x4042d97c,
  0x4043a28c, 0x40446b9c, 0x404534ac, 0x4045fdbb, 0x4046c6cb, 0x40478fdb, 0x404858eb, 0x404921fb,
];
let y0 = 0,
  y1 = 0; // remainder from remPio2, in two parts
// take quarter turns off x, returns how many, or null if x is too big
function remPio2(x: number): number | null {
  const hx = hi(x),
    ix = hx & 0x7fffffff;
  if (ix <= 0x3fe921fb) {
    y0 = x;
    y1 = 0;
    return 0;
  }
  if (ix < 0x4002d97c) {
    if (hx > 0) {
      let z = x - P1;
      if (ix !== 0x3ff921fb) {
        y0 = z - P1T;
        y1 = z - y0 - P1T;
      } else {
        z -= P2;
        y0 = z - P2T;
        y1 = z - y0 - P2T;
      }
      return 1;
    }
    let z = x + P1;
    if (ix !== 0x3ff921fb) {
      y0 = z + P1T;
      y1 = z - y0 + P1T;
    } else {
      z += P2;
      y0 = z + P2T;
      y1 = z - y0 + P2T;
    }
    return -1;
  }
  if (ix > 0x413921fb) return null;
  let t = Math.abs(x);
  const n = (t * INV_PIO2 + 0.5) | 0,
    fn = n;
  let r = t - fn * P1,
    w = fn * P1T;
  if (n < 32 && ix !== NPIO2_HW[n - 1]) y0 = r - w;
  else {
    const j = ix >> 20;
    y0 = r - w;
    let i = j - ((hi(y0) >> 20) & 0x7ff);
    if (i > 16) {
      t = r;
      w = fn * P2;
      r = t - w;
      w = fn * P2T - (t - r - w);
      y0 = r - w;
      i = j - ((hi(y0) >> 20) & 0x7ff);
      if (i > 49) {
        t = r;
        w = fn * P3;
        r = t - w;
        w = fn * P3T - (t - r - w);
        y0 = r - w;
      }
    }
  }
  y1 = r - y0 - w;
  if (hx < 0) {
    y0 = -y0;
    y1 = -y1;
    return -n;
  }
  return n;
}
const nativeSin = Math.sin,
  nativeCos = Math.cos;
export function sin(x: number): number {
  const ix = hi(x) & 0x7fffffff;
  if (ix <= 0x3fe921fb) return kSin(x, 0, 0);
  if (ix >= 0x7ff00000) return NaN;
  const n = remPio2(x);
  if (n === null) return nativeSin(x);
  switch (n & 3) {
    case 0:
      return kSin(y0, y1, 1);
    case 1:
      return kCos(y0, y1);
    case 2:
      return -kSin(y0, y1, 1);
    default:
      return -kCos(y0, y1);
  }
}
export function cos(x: number): number {
  const ix = hi(x) & 0x7fffffff;
  if (ix <= 0x3fe921fb) return kCos(x, 0);
  if (ix >= 0x7ff00000) return NaN;
  const n = remPio2(x);
  if (n === null) return nativeCos(x);
  switch (n & 3) {
    case 0:
      return kCos(y0, y1);
    case 1:
      return -kSin(y0, y1, 1);
    case 2:
      return -kCos(y0, y1);
    default:
      return kSin(y0, y1, 1);
  }
}

const ATAN_HI = [
    4.63647609000806093515e-1, 7.85398163397448278999e-1, 9.82793723247329054082e-1,
    1.570796326794896558,
  ],
  ATAN_LO = [
    2.26987774529616870924e-17, 3.06161699786838301793e-17, 1.39033110312309984516e-17,
    6.12323399573676603587e-17,
  ];
const AT = [
  3.33333333333329318027e-1, -1.99999999998764832476e-1, 1.42857142725034663711e-1,
  -1.1111110405462355788e-1, 9.09088713343650656196e-2, -7.69187620504482999495e-2,
  6.66107313738753120669e-2, -5.83357013379057348645e-2, 4.97687799461593236017e-2,
  -3.6531572744216915527e-2, 1.62858201153657823623e-2,
];
function atan(x: number): number {
  const hx = hi(x),
    ix = hx & 0x7fffffff;
  let id: number;
  if (ix >= 0x44100000) {
    if (x !== x) return NaN;
    return hx > 0 ? ATAN_HI[3] + ATAN_LO[3] : -ATAN_HI[3] - ATAN_LO[3];
  }
  if (ix < 0x3fdc0000) {
    if (ix < 0x3e200000) return x;
    id = -1;
  } else {
    x = Math.abs(x);
    if (ix < 0x3ff30000) {
      if (ix < 0x3fe60000) {
        id = 0;
        x = (2 * x - 1) / (2 + x);
      } else {
        id = 1;
        x = (x - 1) / (x + 1);
      }
    } else if (ix < 0x40038000) {
      id = 2;
      x = (x - 1.5) / (1 + 1.5 * x);
    } else {
      id = 3;
      x = -1 / x;
    }
  }
  const z = x * x,
    w = z * z;
  const s1 = z * (AT[0] + w * (AT[2] + w * (AT[4] + w * (AT[6] + w * (AT[8] + w * AT[10]))))),
    s2 = w * (AT[1] + w * (AT[3] + w * (AT[5] + w * (AT[7] + w * AT[9]))));
  if (id < 0) return x - x * (s1 + s2);
  const r = ATAN_HI[id] - (x * (s1 + s2) - ATAN_LO[id] - x);
  return hx < 0 ? -r : r;
}
const TINY = 1e-300,
  PI_O_2 = 1.570796326794896558,
  PI = 3.141592653589793116,
  PI_LO = 1.2246467991473531772e-16;
const nativeAtan2 = Math.atan2;
export function atan2(y: number, x: number): number {
  if (x !== x || y !== y) return NaN;
  const hx = hi(x),
    lx = lo(x),
    hy = hi(y),
    ly = lo(y),
    ix = hx & 0x7fffffff,
    iy = hy & 0x7fffffff;
  if (ix >= 0x7ff00000 || iy >= 0x7ff00000) return nativeAtan2(y, x); // infinities, the built-in is fine
  if (((hx - 0x3ff00000) | 0 | lx) === 0) return atan(y);
  let m = ((hy >> 31) & 1) | ((hx >> 30) & 2);
  if ((iy | ly) === 0) return m === 0 || m === 1 ? y : m === 2 ? PI + TINY : -PI - TINY;
  if ((ix | lx) === 0) return hy < 0 ? -PI_O_2 - TINY : PI_O_2 + TINY;
  const k = (iy - ix) >> 20;
  let z: number;
  if (k > 60) {
    z = PI_O_2 + 0.5 * PI_LO;
    m &= 1;
  } else if (hx < 0 && k < -60) z = 0;
  else z = atan(Math.abs(y / x));
  return m === 0 ? z : m === 1 ? -z : m === 2 ? PI - (z - PI_LO) : z - PI_LO - PI;
}

const LN2_HI = 6.9314718036912381649e-1,
  LN2_LO = 1.90821492927058770002e-10,
  INV_LN2 = 1.442695040888963387,
  Q1 = -3.33333333333331316428e-2,
  Q2 = 1.58730158725481460165e-3,
  Q3 = -7.93650757867487942473e-5,
  Q4 = 4.00821782732936239552e-6,
  Q5 = -2.01099218183624371326e-7;
// e^x - 1, for |x| < 44
function expm1(x: number): number {
  let hx = hi(x);
  const negative = hx < 0;
  hx &= 0x7fffffff;
  let k = 0,
    c = 0,
    hiPart: number,
    loPart: number;
  if (hx >= 0x4043687a && negative && x + TINY < 0) return TINY - 1;
  if (hx > 0x3fd62e42) {
    if (hx < 0x3ff0a2b2) {
      if (!negative) {
        hiPart = x - LN2_HI;
        loPart = LN2_LO;
        k = 1;
      } else {
        hiPart = x + LN2_HI;
        loPart = -LN2_LO;
        k = -1;
      }
    } else {
      k = (INV_LN2 * x + (negative ? -0.5 : 0.5)) | 0;
      const t = k;
      hiPart = x - t * LN2_HI;
      loPart = t * LN2_LO;
    }
    x = hiPart - loPart;
    c = hiPart - x - loPart;
  } else if (hx < 0x3c900000) return x;
  const hfx = 0.5 * x,
    hxs = x * hfx,
    r1 = 1 + hxs * (Q1 + hxs * (Q2 + hxs * (Q3 + hxs * (Q4 + hxs * Q5))));
  let t = 3 - r1 * hfx,
    e = hxs * ((r1 - t) / (6 - x * t));
  if (k === 0) return x - (x * e - hxs);
  e = x * (e - c) - c;
  e -= hxs;
  if (k === -1) return 0.5 * (x - e) - 0.5;
  if (k === 1) return x < -0.25 ? -2 * (e - (x + 0.5)) : 1 + 2 * (x - e);
  const scale = (v: number) => withHi(v, hi(v) + (k << 20)); // times 2^k
  if (k <= -2 || k > 56) return scale(1 - (e - x)) - 1;
  if (k < 20) {
    t = withHi(1, 0x3ff00000 - (0x200000 >> k));
    return scale(t - (e - x));
  }
  t = fromWords((0x3ff - k) << 20, 0);
  return scale(x - (e + t) + 1);
}
export function tanh(x: number): number {
  const jx = hi(x),
    ix = jx & 0x7fffffff;
  let z: number;
  if (ix >= 0x7ff00000) return x !== x ? NaN : jx >= 0 ? 1 : -1;
  if (ix < 0x40360000) {
    if (ix < 0x3e300000) return x;
    if (ix >= 0x3ff00000) {
      const t = expm1(2 * Math.abs(x));
      z = 1 - 2 / (t + 2);
    } else {
      const t = expm1(-2 * Math.abs(x));
      z = -t / (t + 2);
    }
  } else z = 1;
  return jx >= 0 ? z : -z;
}

// same steps as V8's hypot
export function hypot(...v: number[]): number {
  let max = 0;
  for (let i = 0; i < v.length; i++) {
    const n = Math.abs(v[i]);
    if (n !== n) return NaN;
    if (n > max) max = n;
  }
  if (max === 0) return 0;
  if (max === Infinity) return Infinity;
  let sum = 0,
    comp = 0;
  for (let i = 0; i < v.length; i++) {
    const n = Math.abs(v[i]) / max,
      s = n * n - comp,
      pre = sum + s;
    comp = pre - sum - s;
    sum = pre;
  }
  return Math.sqrt(sum) * max;
}
// hash of the outputs over n inputs, to compare engines
export function fingerprint(n = 400000): string {
  let a = 987654321;
  const rnd = () => {
    a += 0x6d2b79f5;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const value = () => {
    const kind = rnd(),
      s = rnd() < 0.5 ? -1 : 1;
    return (
      s *
      (kind < 0.25
        ? rnd()
        : kind < 0.5
          ? rnd() * 8
          : kind < 0.7
            ? rnd() * 50
            : kind < 0.85
              ? rnd() * 2000
              : kind < 0.95
                ? 1 / (1 << Math.floor(rnd() * 30))
                : rnd() * 400000)
    );
  };
  let h1 = 0x811c9dc5,
    h2 = 0x1234567;
  const mix = (x: number) => {
    f64[0] = x;
    h1 = Math.imul(h1 ^ u32[0], 16777619);
    h2 = Math.imul(h2 ^ u32[1], 16777619);
    h1 ^= h2 >>> 13;
  };
  for (let i = 0; i < n; i++) {
    const x = value(),
      y = value();
    mix(sin(x));
    mix(cos(x));
    mix(tanh(x));
    mix(atan2(y, x));
    mix(hypot(x, y));
  }
  return (h1 >>> 0).toString(16).padStart(8, '0') + (h2 >>> 0).toString(16).padStart(8, '0');
}
// call once before any match runs
export function installExactMath() {
  Math.sin = sin;
  Math.cos = cos;
  Math.atan2 = atan2;
  Math.tanh = tanh;
  Math.hypot = hypot;
}
