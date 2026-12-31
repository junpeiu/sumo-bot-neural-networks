// Zero-allocation exact 2-bot simulator matching src/simulation.ts,
// plus dense tanh MLP runtime, Z2-equivariant parameterization, and baseline policies.

export const RULES = {
  hz: 60,
  decisionHz: 20,
  substeps: 4,
  duration: 45,
  shrinkAt: 30,
  radius: 5,
  finalRadius: 1.75,
  botRadius: 0.43,
  mass: 1,
  motor: 6,
  drag: 2.4,
  lateralDrag: 9,
  wheelBase: 0.64,
  angularDrag: 2.5,
} as const;

const DT = 1 / (RULES.hz * RULES.substeps);
const INERTIA = 0.5 * RULES.botRadius ** 2;
const DIAM = RULES.botRadius * 2;
const MAX_TICKS = RULES.duration * RULES.hz;
const TORQUE_SCALE = (RULES.motor * RULES.wheelBase) / 2 / INERTIA;
const TANGENT_DENOM = 2 + (2 * RULES.botRadius ** 2) / INERTIA;
const ANG_IMPULSE_SCALE = RULES.botRadius / INERTIA;

export const ODD_SIGN = new Float64Array([
  1, -1, -1, 1, -1, 1, 1, -1, 1, 1, -1, -1, 1, 1, 1,
]);

export function clamp(n: number, a = -1, b = 1): number {
  return Math.max(a, Math.min(b, n));
}

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a += 0x6d2b79f5;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export class FastRng {
  private s: number;
  constructor(seed: number) {
    this.s = seed >>> 0;
  }
  next(): number {
    this.s = (this.s + 0x6d2b79f5) | 0;
    let t = Math.imul(this.s ^ (this.s >>> 15), 1 | this.s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  int(n: number): number {
    return (this.next() * n) | 0;
  }
  private spare: number | null = null;
  randn(): number {
    if (this.spare !== null) {
      const v = this.spare;
      this.spare = null;
      return v;
    }
    let u = 0;
    let v = 0;
    while (u <= 1e-12) u = this.next();
    v = this.next();
    const m = Math.sqrt(-2 * Math.log(u));
    this.spare = m * Math.sin(2 * Math.PI * v);
    return m * Math.cos(2 * Math.PI * v);
  }
}

export function ringRadius(t: number): number {
  return (
    RULES.radius -
    (RULES.radius - RULES.finalRadius) *
      clamp((t - RULES.shrinkAt) / (RULES.duration - RULES.shrinkAt), 0, 1)
  );
}

export interface FastPolicy {
  act(obs: Float64Array, out: Float64Array, outOffset: number): void;
}

function steerInto(
  s: number,
  c: number,
  throttle: number,
  out: Float64Array,
  off: number,
): void {
  const turn = clamp(Math.atan2(s, c) * 1.25);
  const drive = throttle * Math.max(0, c);
  out[off] = clamp(drive - turn);
  out[off + 1] = clamp(drive + turn);
}

export const BUILTIN_NAMES = ['Dummy', 'Charger', 'Circler', 'Guardian'] as const;
export type BuiltinName = (typeof BUILTIN_NAMES)[number];

export const BUILTIN_POLICIES: Record<BuiltinName, FastPolicy> = {
  Dummy: {
    act(_o, out, off) {
      out[off] = 0;
      out[off + 1] = 0;
    },
  },
  Charger: {
    act(o, out, off) {
      steerInto(o[7], o[8], 1, out, off);
    },
  },
  Circler: {
    act(o, out, off) {
      if (o[3] < 0.17) {
        steerInto(o[4], o[5], 1, out, off);
      } else if (o[6] < 0.23 || o[14] < 0.5) {
        steerInto(o[7], o[8], 1, out, off);
      } else {
        steerInto(o[5], -o[4], 0.78, out, off);
      }
    },
  },
  Guardian: {
    act(o, out, off) {
      if (o[3] < 0.2) {
        steerInto(o[4], o[5], 1, out, off);
      } else {
        steerInto(o[7], o[8], 1, out, off);
      }
    },
  },
};

export interface JsonNetwork {
  layers: { weights: number[][]; biases: number[] }[];
}

export class DenseNet implements FastPolicy {
  readonly sizes: number[];
  readonly weights: Float64Array[];
  readonly biases: Float64Array[];
  readonly bufA: Float64Array;
  readonly bufB: Float64Array;
  readonly totalParams: number;
  readonly totalWeights: number;

  constructor(sizes: number[], weights?: Float64Array[], biases?: Float64Array[]) {
    this.sizes = [...sizes];
    this.weights = [];
    this.biases = [];
    let maxW = 0;
    let params = 0;
    let nw = 0;
    for (const s of sizes) if (s > maxW) maxW = s;
    for (let l = 0; l < sizes.length - 1; l++) {
      const inp = sizes[l];
      const out = sizes[l + 1];
      const w = weights ? weights[l] : new Float64Array(out * inp);
      const b = biases ? biases[l] : new Float64Array(out);
      this.weights.push(w);
      this.biases.push(b);
      nw += out * inp;
      params += out * inp + out;
    }
    this.totalWeights = nw;
    this.totalParams = params;
    this.bufA = new Float64Array(maxW);
    this.bufB = new Float64Array(maxW);
  }

  static fromFlat(sizes: number[], flat: Float64Array | Float32Array): DenseNet {
    const net = new DenseNet(sizes);
    net.loadFlat(flat);
    return net;
  }

  loadFlat(flat: Float64Array | Float32Array): void {
    let p = 0;
    for (let l = 0; l < this.weights.length; l++) {
      const w = this.weights[l];
      const b = this.biases[l];
      for (let i = 0; i < w.length; i++) w[i] = flat[p++];
      for (let i = 0; i < b.length; i++) b[i] = flat[p++];
    }
  }

  toFlat(): Float64Array {
    const flat = new Float64Array(this.totalParams);
    let p = 0;
    for (let l = 0; l < this.weights.length; l++) {
      const w = this.weights[l];
      const b = this.biases[l];
      for (let i = 0; i < w.length; i++) flat[p++] = w[i];
      for (let i = 0; i < b.length; i++) flat[p++] = b[i];
    }
    return flat;
  }

  clone(): DenseNet {
    return DenseNet.fromFlat(this.sizes, this.toFlat());
  }

  /** Forward pass writing final tanh-activated outputs into out[off..off+1]. */
  act(obs: Float64Array, out: Float64Array, off: number): void {
    const nLayers = this.weights.length;
    let src: Float64Array = obs;
    let dst: Float64Array = this.bufA;
    for (let l = 0; l < nLayers; l++) {
      const inp = this.sizes[l];
      const outSz = this.sizes[l + 1];
      const w = this.weights[l];
      const b = this.biases[l];
      const isLast = l === nLayers - 1;
      for (let i = 0; i < outSz; i++) {
        let sum = b[i];
        const row = i * inp;
        let j = 0;
        const inp4 = inp - 3;
        for (; j < inp4; j += 4) {
          sum +=
            w[row + j] * src[j] +
            w[row + j + 1] * src[j + 1] +
            w[row + j + 2] * src[j + 2] +
            w[row + j + 3] * src[j + 3];
        }
        for (; j < inp; j++) sum += w[row + j] * src[j];
        const y = Math.tanh(sum);
        if (isLast) out[off + i] = y;
        else dst[i] = y;
      }
      src = dst;
      dst = dst === this.bufA ? this.bufB : this.bufA;
    }
  }

  /** Exact loop order matching src/simulation.ts traceNetwork (for 0-ULP equivalence). */
  actExact(obs: Float64Array, out: Float64Array, off: number): void {
    const nLayers = this.weights.length;
    let src: Float64Array = obs;
    let dst: Float64Array = this.bufA;
    for (let l = 0; l < nLayers; l++) {
      const inp = this.sizes[l];
      const outSz = this.sizes[l + 1];
      const w = this.weights[l];
      const b = this.biases[l];
      const isLast = l === nLayers - 1;
      for (let i = 0; i < outSz; i++) {
        let sum = b[i];
        const row = i * inp;
        for (let j = 0; j < inp; j++) sum += w[row + j] * src[j];
        const y = Math.tanh(sum);
        if (isLast) out[off + i] = y;
        else dst[i] = y;
      }
      src = dst;
      dst = dst === this.bufA ? this.bufB : this.bufA;
    }
  }

  toJSON(): JsonNetwork {
    const layers = [];
    for (let l = 0; l < this.weights.length; l++) {
      const inp = this.sizes[l];
      const outSz = this.sizes[l + 1];
      const w = this.weights[l];
      const b = this.biases[l];
      const weights: number[][] = [];
      for (let i = 0; i < outSz; i++) {
        const row: number[] = new Array(inp);
        const base = i * inp;
        for (let j = 0; j < inp; j++) row[j] = w[base + j];
        weights.push(row);
      }
      layers.push({ weights, biases: Array.from(b) });
    }
    return { layers };
  }

  static fromJSON(json: JsonNetwork): DenseNet {
    const sizes: number[] = [json.layers[0].weights[0].length];
    const weights: Float64Array[] = [];
    const biases: Float64Array[] = [];
    for (const layer of json.layers) {
      const outSz = layer.weights.length;
      const inp = layer.weights[0].length;
      sizes.push(outSz);
      const w = new Float64Array(outSz * inp);
      for (let i = 0; i < outSz; i++) {
        for (let j = 0; j < inp; j++) w[i * inp + j] = layer.weights[i][j];
      }
      weights.push(w);
      biases.push(Float64Array.from(layer.biases));
    }
    return new DenseNet(sizes, weights, biases);
  }
}

/**
 * Parameter count of a Z2-equivariant (paired-unit) dense tanh network.
 * sizes must be [15, 2*k1, 2*k2, ..., 2].
 * Free parameters are exactly half the weights and half the biases of the full DenseNet!
 */
export function symParamCount(sizes: number[]): number {
  let total = 0;
  for (let l = 0; l < sizes.length - 1; l++) {
    const out = sizes[l + 1];
    if (out % 2 !== 0) throw new Error('Z2 symmetric layer size must be even');
    const half = out >> 1;
    total += half * sizes[l] + half;
  }
  return total;
}

/**
 * Expand Z2-equivariant free parameters into an exact standard DenseNet.
 * Under x -> x * ODD_SIGN, every hidden layer swaps first half <-> second half,
 * and output [L, R] swaps to [R, L].
 */
export function expandSymFlat(sizes: number[], symFlat: Float64Array | Float32Array, outNet?: DenseNet): DenseNet {
  const net = outNet ?? new DenseNet(sizes);
  let p = 0;
  for (let l = 0; l < sizes.length - 1; l++) {
    const inp = sizes[l];
    const out = sizes[l + 1];
    const half = out >> 1;
    const w = net.weights[l];
    const b = net.biases[l];
    if (l === 0) {
      for (let i = 0; i < half; i++) {
        const r0 = i * inp;
        const r1 = (i + half) * inp;
        for (let j = 0; j < inp; j++) {
          const v = symFlat[p++];
          w[r0 + j] = v;
          w[r1 + j] = v * ODD_SIGN[j];
        }
      }
    } else {
      const halfIn = inp >> 1;
      for (let i = 0; i < half; i++) {
        const r0 = i * inp;
        const r1 = (i + half) * inp;
        for (let j = 0; j < halfIn; j++) {
          const va = symFlat[p++];
          w[r0 + j] = va;
          w[r1 + j + halfIn] = va;
        }
        for (let j = 0; j < halfIn; j++) {
          const vb = symFlat[p++];
          w[r0 + j + halfIn] = vb;
          w[r1 + j] = vb;
        }
      }
    }
    for (let i = 0; i < half; i++) {
      const bv = symFlat[p++];
      b[i] = bv;
      b[i + half] = bv;
    }
  }
  return net;
}

/**
 * Exact orthogonal/Xavier-tanh initialization for Z2-equivariant or standard DenseNet.
 */
export function initXavierFlat(sizes: number[], symmetric: boolean, rng: FastRng, lastGain = 0.05): Float64Array {
  const count = symmetric ? symParamCount(sizes) : new DenseNet(sizes).totalParams;
  const flat = new Float64Array(count);
  let p = 0;
  for (let l = 0; l < sizes.length - 1; l++) {
    const inp = sizes[l];
    const out = sizes[l + 1];
    const rows = symmetric ? out >> 1 : out;
    const isLast = l === sizes.length - 2;
    const gain = isLast ? lastGain : 1.0; // Xavier for tanh
    const std = gain * Math.sqrt(2 / (inp + out));
    for (let i = 0; i < rows * inp; i++) flat[p++] = rng.randn() * std;
    for (let i = 0; i < rows; i++) flat[p++] = 0;
  }
  return flat;
}

export function mirrorObs(src: Float64Array, dst: Float64Array): void {
  for (let i = 0; i < 15; i++) dst[i] = src[i] * ODD_SIGN[i];
}

export interface MatchResult {
  /** 0 if bot0 won, 1 if bot1 won, -1 if draw */
  winner: number;
  /** Final tick (1..2700) */
  ticks: number;
  /** Final distance from center of bot 0 and bot 1 */
  r0: number;
  r1: number;
  /** Final ring radius */
  radius: number;
  /** 1 = ringout, 2 = simultaneous ringout, 3 = time limit */
  reason: number;
  /** Max r0/R and r1/R observed after tick 180 (for ES bootstrap/mild shaping) */
  maxOut0?: number;
  maxOut1?: number;
}

/**
 * Zero-allocation 2-bot simulator matching src/simulation.ts.
 */
export class FastSim {
  tick = 0;
  radius: number = RULES.radius;
  done = false;
  winner = -1;
  reason = 0;

  x0 = 0; y0 = 0; vx0 = 0; vy0 = 0; a0 = 0; w0 = 0; act0L = 0; act0R = 0;
  x1 = 0; y1 = 0; vx1 = 0; vy1 = 0; a1 = 0; w1 = 0; act1L = 0; act1R = 0;

  readonly obs0 = new Float64Array(15);
  readonly obs1 = new Float64Array(15);
  readonly actBuf = new Float64Array(4);

  reset(seed: number): void {
    const rng = mulberry32(seed);
    this.tick = 0;
    this.radius = RULES.radius;
    this.done = false;
    this.winner = -1;
    this.reason = 0;

    const r = 3.2;
    const ang0 = Math.PI;
    this.x0 = Math.cos(ang0) * r + (rng() - 0.5) * 0.16;
    this.y0 = Math.sin(ang0) * r + (rng() - 0.5) * 0.16;
    this.vx0 = 0; this.vy0 = 0;
    this.a0 = ang0 + Math.PI + (rng() - 0.5) * 0.18;
    this.w0 = 0; this.act0L = 0; this.act0R = 0;

    const ang1 = Math.PI + (1 * 2 * Math.PI) / 2;
    this.x1 = Math.cos(ang1) * r + (rng() - 0.5) * 0.16;
    this.y1 = Math.sin(ang1) * r + (rng() - 0.5) * 0.16;
    this.vx1 = 0; this.vy1 = 0;
    this.a1 = ang1 + Math.PI + (rng() - 0.5) * 0.18;
    this.w1 = 0; this.act1L = 0; this.act1R = 0;
  }

  /**
   * Optional randomized mid-match reset for domain randomization / extra exploration
   * (only used when explicitly requested during PPO training, never for eval).
   */
  resetCustom(
    x0: number, y0: number, vx0: number, vy0: number, a0: number, w0: number,
    x1: number, y1: number, vx1: number, vy1: number, a1: number, w1: number,
    startTick = 0,
  ): void {
    this.tick = startTick;
    this.radius = ringRadius(startTick / RULES.hz);
    this.done = false;
    this.winner = -1;
    this.reason = 0;
    this.x0 = x0; this.y0 = y0; this.vx0 = vx0; this.vy0 = vy0; this.a0 = a0; this.w0 = w0;
    this.act0L = 0; this.act0R = 0;
    this.x1 = x1; this.y1 = y1; this.vx1 = vx1; this.vy1 = vy1; this.a1 = a1; this.w1 = w1;
    this.act1L = 0; this.act1R = 0;
  }

  observeBoth(): void {
    const timeRem = 1 - this.tick / RULES.hz / RULES.duration;
    const rad = this.radius;
    const radNorm = clamp(rad / RULES.radius);
    const tNorm = clamp(timeRem);

    // Bot 0
    {
      const c = Math.cos(this.a0), s = Math.sin(this.a0);
      const d = Math.hypot(this.x0, this.y0);
      const centre = Math.atan2(-this.y0, -this.x0) - this.a0;
      const dx = this.x1 - this.x0, dy = this.y1 - this.y0;
      const bearing = Math.atan2(dy, dx) - this.a0;
      const vx = this.vx1 - this.vx0, vy = this.vy1 - this.vy0;
      const o = this.obs0;
      o[0] = clamp((this.vx0 * c + this.vy0 * s) / 5);
      o[1] = clamp((-this.vx0 * s + this.vy0 * c) / 5);
      o[2] = clamp(this.w0 / 10);
      o[3] = clamp((rad - d) / RULES.radius);
      o[4] = d > 1e-9 ? clamp(Math.sin(centre)) : 0;
      o[5] = d > 1e-9 ? clamp(Math.cos(centre)) : 0;
      o[6] = clamp(Math.hypot(dx, dy) / 10);
      o[7] = clamp(Math.sin(bearing));
      o[8] = clamp(Math.cos(bearing));
      o[9] = clamp((vx * c + vy * s) / 10);
      o[10] = clamp((-vx * s + vy * c) / 10);
      o[11] = clamp(Math.sin(this.a1 - this.a0));
      o[12] = clamp(Math.cos(this.a1 - this.a0));
      o[13] = radNorm;
      o[14] = tNorm;
    }

    // Bot 1
    {
      const c = Math.cos(this.a1), s = Math.sin(this.a1);
      const d = Math.hypot(this.x1, this.y1);
      const centre = Math.atan2(-this.y1, -this.x1) - this.a1;
      const dx = this.x0 - this.x1, dy = this.y0 - this.y1;
      const bearing = Math.atan2(dy, dx) - this.a1;
      const vx = this.vx0 - this.vx1, vy = this.vy0 - this.vy1;
      const o = this.obs1;
      o[0] = clamp((this.vx1 * c + this.vy1 * s) / 5);
      o[1] = clamp((-this.vx1 * s + this.vy1 * c) / 5);
      o[2] = clamp(this.w1 / 10);
      o[3] = clamp((rad - d) / RULES.radius);
      o[4] = d > 1e-9 ? clamp(Math.sin(centre)) : 0;
      o[5] = d > 1e-9 ? clamp(Math.cos(centre)) : 0;
      o[6] = clamp(Math.hypot(dx, dy) / 10);
      o[7] = clamp(Math.sin(bearing));
      o[8] = clamp(Math.cos(bearing));
      o[9] = clamp((vx * c + vy * s) / 10);
      o[10] = clamp((-vx * s + vy * c) / 10);
      o[11] = clamp(Math.sin(this.a0 - this.a1));
      o[12] = clamp(Math.cos(this.a0 - this.a1));
      o[13] = radNorm;
      o[14] = tNorm;
    }
  }

  /** Step 1 physics tick using currently set act0L, act0R, act1L, act1R. */
  stepPhysicsTick(): void {
    let x0 = this.x0, y0 = this.y0, vx0 = this.vx0, vy0 = this.vy0, a0 = this.a0, w0 = this.w0;
    let x1 = this.x1, y1 = this.y1, vx1 = this.vx1, vy1 = this.vy1, a1 = this.a1, w1 = this.w1;
    const f0Cmd = (this.act0L + this.act0R) * RULES.motor;
    const t0Cmd = ((this.act0R - this.act0L) * RULES.motor * RULES.wheelBase) / 2 / INERTIA;
    const f1Cmd = (this.act1L + this.act1R) * RULES.motor;
    const t1Cmd = ((this.act1R - this.act1L) * RULES.motor * RULES.wheelBase) / 2 / INERTIA;

    for (let sub = 0; sub < 4; sub++) {
      const c0 = Math.cos(a0), s0 = Math.sin(a0);
      const fwd0 = vx0 * c0 + vy0 * s0;
      const lat0 = -vx0 * s0 + vy0 * c0;
      const df0 = f0Cmd - RULES.drag * fwd0;
      const dl0 = RULES.lateralDrag * lat0;
      vx0 += (c0 * df0 + s0 * dl0) * DT;
      vy0 += (s0 * df0 - c0 * dl0) * DT;
      w0 += (t0Cmd - RULES.angularDrag * w0) * DT;
      x0 += vx0 * DT;
      y0 += vy0 * DT;
      a0 += w0 * DT;

      const c1 = Math.cos(a1), s1 = Math.sin(a1);
      const fwd1 = vx1 * c1 + vy1 * s1;
      const lat1 = -vx1 * s1 + vy1 * c1;
      const df1 = f1Cmd - RULES.drag * fwd1;
      const dl1 = RULES.lateralDrag * lat1;
      vx1 += (c1 * df1 + s1 * dl1) * DT;
      vy1 += (s1 * df1 - c1 * dl1) * DT;
      w1 += (t1Cmd - RULES.angularDrag * w1) * DT;
      x1 += vx1 * DT;
      y1 += vy1 * DT;
      a1 += w1 * DT;

      const dx = x1 - x0;
      const dy = y1 - y0;
      const d = Math.hypot(dx, dy);
      if (d < DIAM) {
        const nx = d > 1e-9 ? dx / d : 1;
        const ny = d > 1e-9 ? dy / d : 0;
        const corr = (DIAM - d) * 0.5;
        x0 -= nx * corr;
        y0 -= ny * corr;
        x1 += nx * corr;
        y1 += ny * corr;
        const rel = (vx1 - vx0) * nx + (vy1 - vy0) * ny;
        if (rel < 0) {
          const imp = (-rel * 1.05) * 0.5;
          vx0 -= nx * imp;
          vy0 -= ny * imp;
          vx1 += nx * imp;
          vy1 += ny * imp;
          const tangent =
            (vx1 - vx0) * -ny + (vy1 - vy0) * nx - (w0 + w1) * RULES.botRadius;
          const maxJt = 0.25 * imp;
          const jt = Math.max(-maxJt, Math.min(maxJt, -tangent / TANGENT_DENOM));
          vx0 += ny * jt;
          vy0 -= nx * jt;
          vx1 -= ny * jt;
          vy1 += nx * jt;
          const dw = ANG_IMPULSE_SCALE * jt;
          w0 -= dw;
          w1 -= dw;
        }
      }
    }

    this.x0 = x0; this.y0 = y0; this.vx0 = vx0; this.vy0 = vy0; this.a0 = a0; this.w0 = w0;
    this.x1 = x1; this.y1 = y1; this.vx1 = vx1; this.vy1 = vy1; this.a1 = a1; this.w1 = w1;

    this.tick++;
    const time = this.tick / RULES.hz;
    const rad =
      time <= RULES.shrinkAt
        ? RULES.radius
        : ringRadius(time);
    this.radius = rad;

    const out0 = Math.hypot(x0, y0) > rad;
    const out1 = Math.hypot(x1, y1) > rad;
    if (out0 || out1) {
      this.done = true;
      if (out0 && out1) {
        this.winner = -1;
        this.reason = 2;
      } else if (out0) {
        this.winner = 1;
        this.reason = 1;
      } else {
        this.winner = 0;
        this.reason = 1;
      }
    } else if (this.tick >= MAX_TICKS) {
      this.done = true;
      this.winner = -1;
      this.reason = 3;
    }
  }

  /** Step one decision interval (up to 3 physics ticks). */
  stepDecision(a0L: number, a0R: number, a1L: number, a1R: number): void {
    this.act0L = a0L < -1 ? -1 : a0L > 1 ? 1 : a0L;
    this.act0R = a0R < -1 ? -1 : a0R > 1 ? 1 : a0R;
    this.act1L = a1L < -1 ? -1 : a1L > 1 ? 1 : a1L;
    this.act1R = a1R < -1 ? -1 : a1R > 1 ? 1 : a1R;
    this.stepPhysicsTick();
    if (!this.done) this.stepPhysicsTick();
    if (!this.done) this.stepPhysicsTick();
  }

  runMatch(seed: number, p0: FastPolicy, p1: FastPolicy, out?: MatchResult): MatchResult {
    this.reset(seed);
    const ab = this.actBuf;
    let m0 = 0;
    let m1 = 0;
    while (!this.done) {
      this.observeBoth();
      p0.act(this.obs0, ab, 0);
      p1.act(this.obs1, ab, 2);
      this.stepDecision(ab[0], ab[1], ab[2], ab[3]);
      if (this.tick >= 180 && (this.tick % 15 === 0)) {
        const invR = 1 / this.radius;
        const o0 = Math.hypot(this.x0, this.y0) * invR;
        const o1 = Math.hypot(this.x1, this.y1) * invR;
        if (o0 > m0) m0 = o0;
        if (o1 > m1) m1 = o1;
      }
    }
    const res = out ?? { winner: -1, ticks: 0, r0: 0, r1: 0, radius: 0, reason: 0 };
    res.winner = this.winner;
    res.ticks = this.tick;
    res.r0 = Math.hypot(this.x0, this.y0);
    res.r1 = Math.hypot(this.x1, this.y1);
    res.radius = this.radius;
    res.reason = this.reason;
    res.maxOut0 = m0;
    res.maxOut1 = m1;
    return res;
  }
}

export function loadReservation(path = 'reservation.json'): {
  training: [number, number];
  development: [number, number];
  final: [number, number];
} {
  // Loaded via fs when needed
  throw new Error(`Use fs to read ${path}`);
}
