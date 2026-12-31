import { SensorMemory, MEMORY_VERSION } from './temporal';
import { recoveryRunner, type Recovery } from './recovery';
import { openingRunner, type OpeningSelector } from './opening';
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
export type Action = readonly [number, number];
export type Policy = (observation: readonly number[]) => Action;
export type Bot = {
  id: number;
  x: number;
  y: number;
  vx: number;
  vy: number;
  angle: number;
  omega: number;
  alive: boolean;
  outAt: number | null;
  action: Action;
};
export type Snapshot = {
  tick: number;
  radius: number;
  bots: Bot[];
  done: boolean;
  winner: number | null;
  reason: string;
};
export const SENSOR_NAMES = [
  'Forward speed',
  'Sideways speed',
  'Spin',
  'Edge distance',
  'Centre sin',
  'Centre cos',
  'Opponent distance',
  'Opponent sin',
  'Opponent cos',
  'Relative forward speed',
  'Relative sideways speed',
  'Opponent heading sin',
  'Opponent heading cos',
  'Ring radius',
  'Time remaining',
];
export const clamp = (n: number, a = -1, b = 1) => Math.max(a, Math.min(b, n));
export function random(seed: number) {
  let a = seed >>> 0;
  return () => {
    a += 0x6d2b79f5;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
export function ringRadius(t: number) {
  return (
    RULES.radius -
    (RULES.radius - RULES.finalRadius) *
      clamp((t - RULES.shrinkAt) / (RULES.duration - RULES.shrinkAt), 0, 1)
  );
}
export class Simulation {
  tick = 0;
  bots: Bot[];
  done = false;
  winner: number | null = null;
  reason = '';
  radius: number = RULES.radius;
  constructor(
    public seed = 42,
    public count = 2,
  ) {
    if (![2, 4, 6].includes(count)) throw Error('Use 2, 4 or 6 bots');
    const rng = random(seed);
    this.bots = Array.from({ length: count }, (_, id) => {
      const a = Math.PI + (id * 2 * Math.PI) / count;
      const r = 3.2;
      return {
        id,
        x: Math.cos(a) * r + (rng() - 0.5) * 0.16,
        y: Math.sin(a) * r + (rng() - 0.5) * 0.16,
        vx: 0,
        vy: 0,
        angle: a + Math.PI + (rng() - 0.5) * 0.18,
        omega: 0,
        alive: true,
        outAt: null,
        action: [0, 0],
      };
    });
  }
  get time() {
    return this.tick / RULES.hz;
  }
  nearest(b: Bot) {
    return this.bots
      .filter((o) => o.id !== b.id && o.alive)
      .sort(
        (a, c) =>
          Math.hypot(a.x - b.x, a.y - b.y) - Math.hypot(c.x - b.x, c.y - b.y) || a.id - c.id,
      )[0];
  }
  observe(id: number): number[] {
    const b = this.bots[id],
      o = this.nearest(b);
    const c = Math.cos(b.angle),
      s = Math.sin(b.angle),
      d = Math.hypot(b.x, b.y);
    const centre = Math.atan2(-b.y, -b.x) - b.angle;
    const dx = o ? o.x - b.x : 0,
      dy = o ? o.y - b.y : 0;
    const bearing = Math.atan2(dy, dx) - b.angle;
    const vx = o ? o.vx - b.vx : 0,
      vy = o ? o.vy - b.vy : 0;
    return [
      (b.vx * c + b.vy * s) / 5,
      (-b.vx * s + b.vy * c) / 5,
      b.omega / 10,
      (this.radius - d) / RULES.radius,
      d > 1e-9 ? Math.sin(centre) : 0,
      d > 1e-9 ? Math.cos(centre) : 0,
      o ? Math.hypot(dx, dy) / 10 : 0,
      o ? Math.sin(bearing) : 0,
      o ? Math.cos(bearing) : 0,
      (vx * c + vy * s) / 10,
      (-vx * s + vy * c) / 10,
      o ? Math.sin(o.angle - b.angle) : 0,
      o ? Math.cos(o.angle - b.angle) : 0,
      this.radius / RULES.radius,
      1 - this.time / RULES.duration,
    ].map((v) => clamp(v));
  }
  step(policies: Policy[], override?: Action[]) {
    if (this.done) return;
    if (this.tick % 3 === 0) {
      const actions = this.bots.map((b) =>
        b.alive ? (override?.[b.id] ?? policies[b.id](this.observe(b.id))) : [0, 0],
      );
      this.bots.forEach((b, i) => {
        const a = actions[i];
        if (a.length !== 2 || !a.every(Number.isFinite))
          throw Error(`Bot ${i + 1} returned invalid wheel powers`);
        b.action = [clamp(a[0]), clamp(a[1])];
      });
    }
    const dt = 1 / (RULES.hz * RULES.substeps),
      inertia = 0.5 * RULES.botRadius ** 2;
    for (let sub = 0; sub < RULES.substeps; sub++) {
      for (const b of this.bots) {
        if (!b.alive) continue;
        const c = Math.cos(b.angle),
          s = Math.sin(b.angle),
          f = b.vx * c + b.vy * s,
          l = -b.vx * s + b.vy * c;
        const force = (b.action[0] + b.action[1]) * RULES.motor;
        b.vx += (c * (force - RULES.drag * f) + s * RULES.lateralDrag * l) * dt;
        b.vy += (s * (force - RULES.drag * f) - c * RULES.lateralDrag * l) * dt;
        b.omega +=
          (((b.action[1] - b.action[0]) * RULES.motor * RULES.wheelBase) / 2 / inertia -
            RULES.angularDrag * b.omega) *
          dt;
        b.x += b.vx * dt;
        b.y += b.vy * dt;
        b.angle += b.omega * dt;
      }
      for (let i = 0; i < this.count; i++)
        for (let j = i + 1; j < this.count; j++) {
          const a = this.bots[i],
            b = this.bots[j];
          if (!a.alive || !b.alive) continue;
          const dx = b.x - a.x,
            dy = b.y - a.y,
            d = Math.hypot(dx, dy),
            diam = RULES.botRadius * 2;
          if (d >= diam) continue;
          const nx = d > 1e-9 ? dx / d : 1,
            ny = d > 1e-9 ? dy / d : 0;
          const correction = (diam - d) / 2;
          a.x -= nx * correction;
          a.y -= ny * correction;
          b.x += nx * correction;
          b.y += ny * correction;
          const rel = (b.vx - a.vx) * nx + (b.vy - a.vy) * ny;
          if (rel < 0) {
            const impulse = (-rel * 1.05) / 2;
            a.vx -= nx * impulse;
            a.vy -= ny * impulse;
            b.vx += nx * impulse;
            b.vy += ny * impulse;
            const tangent =
              (b.vx - a.vx) * -ny + (b.vy - a.vy) * nx - (a.omega + b.omega) * RULES.botRadius;
            const jt = clamp(
              -tangent / (2 + (2 * RULES.botRadius ** 2) / inertia),
              -0.25 * impulse,
              0.25 * impulse,
            );
            a.vx += ny * jt;
            a.vy -= nx * jt;
            b.vx -= ny * jt;
            b.vy += nx * jt;
            a.omega -= (RULES.botRadius * jt) / inertia;
            b.omega -= (RULES.botRadius * jt) / inertia;
          }
        }
    }
    this.tick++;
    this.radius = ringRadius(this.time);
    // check ring-outs together, after the whole physics step
    for (const b of this.bots)
      if (b.alive && Math.hypot(b.x, b.y) > this.radius) {
        b.alive = false;
        b.outAt = this.time;
      }
    const alive = this.bots.filter((b) => b.alive);
    if (alive.length <= 1) {
      this.done = true;
      this.winner = alive[0]?.id ?? null;
      this.reason = alive.length ? 'Last bot standing' : 'Simultaneous ring-out';
    } else if (this.tick >= RULES.duration * RULES.hz) {
      this.done = true;
      this.reason = 'Time limit';
    }
  }
  snapshot(): Snapshot {
    return {
      tick: this.tick,
      radius: this.radius,
      bots: this.bots.map((b) => ({ ...b, action: [...b.action] as Action })),
      done: this.done,
      winner: this.winner,
      reason: this.reason,
    };
  }
}
const steer = (s: number, c: number, throttle = 1): Action => {
  const turn = clamp(Math.atan2(s, c) * 1.25);
  const drive = throttle * Math.max(0, c);
  return [clamp(drive - turn), clamp(drive + turn)];
};
export const POLICIES: Record<string, Policy> = {
  Dummy: () => [0, 0],
  Charger: (o) => steer(o[7], o[8]),
  Circler: (o) => {
    if (o[3] < 0.17) return steer(o[4], o[5]);
    if (o[6] < 0.23 || o[14] < 0.5) return steer(o[7], o[8]);
    return steer(o[5], -o[4], 0.78);
  },
  Guardian: (o) => (o[3] < 0.2 ? steer(o[4], o[5]) : steer(o[7], o[8])),
};
export type Network = {
  memory?: typeof MEMORY_VERSION;
  recovery?: Recovery;
  opening_selector?: OpeningSelector;
  layers: { weights: number[][]; biases: number[] }[];
};
// values at every layer, inputs included. validate the model first
export function traceNetwork(model: Network, observation: readonly number[]): number[][] {
  const layers = [
    model.memory === MEMORY_VERSION && observation.length === 15
      ? new SensorMemory().step(observation)
      : [...observation],
  ];
  for (const layer of model.layers) {
    const input = layers[layers.length - 1];
    layers.push(
      layer.weights.map((row, i) =>
        Math.tanh(row.reduce((sum, w, j) => sum + w * input[j], layer.biases[i])),
      ),
    );
  }
  return layers;
}
export function createNetworkRunner(
  value: unknown,
): (observation: readonly number[]) => number[][] {
  const model = value as Network;
  if (!model || !Array.isArray(model.layers) || !model.layers.length || model.layers.length > 8)
    throw Error('Expected 1–8 dense layers');
  if (model.memory !== undefined && model.memory !== MEMORY_VERSION)
    throw Error('Unknown network memory format');
  let size = model.memory === MEMORY_VERSION ? 36 : 15,
    parameters = 0;
  for (const layer of model.layers) {
    if (
      !Array.isArray(layer.weights) ||
      !Array.isArray(layer.biases) ||
      layer.weights.length !== layer.biases.length ||
      !layer.biases.length ||
      layer.biases.length > 512
    )
      throw Error('Invalid layer size');
    for (const row of layer.weights) {
      if (!Array.isArray(row) || row.length !== size || !row.every(Number.isFinite))
        throw Error('Weights must be finite and match the declared input format');
      parameters += row.length;
    }
    if (!layer.biases.every(Number.isFinite)) throw Error('Biases must be finite');
    size = layer.biases.length;
  }
  if (size !== 2 || parameters > 500000)
    throw Error('Network must end with 2 outputs and have at most 500,000 weights');
  const memory = model.memory === MEMORY_VERSION ? new SensorMemory() : null;
  if (model.recovery && !memory) throw Error('Recovery requires temporal sensors');
  const recover = model.recovery ? recoveryRunner(model.recovery) : null;
  let opening: ReturnType<typeof openingRunner> | null = null;
  if (model.opening_selector) {
    if (!memory) throw Error('Opening selector requires temporal sensors');
    const alt = model.opening_selector.alternative as Network;
    if (!alt || alt.memory || alt.recovery || alt.opening_selector)
      throw Error('Opening alternative must be a plain sensor network');
    const runAlternative = createNetworkRunner(alt);
    opening = openingRunner(model.opening_selector, (raw) => {
      const trace = runAlternative(raw);
      return trace[trace.length - 1];
    });
  }
  return (observation) => {
    const features = memory ? memory.step(observation) : [...observation],
      layers = traceNetwork(model, features);
    if (recover) layers.push(recover(observation, features, layers[layers.length - 1]));
    if (opening) layers.push(opening(observation, features, layers[layers.length - 1]));
    return layers;
  };
}
export function networkPolicy(value: unknown): Policy {
  const run = createNetworkRunner(value);
  return (observation) => {
    const layers = run(observation),
      output = layers[layers.length - 1];
    return [output[0], output[1]];
  };
}
