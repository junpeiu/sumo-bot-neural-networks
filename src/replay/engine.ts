// runs a real match in the browser and keeps what each brain saw
import { Simulation, createNetworkRunner, POLICIES, type Action, type Policy } from './sim';
// drive: a person's wheel powers, used from tick `from` on (before that the network drives)
export type Side = {
  name: string;
  color: string;
  net?: any;
  script?: string;
  drive?: (tick: number) => Action;
  from?: number;
};
export class Bout {
  sim: Simulation;
  traces: (number[][] | null)[];
  sides: Side[];
  private acc = 0;
  private policies: Policy[];
  // sides[0] starts on the left. 2, 4 or 6 sides
  constructor(
    sides: Side[],
    public seed: number,
  ) {
    this.sides = sides;
    this.traces = sides.map(() => null);
    this.sim = new Simulation(seed, sides.length);
    this.policies = sides.map((s, slot) => {
      if (!s.drive) return this.network(s, slot);
      const before = s.net || s.script ? this.network(s, slot) : null;
      return (obs: readonly number[]) => {
        if (before && this.sim.tick < (s.from ?? 0)) return before(obs);
        this.traces[slot] = null;
        return s.drive!(this.sim.tick);
      };
    });
  }
  private network(s: Side, slot: number): Policy {
    if (s.script) return POLICIES[s.script];
    const run = createNetworkRunner(s.net);
    return (obs: readonly number[]) => {
      const layers = run(obs);
      this.traces[slot] = layers;
      const out = layers[layers.length - 1];
      return [out[0], out[1]] as const;
    };
  }
  // 60 ticks per second
  advance(seconds: number, speed = 1) {
    this.acc += seconds * 60 * speed;
    let n = 0;
    while (this.acc >= 1 && !this.sim.done && n < 240) {
      this.sim.step(this.policies);
      this.acc -= 1;
      n++;
    }
    if (this.sim.done) this.acc = 0;
  }
  // jump to a tick, to stay in step with a recorded clip
  seek(tick: number) {
    let n = 0;
    while (this.sim.tick < tick && !this.sim.done && n++ < 6000) this.sim.step(this.policies);
  }
  get done() {
    return this.sim.done;
  }
  get time() {
    return this.sim.time;
  }
  get resultText() {
    if (!this.sim.done) return '';
    return this.sim.winner === null
      ? this.sim.reason === 'Time limit'
        ? 'Draw: time ran out'
        : `Draw: ${this.sides.length > 2 ? 'the last ones' : 'both'} left the ring`
      : `${this.sides[this.sim.winner].name} wins`;
  }
}
export function forward(layers: { weights: number[][]; biases: number[] }[], input: number[]) {
  let x = input;
  for (const l of layers)
    x = l.weights.map((row, i) => Math.tanh(row.reduce((s, w, j) => s + w * x[j], l.biases[i])));
  return x;
}
// the ring's size as shown beside the match clock
export const ringText = (radius: number) => `ring ${(2 * radius).toFixed(1)} m wide`;
// how much each input pushes each wheel: drop one input at a time and compare
export function attribution(net: any, trace: number[][], names: string[]) {
  const input = trace[0],
    base = forward(net.layers, input);
  const rows: { name: string; left: number; right: number; size: number }[] = [];
  for (let i = 0; i < input.length; i++) {
    if (Math.abs(input[i]) < 1e-6) continue;
    const x = input.slice();
    x[i] = 0;
    const o = forward(net.layers, x);
    const left = base[0] - o[0],
      right = base[1] - o[1];
    rows.push({
      name: names[i] ?? `Input ${i + 1}`,
      left,
      right,
      size: Math.abs(left) + Math.abs(right),
    });
  }
  return rows.sort((p, q) => q.size - p.size);
}
