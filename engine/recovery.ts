// runtime version of SelectedManeuverActor, only uses what it has seen so far
type Layer = { weights: number[][]; biases: number[] };
export type ManeuverParams = {
  wait: number;
  progress: number;
  clearance: number;
  start: number;
  reverse: number;
  arc: number;
  attack: number;
  bias: number;
  gain: number;
  damping: number;
  drive: number;
  reverse_power: number;
  reverse_turn: number;
  side: number;
  cooldown: number;
};
export type Recovery = {
  format: 'sumo-maneuver-selector-v1';
  selector: Layer[];
  teachers: ManeuverParams[];
};
const clamp = (x: number) => Math.max(-1, Math.min(1, x));
export function recoveryRunner(value: Recovery) {
  if (
    value?.format !== 'sumo-maneuver-selector-v1' ||
    !Array.isArray(value.teachers) ||
    value.teachers.length !== 2 ||
    !Array.isArray(value.selector) ||
    value.selector.length !== 2
  )
    throw Error('Invalid recovery selector');
  let size = 36;
  value.selector.forEach((layer, i) => {
    const count = i === 0 ? 48 : 3;
    if (
      layer.weights?.length !== count ||
      layer.biases?.length !== count ||
      !layer.biases.every(Number.isFinite) ||
      layer.weights.some((r) => r.length !== size || !r.every(Number.isFinite))
    )
      throw Error('Invalid recovery selector weights');
    size = count;
  });
  const bounds: Record<keyof ManeuverParams, number[]> = {
    wait: [0, 3],
    progress: [-1, 1],
    clearance: [0.16, 1],
    start: [0, 45],
    reverse: [0.01, 5],
    arc: [0.01, 5],
    attack: [0.01, 5],
    bias: [-3.15, 3.15],
    gain: [0, 5],
    damping: [0, 5],
    drive: [0, 1],
    reverse_power: [0, 1],
    reverse_turn: [-1, 1],
    side: [-1, 1],
    cooldown: [0, 10],
  };
  for (const p of value.teachers)
    for (const key of Object.keys(bounds) as (keyof ManeuverParams)[]) {
      const [a, b] = bounds[key];
      if (!Number.isFinite(p[key]) || p[key] < a || p[key] > b)
        throw Error(`Invalid recovery parameter ${key}`);
    }
  for (const key of ['wait', 'progress', 'clearance', 'start'] as const)
    if (value.teachers[0][key] !== value.teachers[1][key])
      throw Error('Recovery teachers must share their trigger');
  let previous: number | null = null,
    choice = -1,
    phase = -1,
    cooldown = 0,
    direction = 1;
  return (observation: readonly number[], features: number[], ordinary: number[]): number[] => {
    const raw = observation.map(Math.fround),
      now = Math.fround(Math.fround(1 - raw[14]) * 45);
    const reset = previous === null || now < previous - 1e-6;
    const dt = reset ? 0 : Math.max(0, Math.min(0.05, Math.fround(now - previous!)));
    previous = now;
    if (reset) {
      choice = -1;
      phase = -1;
      cooldown = 0;
    }
    cooldown = Math.max(0, cooldown - dt);
    const stale = (p: ManeuverParams) =>
      Math.fround(features[30] * 3) >= p.wait &&
      features[31] < p.progress &&
      raw[3] > p.clearance &&
      raw[8] > 0.65 &&
      raw[12] < -0.5 &&
      now >= p.start;
    if (choice < 0 && stale(value.teachers[0])) {
      let values = features;
      value.selector.forEach((layer, l) => {
        values = layer.weights.map((row, i) => {
          const x = row.reduce((sum, w, j) => sum + w * values[j], layer.biases[i]);
          return l === 0 ? Math.tanh(x) : x;
        });
      });
      choice = values.indexOf(Math.max(...values));
    }
    if (choice <= 0) return ordinary;
    const p = value.teachers[choice - 1];
    if (phase < 0 && cooldown === 0 && stale(p)) {
      phase = 0;
      direction = (raw[4] >= 0 ? 1 : -1) * p.side;
    }
    if (phase < 0) return ordinary;
    const reverse = phase < p.reverse,
      offset = !reverse && phase < p.reverse + p.arc;
    let target = Math.fround(Math.atan2(raw[7], raw[8])) + (offset ? direction * p.bias : 0);
    target = Math.atan2(Math.sin(target), Math.cos(target));
    const turn = clamp(p.gain * target - p.damping * raw[2]),
      forward = Math.max(0, Math.cos(target)) * p.drive;
    let result = reverse
      ? [
          -p.reverse_power + direction * p.reverse_turn,
          -p.reverse_power - direction * p.reverse_turn,
        ]
      : [forward - turn, forward + turn];
    const unsafe = raw[3] < 0.16;
    if (unsafe) result = ordinary;
    phase += dt;
    if (unsafe || phase >= p.reverse + p.arc + p.attack) {
      phase = -1;
      cooldown = p.cooldown;
    }
    return result.map((v) => Math.fround(clamp(v)));
  };
}
