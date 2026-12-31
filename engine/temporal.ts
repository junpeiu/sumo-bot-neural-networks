// memory from the same 15 sensors, must match temporal_brain.SensorMemory
export const MEMORY_VERSION = 'sumo-temporal-v1';
export const MEMORY_NAMES = [
  ...Array.from({ length: 15 }, (_, i) => `Recent change ${i + 1}`),
  'Contact duration',
  'Opponent outward progress',
  'Recent rotation',
  'Predicted bearing sin',
  'Predicted bearing cos',
  'Predicted distance',
];
export class SensorMemory {
  private history: { obs: number[]; radius: number; rotation: number }[] = [];
  private contactAge = 0;
  private previousTime: number | null = null;
  reset() {
    this.history = [];
    this.contactAge = 0;
    this.previousTime = null;
  }
  step(observation: readonly number[]): number[] {
    if (observation.length !== 15 || !observation.every(Number.isFinite))
      throw Error('Expected 15 finite sensors');
    const obs = observation.map(Math.fround),
      now = (1 - obs[14]) * 45;
    if (this.previousTime !== null && now < this.previousTime - 1e-6) this.reset();
    const dt =
      this.previousTime === null ? 0 : Math.min(0.05, Math.max(0, now - this.previousTime));
    this.previousTime = now;
    const radius = (obs[13] - obs[3]) * 5;
    const ex = -radius * obs[5] + 10 * obs[6] * obs[8],
      ey = -radius * obs[4] + 10 * obs[6] * obs[7];
    const enemyRadius = Math.hypot(ex, ey);
    this.contactAge = obs[6] < 0.1 ? Math.min(3, this.contactAge + dt) : 0;
    const previous =
      this.history.length >= 8
        ? this.history[this.history.length - 8].obs
        : (this.history[0]?.obs ?? obs);
    const progress = enemyRadius - (this.history[0]?.radius ?? enemyRadius);
    const rotation =
      this.history.slice(-59).reduce((sum, row) => sum + row.rotation, 0) + obs[2] * 10 * dt;
    const x = obs[6] * 10 * obs[8] + obs[9] * 10 * 0.4,
      y = obs[6] * 10 * obs[7] + obs[10] * 10 * 0.4;
    const angle = obs[2] * 10 * 0.4,
      c = Math.cos(angle),
      s = Math.sin(angle),
      px = x * c + y * s,
      py = -x * s + y * c,
      distance = Math.hypot(px, py);
    const features = [
      ...obs,
      ...obs.map((v, i) => v - previous[i]),
      this.contactAge / 3,
      progress,
      rotation / (2 * Math.PI),
      distance > 1e-9 ? py / distance : 0,
      distance > 1e-9 ? px / distance : 0,
      distance / 10,
    ];
    this.history.push({ obs, radius: enemyRadius, rotation: obs[2] * 10 * dt });
    if (this.history.length > 60) this.history.shift();
    return features.map((v) => Math.fround(Math.max(-1, Math.min(1, v))));
  }
}
