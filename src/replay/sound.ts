// the sound of a match, made in code from what the simulation is doing: gear motors, tyres, the
// steel, shell and rubber that hit each other,
// the sea around the island, and the wooden clappers and drums of a sumo bout.
// off until asked for
import { RULES, type Simulation } from './sim';

const TOP = (2 * RULES.motor) / RULES.drag; // full speed, m/s
type Motor = {
  wheels: { gear: OscillatorNode; shaft: OscillatorNode }[];
  hum: GainNode;
  brush: GainNode;
  roll: BiquadFilterNode;
  rolling: GainNode;
  slip: GainNode;
  place: StereoPannerNode;
};
type Strike = { at?: number; to?: number; type?: OscillatorType; attack?: number };
// where a robot was touched: how far round from the middle of its nose, in radians (0 to ±π)
type Contact = [number, number];
const NOSE = 0.75; // the steel plough reaches this far round each way

export class ArenaSound {
  private ctx: AudioContext | null = null;
  private out!: GainNode; // everything
  private hits!: GainNode; // struck sounds, which also ring in the open air
  private noise!: AudioBuffer;
  private motors: Motor[] = [];
  private grind!: GainNode; // steel dragging on the other robot
  private rattle = 0; // when a part next knocks while they push
  private touching = false;
  private closing = 0; // how fast the robots were coming together a moment ago
  private sliding = 0; // and how fast past each other
  private inside = [true, true];
  private shrunk = false;
  on = false;

  // must be called from a click or key press, or browsers keep it silent
  set(on: boolean) {
    this.on = on;
    if (on && !this.ctx) this.build();
    if (!this.ctx) return;
    this.ctx.resume().catch(() => {});
    this.out.gain.setTargetAtTime(on ? 0.8 : 0, this.ctx.currentTime, on ? 0.25 : 0.06);
  }
  // a hidden tab stops drawing, so the sound stops with it
  private onHide = () => {
    if (document.hidden) this.ctx?.suspend().catch(() => {});
    else this.ctx?.resume().catch(() => {});
  };
  // a robot that was taken out of the ring on purpose: no drum for it
  gone(i: number) {
    this.inside[i] = false;
  }
  // motors off, between matches
  hush() {
    const c = this.ctx;
    if (c) {
      for (const m of this.motors)
        for (const g of [m.hum, m.rolling, m.slip]) g.gain.setTargetAtTime(0, c.currentTime, 0.1);
      this.grind.gain.setTargetAtTime(0, c.currentTime, 0.06);
    }
    this.touching = this.shrunk = false;
    this.closing = 0;
    this.inside = [true, true];
  }

  private build() {
    const c = (this.ctx = new AudioContext());
    document.addEventListener('visibilitychange', this.onHide);
    const gain = (v: number, to: AudioNode | AudioParam) => {
      const g = c.createGain();
      g.gain.value = v;
      g.connect(to as AudioNode);
      return g;
    };
    const filter = (type: BiquadFilterType, hz: number, q: number, to: AudioNode) => {
      const f = c.createBiquadFilter();
      f.type = type;
      f.frequency.value = hz;
      f.Q.value = q;
      f.connect(to);
      return f;
    };
    const limit = c.createDynamicsCompressor();
    limit.threshold.value = -12;
    limit.ratio.value = 8;
    limit.attack.value = 0.003;
    limit.release.value = 0.18;
    limit.connect(c.destination);
    this.out = gain(0, limit);

    // three seconds of soft noise, looped for the tyres and the sea
    this.noise = c.createBuffer(1, c.sampleRate * 3, c.sampleRate);
    const d = this.noise.getChannelData(0);
    let low = 0;
    for (let i = 0; i < d.length; i++) {
      const white = Math.random() * 2 - 1;
      low = 0.96 * low + 0.04 * white;
      d[i] = 0.35 * white + 3.2 * low;
    }
    const loop = (to: AudioNode, rate = 1) => {
      const s = c.createBufferSource();
      s.buffer = this.noise;
      s.loop = true;
      s.playbackRate.value = rate;
      s.connect(to);
      s.start(0, Math.random() * 2);
    };

    // a short echo off the trees and the water, darker as it fades
    const echo = c.createConvolver(),
      tail = c.createBuffer(2, Math.round(c.sampleRate * 1.3), c.sampleRate);
    for (let ch = 0; ch < 2; ch++) {
      const t = tail.getChannelData(ch);
      let soft = 0;
      for (let i = 0; i < t.length; i++) {
        const k = i / t.length;
        soft += (Math.random() * 2 - 1 - soft) * (0.5 * (1 - k) ** 2 + 0.03);
        t[i] = soft * (1 - k) ** 4;
      }
    }
    echo.buffer = tail;
    echo.connect(gain(0.5, this.out));
    this.hits = gain(1, this.out);
    this.hits.connect(echo);

    // the sea: two slow swells, one to each side
    for (const side of [-1, 1]) {
      const pan = c.createStereoPanner();
      pan.pan.value = side * 0.7;
      pan.connect(this.out);
      const level = gain(0.03, pan),
        swell = c.createOscillator();
      swell.frequency.value = side < 0 ? 0.11 : 0.083;
      swell.connect(gain(0.018, level.gain));
      swell.start();
      loop(filter('lowpass', 520, 0.3, level), side < 0 ? 0.8 : 0.93);
    }

    // a small geared motor per wheel: the whine of the teeth meshing, roughened once per turn
    // of the shaft, heard through the hard shell around it
    const teeth = c.createPeriodicWave(
      new Float32Array(9),
      new Float32Array([0, 1, 0.55, 0.62, 0.3, 0.34, 0.14, 0.12, 0.06]),
    );
    for (let i = 0; i < 2; i++) {
      const place = c.createStereoPanner();
      place.connect(this.out);
      const hum = gain(0, place),
        shell = filter('peaking', 1350, 1.4, filter('lowpass', 3600, 0.5, hum)),
        cut = filter('highpass', 240, 0.7, shell),
        brush = gain(0, place),
        rolling = gain(0, place),
        roll = filter('bandpass', 700, 0.8, rolling),
        slip = gain(0, place);
      shell.gain.value = 7;
      loop(filter('highpass', 3200, 0.5, brush), 1.7);
      loop(roll, 1.1);
      loop(filter('bandpass', 2300, 5, slip), 1.3); // rubber squeaking
      const wheels = [0, 1].map(() => {
        const rough = gain(0.72, cut),
          gear = c.createOscillator(),
          shaft = c.createOscillator();
        gear.setPeriodicWave(teeth);
        gear.frequency.value = 200;
        gear.connect(rough);
        shaft.frequency.value = 20;
        shaft.connect(gain(0.28, rough.gain));
        gear.start();
        shaft.start();
        return { gear, shaft };
      });
      this.motors.push({ wheels, hum, brush, roll, rolling, slip, place });
    }
    this.grind = gain(0, this.hits);
    for (const [hz, q, rate] of [
      [1750, 7, 0.9],
      [3100, 9, 1.4],
      [620, 3, 0.6],
    ])
      loop(filter('bandpass', hz, q, this.grind), rate);
  }

  // level: 0 when the match is over. me: the robot the camera follows, or null from above
  update(sim: Simulation, level: number, me: number | null = null) {
    const c = this.ctx;
    if (!c || !this.on) return;
    const t = c.currentTime,
      set = (p: AudioParam, v: number, s = 0.07) => p.setTargetAtTime(v, t, s);
    const [a, b] = sim.bots;
    if (!a || !b) return;
    const gap = Math.hypot(b.x - a.x, b.y - a.y) || 1,
      near = a.alive && b.alive && gap < RULES.botRadius * 2 + 0.03;
    this.motors.forEach((m, i) => {
      const r = sim.bots[i],
        cos = Math.cos(r.angle),
        sin = Math.sin(r.angle),
        ahead = r.vx * cos + r.vy * sin,
        sideways = Math.abs(r.vy * cos - r.vx * sin),
        speed = Math.min(1, Math.hypot(r.vx, r.vy) / TOP),
        effort = (Math.abs(r.action[0]) + Math.abs(r.action[1])) / 2,
        // the one you are not driving is lower, and quieter further away
        other = me !== null && i !== me,
        far = other ? 1 / (1 + 0.16 * gap) : 0.8,
        loud = r.alive ? level * far : 0;
      m.wheels.forEach(({ gear, shaft }, w) => {
        const turning = Math.abs(ahead + ((w ? 1 : -1) * r.omega * RULES.wheelBase) / 2),
          spin = Math.min(1.2, turning / TOP),
          // the pitch follows the wheel; a motor that is pushing but held still strains low
          hz =
            (170 + 130 * Math.abs(r.action[w]) + 640 * spin) * (other ? 0.93 : 1) * (w ? 1.012 : 1);
        set(gear.frequency, hz, 0.06);
        set(shaft.frequency, hz / 11, 0.06);
      });
      // quiet when idle, loudest working against something
      set(m.hum.gain, loud * effort * (0.03 + 0.02 * (1 - speed)));
      set(m.brush.gain, loud * effort * 0.018);
      set(m.roll.frequency, 500 + 900 * speed);
      set(m.rolling.gain, loud * 0.14 * speed ** 1.4);
      set(m.slip.gain, loud * 0.22 * Math.min(1, sideways / 2 + Math.abs(r.omega) / 40));
      // seen from behind your robot, the picture is the simulation's map mirrored
      const seen = me === null ? null : sim.bots[me];
      set(
        m.place.pan,
        other && seen
          ? 0.6 * Math.sin(Math.atan2(r.y - seen.y, r.x - seen.x) - seen.angle)
          : me === null
            ? (i ? 1 : -1) * 0.2
            : 0,
        0.12,
      );
    });
    // which part of each robot is toward the other
    const touch = [a, b].map((r, i) => {
      const o = i ? a : b,
        d = Math.atan2(o.y - r.y, o.x - r.x) - r.angle;
      return Math.atan2(Math.sin(d), Math.cos(d));
    }) as Contact;
    const steel = touch.filter((d) => Math.abs(d) < NOSE).length;
    const push = (Math.abs(a.action[0] + a.action[1]) + Math.abs(b.action[0] + b.action[1])) / 4;
    // the scrape judders, and loose parts knock while they shove
    const judder = 0.6 + 0.4 * Math.random();
    set(this.grind.gain, near && steel ? level * push * (0.1 + 0.08 * steel) * judder : 0, 0.04);
    if (near && !this.touching && level > 0) {
      this.knock(Math.min(1, this.closing / 4), touch, this.sliding);
      this.rattle = t + 0.2;
    } else if (near && level > 0 && push > 0.3 && t > this.rattle) {
      this.knock(0.05 + 0.1 * push * Math.random(), touch);
      this.rattle = t + 0.12 + 0.35 * Math.random();
    }
    this.touching = near;
    this.closing = Math.max(0, ((a.vx - b.vx) * (b.x - a.x) + (a.vy - b.vy) * (b.y - a.y)) / gap);
    this.sliding = Math.abs((a.vx - b.vx) * (b.y - a.y) - (a.vy - b.vy) * (b.x - a.x)) / gap;
    [a, b].forEach((r, i) => {
      if (!r.alive && this.inside[i]) this.drum(0.75, 0.7);
      this.inside[i] = r.alive;
    });
    // two low beats when the ring starts to shrink
    if (!this.shrunk && level > 0 && sim.time >= RULES.shrinkAt) {
      this.shrunk = true;
      if (sim.time < RULES.shrinkAt + 0.5) {
        this.drum(0.5, 0.85);
        this.drum(0.6, 0.85, 0.32);
      }
    }
  }

  // one note that dies away: pitch, loudness, seconds
  private strike(
    hz: number,
    loud: number,
    decay: number,
    { at = 0, to, type, attack = 0.003 }: Strike = {},
  ) {
    const c = this.ctx!,
      t = c.currentTime + at,
      o = c.createOscillator(),
      g = c.createGain();
    if (type) o.type = type;
    o.frequency.setValueAtTime(hz, t);
    if (to) o.frequency.exponentialRampToValueAtTime(to, t + 0.09);
    g.gain.setValueAtTime(0, t);
    g.gain.linearRampToValueAtTime(loud, t + attack);
    g.gain.exponentialRampToValueAtTime(0.0002, t + decay);
    o.connect(g).connect(this.hits);
    o.start(t);
    o.stop(t + decay + 0.02);
  }
  // the first instant of a hit
  private tap(hz: number, loud: number, decay: number, at = 0) {
    const c = this.ctx!,
      t = c.currentTime + at,
      s = c.createBufferSource(),
      f = c.createBiquadFilter(),
      g = c.createGain();
    s.buffer = this.noise;
    f.type = 'bandpass';
    f.frequency.value = hz;
    f.Q.value = 0.8;
    g.gain.setValueAtTime(loud, t);
    g.gain.exponentialRampToValueAtTime(0.0002, t + decay);
    s.connect(f).connect(g).connect(this.hits);
    s.start(t, Math.random() * 2);
    s.stop(t + decay + 0.02);
  }
  // one piece of metal ringing: uneven overtones, each a close pair so that it shimmers. where
  // it is struck (0 to 1 across the piece) decides which of them sound, as on a real plate
  private clang(base: number, loud: number, decay: number, where: number, at = 0) {
    const v = 0.97 + Math.random() * 0.06; // no two sound quite the same
    [1, 1.83, 2.76, 3.91, 5.4, 7.13, 9.2].forEach((ratio, n) => {
      const amp = loud * (0.25 + 0.75 * Math.abs(Math.sin((n + 1) * Math.PI * where))),
        hz = base * ratio * v,
        fade = decay / (1 + 0.22 * n);
      for (const [detune, share] of [
        [1, 0.6],
        [1.006, 0.4],
      ])
        this.strike(hz * detune, (amp * share) / (1 + 0.16 * n), fade, { at, attack: 0.001 });
    });
  }
  // two machines meeting. the sound depends on what part of each one was touched
  private knock(force: number, touch: Contact, sliding = 0) {
    if (force < 0.04) return;
    const f = 0.2 + 0.8 * force,
      nose = touch.filter((d) => Math.abs(d) < NOSE),
      // from the middle of a plough (0.5) out to its corner
      spot = (d: number) => 0.5 + 0.36 * (d / NOSE);
    // the hard first contact of metal on metal
    this.tap(5600, 0.7 * f, 0.012);
    this.tap(2900, 0.3 * f, 0.02);
    // a little weight underneath
    this.strike(130, 0.22 * f, 0.09, { to: 70 });
    // each plough that is in it rings, the second a moment after and a little higher
    nose.forEach((d, i) => {
      const corner = Math.abs(d) / NOSE; // a corner hit is brighter and shorter
      this.clang(
        (i ? 640 : 520) * (1 + 0.22 * corner),
        0.17 * f,
        (0.35 + 0.45 * force) * (1 - 0.35 * corner),
        spot(d),
        i * 0.007,
      );
    });
    // flanks and tails are thinner metal over a hollow body: lower, and soon stopped
    for (const d of touch) {
      if (Math.abs(d) < NOSE) continue;
      const tail = Math.abs(d) > 2.3;
      this.clang(
        tail ? 780 : 340,
        0.12 * f,
        tail ? 0.2 : 0.26,
        0.2 + 0.6 * (Math.abs(d) / Math.PI),
      );
      // the cooling fins and battery rattle when the back is struck
      if (tail)
        for (let k = 1; k <= 5; k++)
          this.tap(3600 + Math.random() * 2400, (0.3 * f) / k, 0.012, k * 0.022);
    }
    // a glancing blow drags one edge along the other
    if (sliding > 1) {
      const drag = Math.min(1, sliding / 4) * f;
      for (let k = 0; k < 6; k++) this.tap(2400 + 500 * k, 0.28 * drag, 0.05, k * 0.018);
    }
    // bolts and panels settling after a hard one
    if (force > 0.35)
      for (const at of [0.06, 0.1, 0.15])
        this.tap(3200 + Math.random() * 2600, 0.14 * f * (1 - at * 4), 0.01, at);
  }
  private drum(loud: number, pitch = 1, at = 0) {
    this.strike(165 * pitch, 0.75 * loud, 0.9, { at, to: 78 * pitch });
    this.strike(262 * pitch, 0.3 * loud, 0.34, { at, to: 140 * pitch });
    this.tap(620, 0.4 * loud, 0.06, at);
  }
  // wooden clappers, as before a real bout
  count() {
    if (!this.ctx || !this.on) return;
    for (const [hz, loud, decay] of [
      [1180, 0.2, 0.09],
      [1890, 0.12, 0.07],
      [2760, 0.05, 0.04],
    ])
      this.strike(hz, loud, decay);
    this.tap(2400, 0.22, 0.018);
  }
  start() {
    if (this.ctx && this.on) this.drum(1);
  }
  end(how: 'won' | 'lost' | 'draw') {
    if (!this.ctx || !this.on) return;
    const pluck = (hz: number, at: number, loud = 0.16) => {
      this.strike(hz, loud, 1.1, { at, type: 'triangle' });
      this.strike(hz * 2, loud * 0.3, 0.5, { at });
    };
    if (how === 'won') {
      [293.66, 440, 587.33, 739.99].forEach((hz, i) => pluck(hz, 0.3 + i * 0.11));
      this.drum(0.7, 1, 0.3);
      this.drum(0.9, 1, 0.74);
    } else if (how === 'lost') {
      pluck(293.66, 0.35, 0.12);
      pluck(220, 0.6, 0.12);
    } else
      // the bell
      for (const [k, loud, decay] of [
        [0.5, 0.1, 3.2],
        [1, 0.16, 2.8],
        [1.19, 0.07, 2],
        [2, 0.07, 1.6],
        [2.74, 0.04, 1],
        [4.1, 0.02, 0.5],
      ])
        this.strike(392 * k, loud, decay);
  }
  dispose() {
    document.removeEventListener('visibilitychange', this.onHide);
    this.ctx?.close().catch(() => {});
    this.ctx = null;
    this.motors = [];
  }
}
