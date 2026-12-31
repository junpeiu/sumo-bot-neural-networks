// the ring without 3D: a photo of it, with pictures of the robots from every side drawn on top. for
// the few browsers that cannot run the 3D view. the pictures are taken in 3D by showcase/still.mjs
import { RULES, type Simulation } from './sim';

const RING = RULES.radius,
  RAD = Math.PI / 180;
// the camera, shared with the script that takes the pictures
export const STILL = {
  eye: [0, 9.6, 12.1],
  at: [0, 0, 0],
  zoom: 1809, // pixels in the photo for something as wide as it is far away
  ring: [2048, 1536], // the photo, and one for upright phones
  'ring-tall': [1480, 2560],
  robot: { sides: 72, across: 9, size: 160, view: 1.7 }, // view: ring units across one picture
} as const;
const STRANDS = 230; // of the rope, in half a ring
type V3 = readonly [number, number, number];
const less = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]],
  dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2],
  cross = (a: V3, b: V3): V3 => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ],
  unit = (a: V3): V3 => {
    const l = Math.hypot(...a);
    return [a[0] / l, a[1] / l, a[2] / l];
  };
const AHEAD = unit(less(STILL.at, STILL.eye)),
  RIGHT = unit(cross(AHEAD, [0, 1, 0])),
  UP = cross(RIGHT, AHEAD);
// a place in the ring to a place in the photo, counted from its middle, and how many pixels one
// ring unit is there
const place = (x: number, y: number, z: number) => {
  const d = less([x, y, z], STILL.eye),
    k = STILL.zoom / dot(d, AHEAD);
  return { x: dot(d, RIGHT) * k, y: -dot(d, UP) * k, k };
};
const load = (name: string) => {
  const img = new Image();
  img.src = `./still/${name}.webp`;
  return img;
};
// all of it: a picture that is still arriving already has a size
const here = (img: HTMLImageElement) => img.complete && img.naturalWidth > 0;
const sheet = (width: number, height: number) => {
  const c = document.createElement('canvas');
  c.width = width;
  c.height = height;
  return c;
};

export class StillStage {
  showSensors = false;
  private rings: Record<string, HTMLImageElement> = {};
  private body = load('robot');
  private paint = load('robot-paint'); // the parts that take the robot's colour
  private colors: string[] = [];
  private robots: (HTMLCanvasElement | null)[] = [];
  private fall: number[] = []; // seconds since each robot went out
  private photo: HTMLCanvasElement | null = null; // the visible part of the ring, at screen size
  private sim: Simulation | null = null;
  private ctx: CanvasRenderingContext2D;
  constructor(public canvas: HTMLCanvasElement) {
    this.ctx = canvas.getContext('2d')!;
  }
  get ready() {
    return [this.ring(), this.body, this.paint].every((i) => i.complete);
  }
  private get shape() {
    return this.canvas.clientHeight > this.canvas.clientWidth ? 'ring-tall' : 'ring';
  }
  private ring() {
    return (this.rings[this.shape] ??= load(this.shape));
  }
  setBots(colors: string[]) {
    this.colors = colors;
    this.robots = [];
    this.resetPoses();
  }
  resetTrails() {}
  resetPoses() {
    this.fall = [];
  }
  sync(sim: Simulation, dt: number) {
    this.sim = sim;
    sim.bots.forEach((b, i) => (this.fall[i] = b.alive ? 0 : (this.fall[i] ?? 0) + dt));
  }
  // a robot in its own colour, from every side
  private robot(i: number) {
    if (this.robots[i] || !here(this.body) || !here(this.paint)) return this.robots[i] ?? null;
    const { width, height } = this.body,
      c = sheet(width, height),
      g = c.getContext('2d')!,
      tint = sheet(width, height),
      t = tint.getContext('2d')!;
    t.drawImage(this.paint, 0, 0);
    t.globalCompositeOperation = 'multiply';
    t.fillStyle = this.colors[i] ?? '#ccc';
    t.fillRect(0, 0, width, height);
    g.drawImage(this.body, 0, 0);
    g.globalCompositeOperation = 'lighter';
    g.drawImage(tint, 0, 0);
    g.globalCompositeOperation = 'destination-in';
    g.drawImage(this.body, 0, 0);
    return (this.robots[i] = c);
  }
  render() {
    const c = this.canvas,
      g = this.ctx,
      w = c.clientWidth,
      h = c.clientHeight;
    if (!w || !h) return;
    const dpr = Math.min(2, devicePixelRatio || 1, Math.sqrt(1.2e6 / (w * h))),
      W = Math.round(w * dpr),
      H = Math.round(h * dpr);
    if (c.width !== W || c.height !== H) {
      c.width = W;
      c.height = H;
      this.photo = null;
    }
    // the ring fills the view, and the photo always covers it
    const [wide, tall] = STILL[this.shape],
      ring = this.ring(),
      half = place(RING, 0, 0).x,
      top = place(0, 0, -RING).y,
      bottom = place(0, 0, RING).y,
      zoom = Math.max(
        W / wide,
        H / tall,
        Math.min((W * 0.92) / (2 * half), (H * 0.74) / (bottom - top)),
      ),
      spare = Math.max(0, (tall * zoom - H) / 2),
      ox = W / 2,
      oy = H / 2 + Math.max(-spare, Math.min(spare, H * 0.05 - ((top + bottom) / 2) * zoom));
    g.setTransform(1, 0, 0, 1, 0, 0);
    if (!this.photo && here(ring)) {
      this.photo = sheet(W, H);
      const p = this.photo.getContext('2d')!;
      p.imageSmoothingQuality = 'high';
      p.drawImage(ring, ox - (wide / 2) * zoom, oy - (tall / 2) * zoom, wide * zoom, tall * zoom);
    }
    if (this.photo) g.drawImage(this.photo, 0, 0);
    else g.clearRect(0, 0, W, H);
    const sim = this.sim;
    if (!sim) return;
    g.setTransform(zoom, 0, 0, zoom, ox, oy);
    if (sim.radius < RING - 0.01) {
      // the part that is already out
      g.fillStyle = 'rgba(255, 106, 61, 0.22)';
      g.beginPath();
      this.circle(RING);
      this.circle(sim.radius, true);
      g.fill();
    }
    this.rope(sim.radius, Math.PI, Math.PI * 2); // the far half, behind the robots
    const order = sim.bots.map((_, i) => i).sort((a, b) => sim.bots[a].y - sim.bots[b].y);
    for (const i of order) this.draw(i, sim);
    this.rope(sim.radius, 0, Math.PI);
    if (this.showSensors) this.sensors(sim);
  }
  private circle(r: number, back = false) {
    for (let k = 0; k <= 90; k++) {
      const a = ((back ? 90 - k : k) * 4 * RAD) % (2 * Math.PI),
        p = place(Math.cos(a) * r, 0, Math.sin(a) * r);
      if (k) this.ctx.lineTo(p.x, p.y);
      else this.ctx.moveTo(p.x, p.y);
    }
  }
  // the rope from one angle to another: its shade on the mat, the rope, and its strands
  private rope(r: number, from: number, to: number) {
    const g = this.ctx,
      at = (a: number, r: number, y: number) => place(Math.cos(a) * r, y, Math.sin(a) * r),
      band = (color: string, wide: number, y: number) => {
        g.fillStyle = color;
        g.beginPath();
        for (let k = 0; k < 182; k++) {
          const a = from + ((to - from) * (k <= 90 ? k : 181 - k)) / 90,
            p = at(a, r + (k <= 90 ? wide : -wide) / 2, y);
          g.lineTo(p.x, p.y);
        }
        g.fill();
      };
    band('rgba(0, 0, 0, 0.4)', 0.26, 0);
    band('#d6c9c0', 0.15, 0.07);
    band('#e6dad2', 0.06, 0.08);
    g.strokeStyle = 'rgba(64, 52, 58, 0.5)';
    g.lineWidth = 0.02 * at(from, r, 0).k;
    g.beginPath();
    for (let k = 0; k < STRANDS; k++) {
      const a = from + ((to - from) * k) / STRANDS,
        p = at(a, r - 0.07, 0.07),
        q = at(a + 0.014, r + 0.07, 0.07);
      g.moveTo(p.x, p.y);
      g.lineTo(q.x, q.y);
    }
    g.stroke();
  }
  private draw(i: number, sim: Simulation) {
    const b = sim.bots[i],
      g = this.ctx,
      out = this.fall[i] ?? 0,
      { sides, across, size, view } = STILL.robot;
    if (out > 0.7) return;
    const p = place(b.x, -out * 3.2, b.y),
      flat = place(b.x, 0, b.y);
    if (b.alive) {
      const shade = g.createRadialGradient(0, 0, 0.1, 0, 0, 0.8);
      shade.addColorStop(0, 'rgba(0, 0, 0, 0.62)');
      shade.addColorStop(0.55, 'rgba(0, 0, 0, 0.28)');
      shade.addColorStop(1, 'rgba(0, 0, 0, 0)');
      g.save();
      g.translate(flat.x, flat.y);
      g.scale(flat.k, flat.k * -AHEAD[1]);
      g.fillStyle = shade;
      g.fillRect(-0.8, -0.8, 1.6, 1.6);
      g.restore();
    }
    const robot = this.robot(i);
    if (!robot) return;
    // seen from the camera, a robot off to one side is turned a little
    const aside = Math.atan2(b.x - STILL.eye[0], STILL.eye[2] - b.y),
      turn = b.angle - aside,
      k = ((Math.round((turn / (2 * Math.PI)) * sides) % sides) + sides) % sides,
      wide = view * p.k;
    g.globalAlpha = 1 - Math.max(0, out - 0.3) / 0.4;
    g.drawImage(
      robot,
      (k % across) * size,
      Math.floor(k / across) * size,
      size,
      size,
      p.x - wide / 2,
      p.y - wide / 2,
      wide,
      wide,
    );
    g.globalAlpha = 1;
  }
  private sensors(sim: Simulation) {
    const a = sim.bots[0],
      b = a?.alive ? sim.nearest(a) : undefined,
      g = this.ctx;
    if (!b) return;
    const from = place(a.x, 0.5, a.y);
    for (const [x, y, color] of [
      [b.x, b.y, '#ff6a3d'],
      [0, 0, '#8fb8ff'],
    ] as const) {
      const to = place(x, 0.5, y);
      g.strokeStyle = color;
      g.lineWidth = 2;
      g.beginPath();
      g.moveTo(from.x, from.y);
      g.lineTo(to.x, to.y);
      g.stroke();
    }
  }
  dispose() {}
}
