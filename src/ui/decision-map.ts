// decision map: what one network would do from every place in the ring.
// each line is a real one-second run of the simulation from that spot, not an estimate
import { RULES, Simulation, createNetworkRunner, ringRadius, type Policy } from '../replay/sim';
import type { Cleanup } from './shared';
import '../styles/features.css';

const RING = RULES.radius,
  TICKS = 60, // each line covers one second
  GAP = 0.47, // metres between starting spots
  AHEAD = '#f2f0ea', // the same colours on every page, whatever the robot's own colour is
  BACK = '#5aa9e6',
  OUT = '#ff5468',
  PUSH = '#ff9d5c';
type Line = { pts: Float32Array; n: number; end: 'moving' | 'pushing' | 'out'; back: boolean };

// the same sums as the arena's own runner, laid out flat so hundreds of runs stay quick
function compile(net: any): () => Policy {
  if (net.memory || net.recovery || net.opening_selector)
    return () => {
      const run = createNetworkRunner(net);
      return (obs) => {
        const t = run(obs),
          o = t[t.length - 1];
        return [o[0], o[1]];
      };
    };
  const layers = net.layers.map((l: any) => ({
    w: Float64Array.from(l.weights.flat()),
    b: Float64Array.from(l.biases),
    out: new Float64Array(l.biases.length),
  }));
  return () => (obs) => {
    let x: ArrayLike<number> = obs;
    for (const { w, b, out } of layers) {
      const n = x.length;
      for (let i = 0, k = 0; i < out.length; i++) {
        let sum = b[i];
        for (let j = 0; j < n; j++) sum += w[k++] * x[j];
        out[i] = Math.tanh(sum);
      }
      x = out;
    }
    return [x[0], x[1]];
  };
}

export function decisionMap(host: HTMLElement, net: unknown, name: string): Cleanup {
  host.innerHTML = `<div class="dmap"><div class="dmap-box"><canvas tabindex="0" role="application" aria-roledescription="map" aria-label="A map of the ring seen from above. Lines show where ${name.replace(/"/g, '')} would drive in the next second from each spot. The opponent can be dragged, or moved with the arrow keys."></canvas></div>
    <div class="dmap-side"><label><span>Match clock <output class="js-clock"></output></span><input class="js-time" type="range" aria-label="Match clock" min="0" max="44" step="1" value="5"></label>
      <label><span>Robot starts turned <output class="js-turned"></output></span><input class="js-turn" type="range" aria-label="Robot starts turned" min="-180" max="180" step="15" value="90"></label>
      <ul class="dmap-key"><li><i class="k-go"></i>Drives forwards</li><li><i class="k-back"></i>Backs up</li><li><i class="k-push"></i>Ends up pushing</li><li><i class="k-out"></i>Leaves the ring</li></ul>
      <p class="fine">Every line is a real one-second run from that spot. To make a flat picture some things are held still: the robot starts at rest, turned as set above and with no memory of earlier moments, and the opponent does not fight back.</p></div></div>`;
  const canvas = host.querySelector('canvas')!,
    ctx = canvas.getContext('2d')!,
    time = host.querySelector<HTMLInputElement>('.js-time')!,
    turn = host.querySelector<HTMLInputElement>('.js-turn')!;
  const fresh = compile(net);
  const still: Policy = () => [0, 0];
  const rival = { x: 1.1, y: -0.7 };
  // starting spots on a triangular grid, coarse ones first so the map fills in evenly
  const spots: { x: number; y: number; order: number }[] = [];
  for (let r = -12; r <= 12; r++)
    for (let c = -12; c <= 12; c++) {
      const x = (c + (r & 1) / 2) * GAP,
        y = r * GAP * 0.866;
      if (Math.hypot(x, y) < RING - 0.12)
        spots.push({ x, y, order: ((r * 7 + c * 13 + 1000) % 11) + (r % 2 || c % 2 ? 11 : 0) });
    }
  spots.sort((a, b) => a.order - b.order);
  const lines: (Line | null)[] = spots.map(() => null);
  let next = 0, // goes round and round the spots
    left = spots.length, // still to redo
    dirty = true,
    raf = 0,
    shown = false,
    dragging = false,
    alive = true;

  function run(x: number, y: number): Line | null {
    const start = +time.value * RULES.hz,
      radius = ringRadius(+time.value);
    if (Math.hypot(x, y) > radius - 0.08) return null;
    const dx = rival.x - x,
      dy = rival.y - y;
    if (Math.hypot(dx, dy) < RULES.botRadius * 2 + 0.04) return null;
    const sim = new Simulation(1, 2);
    sim.tick = start;
    sim.radius = radius;
    Object.assign(sim.bots[0], { x, y, angle: Math.atan2(dy, dx) + (+turn.value * Math.PI) / 180 });
    Object.assign(sim.bots[1], { ...rival, angle: Math.atan2(-rival.y, -rival.x) });
    const drive = fresh(),
      policies = [drive, still],
      pts = new Float32Array((TICKS / 3 + 1) * 2),
      me = sim.bots[0];
    pts[0] = x;
    pts[1] = y;
    let n = 1,
      ahead = 0;
    for (let t = 1; t <= TICKS && !sim.done && me.alive; t++) {
      sim.step(policies);
      ahead += me.vx * Math.cos(me.angle) + me.vy * Math.sin(me.angle);
      if (t % 3 === 0 || !me.alive) {
        if (n * 2 < pts.length) {
          pts[n * 2] = me.x;
          pts[n * 2 + 1] = me.y;
          n++;
        }
      }
    }
    const o = sim.bots[1],
      pushing = Math.hypot(me.x - o.x, me.y - o.y) < RULES.botRadius * 2 + 0.03;
    return { pts, n, end: !me.alive ? 'out' : pushing ? 'pushing' : 'moving', back: ahead < 0 };
  }
  const redo = () => {
    left = spots.length;
    dirty = true;
    host.querySelector('.js-clock')!.textContent = `${time.value} s`;
    time.setAttribute('aria-valuetext', `${time.value} seconds`);
    const turned =
      +turn.value === 0
        ? 'towards it'
        : Math.abs(+turn.value) === 180
          ? 'away from it'
          : `${Math.abs(+turn.value)}° ${+turn.value > 0 ? 'right' : 'left'}`;
    host.querySelector('.js-turned')!.textContent = turned;
    turn.setAttribute('aria-valuetext', turned);
  };
  function draw() {
    const dpr = Math.min(2, devicePixelRatio || 1),
      size = canvas.clientWidth;
    if (!size) return;
    if (canvas.width !== Math.round(size * dpr))
      canvas.width = canvas.height = Math.round(size * dpr);
    const k = (size * 0.478) / RING,
      radius = ringRadius(+time.value);
    ctx.setTransform(dpr * k, 0, 0, dpr * k, (size / 2) * dpr, (size / 2) * dpr);
    ctx.clearRect(-RING * 1.1, -RING * 1.1, RING * 2.2, RING * 2.2);
    ctx.fillStyle = '#10151c';
    ctx.beginPath();
    ctx.arc(0, 0, RING, 0, Math.PI * 2);
    ctx.fill();
    if (radius < RING - 0.01) {
      ctx.fillStyle = 'rgba(255, 106, 61, 0.09)';
      ctx.beginPath();
      ctx.arc(0, 0, RING, 0, Math.PI * 2);
      ctx.arc(0, 0, radius, 0, Math.PI * 2, true);
      ctx.fill();
    }
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    const px = 1 / k;
    for (const l of lines) {
      if (!l || l.n < 2) continue;
      const tone = l.end === 'out' ? OUT : l.back ? BACK : AHEAD;
      ctx.strokeStyle = tone;
      // fades in along its length, so the direction reads without arrowheads
      for (let i = 1; i < l.n; i++) {
        const u = i / (l.n - 1);
        ctx.globalAlpha = 0.06 + 0.72 * u * u;
        ctx.lineWidth = (0.7 + 1.5 * u) * px;
        ctx.beginPath();
        ctx.moveTo(l.pts[i * 2 - 2], l.pts[i * 2 - 1]);
        ctx.lineTo(l.pts[i * 2], l.pts[i * 2 + 1]);
        ctx.stroke();
      }
      const ex = l.pts[l.n * 2 - 2],
        ey = l.pts[l.n * 2 - 1];
      ctx.globalAlpha = 0.95;
      ctx.beginPath();
      // runs that end against the opponent get an open ring instead of a dot
      const push = l.end === 'pushing';
      ctx.arc(ex, ey, (push ? 3.6 : l.end === 'out' ? 2.4 : 1.7) * px, 0, Math.PI * 2);
      ctx.fillStyle = push ? '#10151c' : tone;
      ctx.fill();
      if (push) {
        ctx.strokeStyle = PUSH;
        ctx.lineWidth = 1.75 * px;
        ctx.stroke();
      }
    }
    ctx.globalAlpha = 1;
    ctx.strokeStyle = 'rgba(242, 240, 234, 0.85)';
    ctx.lineWidth = 2 * px;
    ctx.beginPath();
    ctx.arc(0, 0, radius, 0, Math.PI * 2);
    ctx.stroke();
    // the opponent
    ctx.fillStyle = '#aeb8c4';
    ctx.beginPath();
    ctx.arc(rival.x, rival.y, RULES.botRadius, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = document.activeElement === canvas ? '#ff6a3d' : '#0b0d10';
    ctx.lineWidth = 2.5 * px;
    ctx.stroke();
    ctx.fillStyle = '#0b0d10';
    // inside the robot, however small the ring is drawn
    ctx.font = `600 ${Math.min(11 * px, RULES.botRadius * 0.62)}px ui-monospace, Menlo, monospace`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('drag', rival.x, rival.y + 0.5 * px);
  }
  function frame() {
    raf = requestAnimationFrame(frame);
    if (!shown || !alive) return;
    // carries on from where it was, so a long drag refreshes every line in turn
    const until = performance.now() + 9;
    while (left > 0 && performance.now() < until) {
      lines[next] = run(spots[next].x, spots[next].y);
      next = (next + 1) % spots.length;
      left--;
      dirty = true;
    }
    if (dirty) {
      dirty = false;
      draw();
    }
  }
  const place = (x: number, y: number) => {
    const d = Math.hypot(x, y),
      max = ringRadius(+time.value) - 0.3,
      k = d > max ? max / d : 1;
    rival.x = x * k;
    rival.y = y * k;
    redo();
  };
  const at = (e: PointerEvent) => {
    const r = canvas.getBoundingClientRect(),
      k = (r.width * 0.478) / RING;
    return { x: (e.clientX - r.left - r.width / 2) / k, y: (e.clientY - r.top - r.height / 2) / k };
  };
  const drop = () => {
    if (!dragging) return;
    dragging = false;
    canvas.classList.remove('held');
  };
  canvas.addEventListener('pointerdown', (e) => {
    const p = at(e);
    // on touch only the robot itself starts a drag, so the page can still be scrolled
    const near = Math.hypot(p.x - rival.x, p.y - rival.y) < RULES.botRadius * 1.7;
    if (!near && e.pointerType !== 'mouse') return;
    e.preventDefault();
    canvas.focus({ preventScroll: true });
    dragging = true;
    canvas.classList.add('held');
    canvas.setPointerCapture(e.pointerId);
    place(p.x, p.y);
  });
  canvas.addEventListener('pointermove', (e) => {
    if (!dragging) return;
    const p = at(e);
    place(p.x, p.y);
  });
  canvas.addEventListener('pointerup', drop);
  canvas.addEventListener('pointercancel', drop);
  // stops the page scrolling under a finger that is moving the robot
  canvas.addEventListener('touchmove', (e) => dragging && e.preventDefault(), { passive: false });
  canvas.addEventListener('keydown', (e) => {
    const s = 0.25,
      by: Record<string, [number, number]> = {
        ArrowLeft: [-s, 0],
        ArrowRight: [s, 0],
        ArrowUp: [0, -s],
        ArrowDown: [0, s],
      };
    if (!by[e.key]) return;
    e.preventDefault();
    place(rival.x + by[e.key][0], rival.y + by[e.key][1]);
  });
  for (const type of ['focus', 'blur']) canvas.addEventListener(type, () => (dirty = true));
  time.addEventListener('input', () => place(rival.x, rival.y)); // a smaller ring may push it inwards
  turn.addEventListener('input', redo);
  const io = new IntersectionObserver((es) => (shown = es[0].isIntersecting), {
    rootMargin: '120px',
  });
  io.observe(canvas);
  const size = new ResizeObserver(() => (dirty = true));
  size.observe(canvas);
  redo();
  raf = requestAnimationFrame(frame);
  return () => {
    alive = false;
    cancelAnimationFrame(raf);
    io.disconnect();
    size.disconnect();
  };
}
