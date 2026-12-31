// the pen drawing of two robots shoving, for shove.ts. the machine is the one in the 3D ring, seen
// from the side: flat-sided body, sensor slot, top plate, treaded wheel, steel plough.
// everything is drawn three times with a different wobble. shown in turn, the lines shimmer
// like a drawing animated by hand
type P = [number, number];
const TAKES = 3;
export const SIZE = 200; // one robot, back to plough tip, in drawing units
export const WHEEL = { x: -20, r: 25 };
const TOP = -62; // the top plate
const AERIAL = -41;

// a pen with a fixed wobble, so the drawing is the same on every visit
class Pen {
  constructor(private seed: number) {}
  n = 0; // strokes so far, which is the order they are inked in
  rnd() {
    this.seed = (Math.imul(this.seed, 1664525) + 1013904223) | 0;
    return ((this.seed >>> 8) & 0xffff) / 0xffff;
  }
  j = (v: number, a = 1.1) => +(v + (this.rnd() - 0.5) * a).toFixed(1);
  // one line from a to b, bowed a little, running slightly past its ends
  private to([x0, y0]: P, [x1, y1]: P, past: number) {
    const l = Math.hypot(x1 - x0, y1 - y0) || 1,
      ox = ((x1 - x0) / l) * past,
      oy = ((y1 - y0) / l) * past,
      { j } = this;
    return `M${j(x0 - ox)} ${j(y0 - oy)}Q${j((x0 + x1) / 2, 1.8)} ${j((y0 + y1) / 2, 1.8)} ${j(x1 + ox)} ${j(y1 + oy)}`;
  }
  mark(d: string, cls = '', w = 2.2) {
    return `<path pathLength="1" class="${cls}" stroke-width="${w}" style="--n:${this.n++}" d="${d}"/>`;
  }
  line(pts: P[], cls = '', w = 2.2, past = 0.6) {
    return this.mark(
      pts
        .slice(1)
        .map((p, i) => this.to(pts[i], p, past))
        .join(''),
      cls,
      w,
    );
  }
  fill(pts: P[], cls: string, shake = 0.8) {
    const { j } = this;
    return `<path class="${cls}" style="--n:${this.n}" d="M${pts.map(([x, y]) => `${j(x, shake)} ${j(y, shake)}`).join('L')}Z"/>`;
  }
  // a circle as a hand draws one: not quite round, the end running past the start
  ring(x: number, y: number, r: number, cls = '', w = 2) {
    const a0 = this.rnd() * 6.28,
      pts = Array.from({ length: 10 }, (_, i): P => {
        const a = a0 + (i / 8) * 6.28;
        return [this.j(x + Math.cos(a) * r, r * 0.05), this.j(y + Math.sin(a) * r, r * 0.05)];
      });
    let d = `M${pts[0]}`;
    for (let i = 1; i < 9; i++) {
      const [p, q] = [pts[i], pts[i + 1]];
      d += `Q${p} ${(p[0] + q[0]) / 2} ${(p[1] + q[1]) / 2}`;
    }
    return this.mark(d, cls, w);
  }
  // shading: parallel lines across a shape with no dents
  shade(shape: P[], gap: number, angle: number, cls = 'fine', w = 1.1) {
    const nx = -Math.sin(angle),
      ny = Math.cos(angle),
      at = shape.map(([x, y]) => x * nx + y * ny),
      end = Math.max(...at);
    let d = '';
    for (let c = Math.min(...at) + gap * 0.6; c < end; c += gap * (0.8 + this.rnd() * 0.4)) {
      const cut: P[] = [];
      shape.forEach((p, i) => {
        const k = (i + 1) % shape.length;
        if (at[i] < c === at[k] < c) return;
        const t = (c - at[i]) / (at[k] - at[i]),
          q = shape[k];
        cut.push([p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t]);
      });
      if (cut.length === 2) d += this.to(cut[0], cut[1], -0.8);
    }
    return d ? this.mark(d, cls, w) : '';
  }
}

// points written as 'x,y x,y'
const path = (s: string) => s.split(' ').map((p) => p.split(',').map(Number) as P);
const mix = (a: P, b: P, t: number): P => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];

// dir 1 faces right, -1 faces left. the light always comes from the left
function draw(seed: number, dir: 1 | -1) {
  const pen = new Pen(seed),
    at = (x: number, y: number): P => [dir * x, y],
    all = (pts: P[]) => pts.map(([x, y]) => at(x, y));
  // half of the sixteen sides are on this side of the body
  const C = -8,
    corner = (deg: number, r: number, y: number, sag: number): P => {
      const a = (deg * Math.PI) / 180;
      return [C + r * Math.cos(a), y + sag * Math.sin(a)];
    },
    row = (r: number, y: number, sag: number) =>
      Array.from({ length: 9 }, (_, k) => corner(k * 22.5, r, y, sag));
  const top = row(35, TOP, 3),
    far = row(35, TOP, -3),
    rim = row(72, -33, 5),
    low = row(69, -14, 5);

  let aerial = pen.line(
    all([
      [AERIAL, TOP],
      [AERIAL - 4, -92],
      [AERIAL - 11, -124],
    ]),
    '',
    1.8,
  );
  aerial += pen.ring(...at(AERIAL - 11.6, -127), 2.6, 'tint', 1.4);
  aerial += pen.ring(...at(AERIAL, TOP - 1), 2.4, 'paper', 1.4);

  let body = '';
  // the far wheel, just showing under the body
  body +=
    pen.fill(all(path('-2,-14 26,-14 22,-1 4,-1')), 'dark') +
    pen.line(all(path('0,-10 5,-1 21,-1 26,-10')), 'fine', 1.6);
  const shell = [...[...top].reverse(), rim[0], ...low, rim[8]];
  body += pen.fill(all(shell), 'paper');
  // a loose wash of its colour, not quite inside the lines
  body += pen.fill(
    all(shell).map(([x, y]): P => [x - 2.5, y + 1.8]),
    'wash',
    4,
  );
  // each flat side, darker the further it turns from the light
  for (let k = 0; k < 8; k++) {
    const side = all([rim[k], rim[k + 1], top[k + 1], top[k]]),
      skirt = all([rim[k], rim[k + 1], low[k + 1], low[k]]),
      turn = dir === 1 ? k : 7 - k; // 0 is the far right
    // its colour is in the ink: close lines away from the light, and a second set across the darkest
    const gap = [2.3, 2.6, 3, 3.5, 4, 4.6, 5.4, 6.4][turn];
    body += pen.shade(side, gap, 1.05 + turn * 0.1, 'shade', 1.5);
    body += pen.shade(skirt, gap * 1.1, 1.75, 'shade', 1.5);
    if (turn < 3) body += pen.shade(side, gap * 1.5, 2.3, 'shade', 1.1);
    if (k) body += pen.line([side[0], side[3]], 'fine', 1.2, 0);
  }
  body +=
    pen.line(all(low), '', 2.4) +
    pen.line(all([rim[0], low[0]]), '', 2.2) +
    pen.line(all([rim[8], low[8]]), '', 2.2);
  body += pen.line(all(rim), '', 2) + pen.line(all(rim.map(([x, y]): P => [x, y + 3])), 'fine', 1);
  body += pen.line(all([rim[0], top[0]]), '', 2.6) + pen.line(all([rim[8], top[8]]), '', 2.6);
  for (const deg of [35, 145, 163])
    body += pen.ring(...at(...corner(deg, 70, -23, 5)), 1.3, 'dot', 1);
  // the slot it sees through
  const slot = (t: number) =>
      [6, 22.5, 45, 67.5, 84].map((g) => mix(corner(g, 72, -33, 5), corner(g, 35, TOP, 3), t)),
    under = slot(0.4),
    over = slot(0.68);
  body += pen.fill(all([...under, ...[...over].reverse()]), 'dark');
  body += pen.line(all([...under, over[4], ...[...over].reverse().slice(1), under[0]]), '', 1.6);
  body += pen.line(all(slot(0.54).slice(1, 3)), 'tinted', 2);
  // the top plate and what is bolted to it
  body += pen.fill(all([...top, ...[...far].reverse()]), 'dark');
  body += pen.line(all(far), '', 1.6) + pen.line(all(top), '', 2);
  body += pen.fill(
    all([
      [-32, TOP - 9],
      [-15, TOP - 9],
      [-15, TOP + 1],
      [-32, TOP + 1],
    ]),
    'dark',
  );
  for (let x = -32; x < -14; x += 3.6)
    body += pen.line(
      all([
        [x, TOP + 1],
        [x, TOP - 9],
      ]),
      '',
      1.5,
      0,
    );
  const can = (x: number, w: number, h: number, cls: string) =>
    pen.fill(
      all([
        [x - w, TOP + 1],
        [x - w, TOP - h],
        [x + w, TOP - h],
        [x + w, TOP + 1],
      ]),
      cls,
    ) +
    pen.line(
      all([
        [x - w, TOP + 1],
        [x - w, TOP - h],
        [x + w, TOP - h],
        [x + w, TOP + 1],
      ]),
      '',
      1.6,
    ) +
    pen.line(
      all([
        [x - w, TOP - h + 2.6],
        [x + w, TOP - h + 2.6],
      ]),
      'fine',
      1,
    );
  body += can(-3, 9, 5, 'tint-soft') + can(16, 6, 12, 'dark');
  body += pen.shade(
    all([
      [13, TOP],
      [13, TOP - 10],
      [22, TOP - 10],
      [22, TOP],
    ]),
    2.6,
    1.57,
    'fine',
    1,
  );
  // the plough: a curved steel blade
  const blade = path('59,-41 67,-43 75,-30 84,-17 94,-7 104,-0.6 70,-0.6 62,-12');
  body += pen.fill(all(blade), 'paper') + pen.fill(all(blade), 'steel');
  body += pen.shade(
    all(path('61,-39 67,-41 71,-28 78,-14 72,-3 63,-12')),
    3.4,
    dir === 1 ? 2.5 : 0.64,
    'fine',
    1,
  );
  body += pen.line(all([...blade, blade[0]]), '', 2.4);
  for (const [x, y] of path('66,-31 73,-11')) body += pen.ring(...at(x, y), 1.5, 'dot', 1);

  // the wheel, with treads that show it turning
  const w = at(WHEEL.x, -WHEEL.r),
    spoke = (a: number, r0: number, r1: number): P[] =>
      [r0, r1].map((r): P => [w[0] + Math.cos(a) * r, w[1] + Math.sin(a) * r]);
  let wheel = '';
  const treads = Array.from({ length: 18 }, (_, i) =>
    spoke(i * 0.349, WHEEL.r - 4.5, WHEEL.r - 0.4),
  );
  wheel += pen.fill(
    Array.from({ length: 18 }, (_, i) => spoke(i * 0.349, 0, WHEEL.r - 1)[1]),
    'dark',
  );
  wheel += pen.ring(...w, WHEEL.r - 1, '', 2.6);
  for (const t of treads) wheel += pen.line(t, '', 2.2, 0);
  wheel += pen.ring(...w, WHEEL.r - 7, 'fine', 1.2) + pen.ring(...w, 10, 'steel', 1.8);
  for (let i = 0; i < 5; i++) wheel += pen.line(spoke(i * 1.2566 + 0.4, 3.4, 9), '', 1.6, 0);
  wheel += pen.ring(...w, 2.6, 'dot', 1);
  // the guard over it
  const arch = (r: number) => Array.from({ length: 7 }, (_, i) => spoke(3.45 + i * 0.4, 0, r)[1]);
  const guard =
    pen.fill([...arch(33), ...arch(28).reverse()], 'dark') +
    pen.line(arch(28), '', 1.6) +
    pen.line(arch(33), '', 2.4);
  return { aerial, body, wheel, guard, strokes: pen.n };
}

export function inkRobot(dir: 1 | -1) {
  const takes = Array.from({ length: TAKES }, (_, i) => draw(17 + i * 101, dir)),
    part = (k: 'aerial' | 'body' | 'wheel' | 'guard') =>
      takes.map((t, i) => `<g class="take t${i}">${t[k]}</g>`).join(''),
    pen = new Pen(5),
    x = (v: number) => dir * v;
  // what is left over a robot when it is done: light for the winner, smoke for the loser
  const rays = [-0.75, -0.25, 0.25, 0.75]
    .map((a) =>
      pen.line(
        [
          [x(-3) + Math.sin(a) * 15, TOP - 4 - Math.cos(a) * 15],
          [x(-3) + Math.sin(a) * 25, TOP - 4 - Math.cos(a) * 25],
        ],
        '',
        2.4,
      ),
    )
    .join('');
  const s = -dir, // drifts back over the body
    smoke =
      pen.mark(
        `M${x(6)} ${TOP - 12}q${9 * s} -7 ${2 * s} -14t${5 * s} -16q${7 * s} -8 ${16 * s} -3t${-4 * s} 9q${-8 * s} 1 ${-6 * s} -6`,
        '',
        1.8,
      ) + pen.mark(`M${x(12)} ${TOP - 16}q${7 * s} -8 ${1 * s} -14t${3 * s} -13`, 'fine', 1.4);
  const speed = path('-54,34 -34,52 -14,26')
    .map(([y, l]) =>
      pen.line(
        [
          [x(-92), y],
          [x(-92 - l), y],
        ],
        'fine',
        1.8,
      ),
    )
    .join('');
  return `<svg class="shove-bot" viewBox="${dir === 1 ? -96 : -104} -134 ${SIZE} 138" style="--strokes:${takes[0].strokes};--dir:${dir}" aria-hidden="true"><g class="tilt" style="transform-origin:${x(WHEEL.x)}px 0"><g class="aerial" style="transform-origin:${x(AERIAL)}px ${TOP}px">${part('aerial')}</g>${part('body')}<g class="wheel" style="transform-origin:${x(WHEEL.x)}px ${-WHEEL.r}px">${part('wheel')}</g>${part('guard')}</g><g class="rays">${rays}</g><g class="smoke">${smoke}</g><g class="speed">${speed}</g></svg>`;
}

// the place: the sea behind, the ground, and the rope at each end of the ring
export function inkPlace() {
  const pen = new Pen(23),
    long = (y: number, from = 0, to = 1000, step = 90, shake = 0.9) => {
      let d = `M${from} ${y}`;
      for (let x = from + step; x <= to; x += step) d += `L${x} ${pen.j(y, shake)}`;
      return d;
    };
  let sun = '';
  for (let y = -5; y > -30; y -= 5.5) {
    const w = Math.sqrt(31 * 31 - y * y) - 2;
    sun += pen.line(
      [
        [-w, y],
        [w, y],
      ],
      'fine',
      1.2,
      0,
    );
  }
  const arc = pen.mark(
    'M-32 0C-32.6 -17.5 -18 -32.4 0.4 -31.8C17.4 -32.2 32.4 -17.9 31.8 0',
    '',
    1.8,
  );
  const rope = () =>
    pen.fill(
      Array.from({ length: 10 }, (_, i): P => [
        Math.cos(i * 0.628) * 8,
        -8 + Math.sin(i * 0.628) * 8,
      ]),
      'paper',
    ) +
    pen.ring(0, -8, 8, '', 1.8) +
    pen.shade(path('-5,-13 5,-13 7,-8 4,-2 -4,-2 -7,-8'), 4, -0.9, 'fine', 1.3);
  const tuft = (x: number) =>
    pen.line(
      [
        [x, 0],
        [x - 4, -10],
      ],
      'fine',
      1.4,
    ) +
    pen.line(
      [
        [x + 3, 0],
        [x + 4, -14],
      ],
      'fine',
      1.4,
    ) +
    pen.line(
      [
        [x + 6, 0],
        [x + 12, -9],
      ],
      'fine',
      1.4,
    );
  const end = (s: 1 | -1) =>
    `<svg class="shove-end ${s < 0 ? 'l' : 'r'}" viewBox="-60 -24 120 24" aria-hidden="true">${tuft(s * 26)}${tuft(s * 46)}${rope()}</svg>`;
  return `<svg class="shove-sea" viewBox="0 0 1000 40" preserveAspectRatio="none" aria-hidden="true"><path d="${long(10, 0, 590)}${long(10, 640, 1000)}"/><path d="${long(20, 120, 210, 30)}${long(24, 700, 850, 30)}${long(30, 420, 480, 30)}"/></svg><svg class="shove-sun" viewBox="-34 -34 68 35" aria-hidden="true">${arc}${sun}</svg>${end(-1)}${end(1)}<svg class="shove-ground" viewBox="0 0 1000 6" preserveAspectRatio="none" aria-hidden="true"><path d="${long(3, 0, 1000, 40, 1.4)}"/><path class="fine" d="${long(3.6, 30, 990, 60, 2.6)}"/></svg>`;
}

// pen shading for the bar, as tiles that repeat: leaning right, leaning left, and dots
export function inkTiles() {
  const pen = new Pen(41),
    W = 66,
    H = 16;
  const wrap = (x: number, f: (x: number) => string) => f(x) + f(x - W) + f(x + W);
  const lean = (s: 1 | -1) => {
    let d = '';
    for (let x = 0; x < W; x += 5.5) {
      const [a, b, c] = [pen.j(x, 1.6), pen.j(x + s * 5, 1.4), pen.j(x + s * 10, 1.6)];
      d += wrap(0, (o) => `M${a + o} ${H + 1}Q${b + o} ${H / 2} ${c + o} -1`);
    }
    return `<path d="${d}" fill="none" stroke="#000" stroke-width="1.9"/>`;
  };
  let dots = '';
  for (let i = 0; i < 26; i++) {
    const x = pen.j((i * W) / 26, 1.5),
      y = pen.j([3, 8.4, 13][i % 3], 2.4),
      r = pen.j(1.1, 0.5);
    dots += wrap(x, (v) => `<circle cx="${v.toFixed(1)}" cy="${y}" r="${r}"/>`);
  }
  const tile = (s: string) =>
    `url("data:image/svg+xml,${encodeURIComponent(`<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">${s}</svg>`)}")`;
  return [tile(lean(1)), tile(dots), tile(lean(-1))];
}

// what flies when they meet, around the point where the ploughs touch. fresh lines every time
export function inkHit() {
  const pen = new Pen((Math.random() * 1e9) | 0),
    rnd = () => pen.rnd();
  const burst = Array.from({ length: 11 }, (_, i) => {
    const a = -Math.PI * (0.03 + (0.94 * (i + rnd() * 0.6)) / 11),
      r = i % 2 ? 26 + rnd() * 12 : 42 + rnd() * 20;
    return pen.line(
      [
        [Math.cos(a) * 13, -12 + Math.sin(a) * 13],
        [Math.cos(a) * r, -12 + Math.sin(a) * r],
      ],
      i % 3 ? 'hot' : '',
      i % 2 ? 1.8 : 2.8,
    );
  }).join('');
  // ink drops, and a few loose nuts and bolts
  const drops = Array.from(
    { length: 9 },
    (_, i) =>
      `<ellipse class="fly ${i % 2 ? 'mine' : 'theirs'}" rx="${(1.6 + rnd() * 2.2).toFixed(1)}" ry="${(1.4 + rnd() * 1.6).toFixed(1)}"/>`,
  ).join('');
  const hex = Array.from({ length: 6 }, (_, i): P => [
    Math.cos(i * 1.047) * 5,
    Math.sin(i * 1.047) * 5,
  ]);
  const nut = `<g class="fly part">${pen.fill(hex, 'paper')}${pen.line([...hex, hex[0]], '', 1.6)}${pen.ring(0, 0, 2, '', 1.2)}</g>`,
    bolt = `<g class="fly part">${pen.line(path('-6,-3.4 -6,3.4'), '', 2.6)}${pen.line(
      path('-6,0 7,0'),
      '',
      2.6,
    )}${pen.line(path('-1,-2 0,2 2,-2 3,2 5,-2'), '', 1)}</g>`;
  const curl = (x: number, r: number, s: number) =>
    pen.mark(`M${x} -2a${r} ${r} 0 1 ${s > 0 ? 1 : 0} ${s * r * 1.35} ${-r * 0.8}`, 'dust', 1.6);
  return `<svg class="shove-hit" viewBox="-150 -134 300 138" aria-hidden="true"><g class="burst">${burst}</g><g class="puffs">${curl(-46, 7, -1)}${curl(-62, 10, -1)}${curl(-84, 6, -1)}${curl(46, 7, 1)}${curl(62, 10, 1)}${curl(84, 6, 1)}</g>${drops}${nut}${bolt}</svg>`;
}

// "+1" by hand
export function inkPlusOne() {
  const pen = new Pen(9);
  return `<svg class="shove-plus" viewBox="0 0 26 18" aria-hidden="true">${pen.line(
    path('1,10 11,10'),
    '',
    2.2,
  )}${pen.line(path('6,5 6,15'), '', 2.2)}${pen.line(path('16,6 21,2 21,16'), '', 2.4)}</svg>`;
}
