// Footer ink drawing. Every line is a path so it can draw itself in (.ink in base.css).
// A fixed seed adds the hand-drawn wobble, so it looks the same on every visit.

let seed = 11;
const rnd = () => {
  seed = (Math.imul(seed, 1664525) + 1013904223) | 0;
  return ((seed >>> 8) & 0xffff) / 0xffff;
};
const j = (v: number, a = 1.2) => +(v + (rnd() - 0.5) * a).toFixed(1); // wobble
let order = 0; // each stroke starts a bit after the last
const d = (step = 1) => `--d:${(order += step).toFixed(2)}`; // turned into ms at the end
const DRAW_MS = 2400;

function stroke(pts: [number, number][], cls = '', w = 2.2) {
  let p = `M${j(pts[0][0])} ${j(pts[0][1])}`;
  for (let i = 1; i < pts.length; i++) {
    const [x0, y0] = pts[i - 1],
      [x1, y1] = pts[i];
    const mx = (x0 + x1) / 2,
      my = (y0 + y1) / 2;
    p += ` Q${j(mx, 2.4)} ${j(my, 2.4)} ${j(x1)} ${j(y1)}`;
  }
  return `<path pathLength="1" class="${cls}" stroke-width="${w}" style="${d()}" d="${p}"/>`;
}
const path = (p: string, cls = '', w = 2.2, fill = false) =>
  `<path pathLength="1" class="${cls}${fill ? ' paper' : ''}" stroke-width="${w}" style="${d()}" d="${p}"/>`;
const circle = (x: number, y: number, r: number, cls = '', w = 2) =>
  `<circle pathLength="1" class="${cls}" stroke-width="${w}" style="${d()}" cx="${j(x, 0.8)}" cy="${j(y, 0.8)}" r="${r}"/>`;
// diagonal shading lines, clipped to a shape
function hatch(
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  gap: number,
  clip: string,
  slope = 1,
  w = 0.9,
) {
  let out = '';
  const h = y1 - y0;
  for (let x = x0 - h * slope; x < x1; x += gap)
    out += `<path pathLength="1" class="fine" stroke-width="${w}" style="${d(0.25)}" d="M${j(x, 1)} ${y1} L${j(x + h * slope, 1)} ${y0}"/>`;
  return `<g clip-path="url(#${clip})">${out}</g>`;
}

// dir 1 faces right, -1 faces left
function robot(cx: number, dir: 1 | -1, id: string, glow: boolean) {
  const g = 250,
    X = (dx: number) => cx + dir * dx;
  const dome = `M${X(-80)} 206 C${X(-80)} 150 ${X(-42)} 127 ${X(-6)} 127 C${X(32)} 127 ${X(66)} 150 ${X(66)} 206 Z`;
  const skirt = `M${X(-84)} 206 L${X(70)} 206 L${X(70)} 238 Q${X(70)} 244 ${X(62)} 244 L${X(-78)} 244 Q${X(-84)} 244 ${X(-84)} 238 Z`;
  const plough = `M${X(62)} 208 Q${X(88)} 214 ${X(98)} 248 L${X(70)} 248 Z`;
  let s = `<clipPath id="${id}-dome"><path d="${dome}"/></clipPath><clipPath id="${id}-skirt"><path d="${skirt}"/></clipPath>`;
  // shadow first, so the robot sits on it
  for (let k = 0; k < 4; k++)
    s += stroke(
      [
        [cx - 92 + k * 12, g + 4 + k * 2.4],
        [cx + 92 - k * 12, g + 4 + k * 2.4],
      ],
      'fine',
      1,
    );
  s +=
    path(skirt, '', 2.2, true) + hatch(cx - 90, 206, cx + 90, 244, 5.5, `${id}-skirt`, 0.35, 0.7);
  s += path(dome, '', 2.4, true);
  s += hatch(cx + 8, 127, cx + 90, 206, 6, `${id}-dome`); // sun is on the left
  s += stroke(
    [
      [X(-76), 198],
      [X(-6), 201],
      [X(62), 198],
    ],
    '',
    1.4,
  ); // trim ring
  s += path(plough, '', 2, true);
  for (const [dx, dy] of [
    [74, 226],
    [82, 236],
    [70, 238],
  ] as const)
    s += circle(X(dx), dy, 1.4, 'dot', 1.2); // rivets
  for (const dx of [-60, -36, -12]) s += circle(X(dx), 226, 1.6, 'dot', 1.2);
  // wheel
  const wx = X(-14),
    wy = 226;
  s += circle(wx, wy, 24, 'paper', 2.4) + circle(wx, wy, 9, '', 1.6);
  for (let k = 0; k < 12; k++) {
    const a = (k * Math.PI) / 6;
    s += stroke(
      [
        [wx + Math.cos(a) * 19, wy + Math.sin(a) * 19],
        [wx + Math.cos(a) * 23.5, wy + Math.sin(a) * 23.5],
      ],
      'fine',
      1.2,
    );
  }
  for (let k = 0; k < 5; k++) {
    const a = k * 1.2566 + 0.3;
    s += circle(wx + Math.cos(a) * 5, wy + Math.sin(a) * 5, 0.9, 'dot', 1);
  }
  // lamp
  s += path(`M${X(-18)} 128 A12 12 0 0 1 ${X(6)} 128`, '', 1.8, true);
  if (glow)
    for (const a of [-0.5, 0, 0.5])
      s += stroke(
        [
          [X(-6) + Math.sin(a) * 16, 112 - Math.cos(a) * 4],
          [X(-6) + Math.sin(a) * 23, 104 - Math.cos(a) * 8],
        ],
        'lit',
        1.6,
      );
  // antenna
  const tip: [number, number] = [X(-46), 70];
  s +=
    stroke([[X(-30), 134], [X(-38), 104], tip], '', 1.6) +
    circle(tip[0], tip[1], 5, glow ? 'lit-fill' : 'paper', 1.6);
  return s;
}

export function inkFooter() {
  seed = 11;
  order = 0;
  const g = 250;
  let back = '',
    fore = '',
    notes = '';
  // horizon and sun
  back +=
    stroke(
      [
        [0, 196],
        [160, 195],
      ],
      'fine',
      1.2,
    ) +
    stroke(
      [
        [262, 196],
        [400, 197],
      ],
      'fine',
      1.2,
    ) +
    stroke(
      [
        [790, 196],
        [860, 196],
      ],
      'fine',
      1.2,
    ) +
    stroke(
      [
        [1140, 196],
        [1200, 195],
      ],
      'fine',
      1.2,
    );
  back +=
    path(`M164 196 A47 47 0 0 1 258 196`, '', 1.8) +
    `<clipPath id="sun"><path d="M164 196 A47 47 0 0 1 258 196 Z"/></clipPath>`;
  let sun = '';
  for (let y = 156; y < 196; y += 6)
    sun += `<path pathLength="1" class="fine" stroke-width="1" style="${d(0.3)}" d="M${j(150)} ${y} L${j(272)} ${y}"/>`;
  back += `<g clip-path="url(#sun)">${sun}</g>`;
  for (const [x, y, w] of [
    [40, 210, 26],
    [118, 218, 18],
    [300, 212, 22],
    [348, 222, 14],
    [820, 208, 16],
  ] as const)
    back += path(`M${x} ${y} q${w / 4} -4 ${w / 2} 0 t${w / 2} 0`, 'fine', 1);
  // ring mat, rope and grass
  back += stroke(
    [
      [0, g],
      [300, g + 1],
      [600, g],
      [906, g],
    ],
    '',
    2.6,
  );
  for (const x of [110, 190, 270])
    back += stroke(
      [
        [x, g + 3],
        [x + 18, g + 3],
      ],
      '',
      2,
    );
  back += stroke(
    [
      [338, g + 3],
      [372, g + 3],
    ],
    'fine',
    3.2,
  ); // a start line
  back +=
    `<clipPath id="rope"><circle cx="918" cy="238" r="12"/></clipPath>` +
    circle(918, 238, 12, 'paper', 2.2) +
    hatch(904, 226, 932, 250, 4.5, 'rope', -0.8, 1);
  back += stroke(
    [
      [930, g],
      [948, g],
      [948, 264],
      [1200, 264],
    ],
    '',
    2.4,
  );
  back +=
    `<clipPath id="cliff"><path d="M948 250 L948 264 L1200 264 L1200 320 L940 320 Z"/></clipPath>` +
    hatch(948, 264, 1200, 320, 7, 'cliff', 0.6, 0.8);
  for (const x of [962, 984, 1046, 1074, 1150, 1176])
    back +=
      stroke(
        [
          [x, 264],
          [x - 3, 254],
        ],
        'fine',
        1.1,
      ) +
      stroke(
        [
          [x + 4, 264],
          [x + 6, 252],
        ],
        'fine',
        1.1,
      ) +
      stroke(
        [
          [x + 8, 264],
          [x + 12, 257],
        ],
        'fine',
        1.1,
      );
  // lantern
  back +=
    stroke(
      [
        [1006, 264],
        [1006, 182],
      ],
      '',
      2.2,
    ) +
    path('M994 152 L1018 152 L1016 180 L996 180 Z', '', 1.8, true) +
    path('M990 152 L1006 140 L1022 152 Z', '', 1.8, true);
  back += `<path class="flame" style="${d()}" d="M1006 176 q-6 -8 0 -18 q6 10 0 18 Z"/>`;
  for (const a of [-1.2, -0.6, 0, 0.6, 1.2])
    back += stroke(
      [
        [1006 + Math.sin(a) * 24, 166 - Math.cos(a) * 20],
        [1006 + Math.sin(a) * 34, 166 - Math.cos(a) * 30],
      ],
      'lit',
      1.4,
    );
  // fir tree
  back += stroke(
    [
      [1110, 264],
      [1112, 96],
    ],
    '',
    2,
  );
  for (let k = 0; k < 9; k++) {
    const y = 108 + k * 17,
      w = 14 + k * 6.5;
    back +=
      stroke(
        [
          [1111, y],
          [1111 - w * 0.6, y + 7],
          [1111 - w, y + 16],
        ],
        'fine',
        1.4,
      ) +
      stroke(
        [
          [1111, y],
          [1111 + w * 0.6, y + 7],
          [1111 + w, y + 16],
        ],
        'fine',
        1.4,
      );
  }
  // robots
  const pusher = robot(505, 1, 'rl', true),
    pushed = robot(706, -1, 'rr', false);
  // speed lines, dust, and a burst where they meet
  for (const [x0, x1, y] of [
    [318, 392, 152],
    [340, 404, 176],
    [310, 388, 200],
  ] as const)
    fore += stroke(
      [
        [x0, y],
        [x1, y],
      ],
      'fine',
      1.4,
    );
  fore +=
    path('M448 246 a7 7 0 1 1 10 -6', 'fine', 1.2) +
    path('M428 242 a9 9 0 1 1 14 -8', 'fine', 1.2) +
    path('M412 246 a5 5 0 1 1 8 -4', 'fine', 1.2);
  for (const a of [-2.2, -1.6, -1, -0.4, 0.4, 1])
    fore += stroke(
      [
        [605 + Math.cos(a) * 9, 232 + Math.sin(a) * 9],
        [605 + Math.cos(a) * 20, 232 + Math.sin(a) * 20],
      ],
      'lit',
      1.5,
    );
  // margin notes
  const note = (pts: [number, number][], x: number, y: number, text: string, anchor = 'start') =>
    `<g class="note">${stroke(pts, 'fine', 0.9)}${circle(pts[0][0], pts[0][1], 2.2, 'dot', 1)}<text x="${x}" y="${y}" text-anchor="${anchor}" style="${d()}">${text}</text></g>`;
  notes += note(
    [
      [548, 150],
      [578, 50],
      [596, 50],
    ],
    602,
    54,
    '15 sensors in',
  );
  notes += note(
    [
      [480, 236],
      [446, 298],
      [430, 298],
    ],
    424,
    302,
    '2 wheel powers out',
    'end',
  );
  notes += note(
    [
      [918, 224],
      [918, 60],
      [932, 60],
    ],
    938,
    64,
    'the ring narrows from 30 s',
  );
  notes += `<text class="fig" x="24" y="302" style="${d()}">fig. 1, the push</text>`;
  const svg = `<svg class="ink" viewBox="0 28 1200 292" preserveAspectRatio="xMidYMax slice" role="img" aria-label="Pen drawing: one sumo robot shoves another toward the rope at the edge of the ring, at sunset.">
  <g class="ink-back">${back}</g><g class="bot bot-l">${pusher}</g><g class="bot bot-r">${pushed}</g><g class="ink-fore">${fore}</g><g class="notes">${notes}</g></svg>`;
  return svg.replace(/--d:([\d.]+)/g, (_, n) => `--d:${Math.round((+n / order) * DRAW_MS)}`);
}
