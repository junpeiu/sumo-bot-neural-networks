// draws a network live, one dot per neuron
import { SENSOR_NAMES, MEMORY_NAMES } from './sim';
export const inputNames = (n: number) =>
  n > 15 ? [...SENSOR_NAMES, ...MEMORY_NAMES].slice(0, n) : SENSOR_NAMES.slice(0, n);
const POS = [255, 106, 61],
  NEG = [90, 169, 230];
const tone = (v: number, alpha = 1) => {
  const c = v >= 0 ? POS : NEG,
    k = Math.min(1, Math.abs(v));
  const mix = (i: number) => Math.round(38 + (c[i] - 38) * k);
  return `rgba(${mix(0)},${mix(1)},${mix(2)},${alpha})`;
};
// where every neuron sits on a canvas of this size
function place(net: any, w: number, h: number) {
  const sizes: number[] = [
    net.layers[0].weights[0].length,
    ...net.layers.map((l: any) => l.biases.length),
  ];
  const labels = w > 430,
    padL = labels ? 186 : 26,
    padR = labels ? 138 : 24,
    padY = 12,
    tall = h - 2 * padY;
  // a layer too big for one line of dots is drawn as a few lines side by side
  const lines = sizes.map((n) => Math.ceil(n / Math.max(1, Math.floor(tall / 5)))),
    rows = sizes.map((n, c) => Math.ceil(n / lines[c]));
  const GAP = 7,
    mid = (c: number) => padL + (w - padL - padR) * (c / (sizes.length - 1));
  return {
    sizes,
    labels,
    padL,
    rowHeight: (c: number) => tall / rows[c],
    x: (c: number, i: number) => mid(c) + ((i % lines[c]) - (lines[c] - 1) / 2) * GAP,
    y: (c: number, i: number) => padY + (tall * (Math.floor(i / lines[c]) + 0.5)) / rows[c],
  };
}
export type Neuron = `${number}:${number}`; // layer, position
// the neuron under a point, if there is one close by
export function neuronAt(canvas: HTMLCanvasElement, net: any, px: number, py: number) {
  const { sizes, x, y } = place(net, canvas.clientWidth, canvas.clientHeight);
  let best: Neuron | null = null,
    near = 14;
  sizes.forEach((n, c) => {
    for (let i = 0; i < n; i++) {
      const d = Math.hypot(px - x(c, i), py - y(c, i));
      if (d < near) {
        near = d;
        best = `${c}:${i}`;
      }
    }
  });
  return best as Neuron | null;
}
// the neuron an arrow key leads to: up and down inside a layer, left and right to the same height
// in the next one
export function stepNeuron(net: any, from: Neuron, key: string): Neuron | null {
  const sizes = [net.layers[0].weights[0].length, ...net.layers.map((l: any) => l.biases.length)],
    [c, i] = from.split(':').map(Number);
  if (key === 'ArrowUp' || key === 'ArrowDown')
    return `${c}:${Math.min(sizes[c] - 1, Math.max(0, i + (key === 'ArrowDown' ? 1 : -1)))}`;
  if (key !== 'ArrowLeft' && key !== 'ArrowRight') return null;
  const to = Math.min(sizes.length - 1, Math.max(0, c + (key === 'ArrowRight' ? 1 : -1)));
  return to === c ? from : `${to}:${Math.floor(((i + 0.5) / sizes[c]) * sizes[to])}`;
}
export function drawBrain(
  canvas: HTMLCanvasElement,
  net: any,
  trace: number[][] | null,
  off?: Set<Neuron>, // switched off by the visitor
  under?: Neuron | null, // under the pointer
) {
  const dpr = Math.min(window.devicePixelRatio, 2),
    w = canvas.clientWidth,
    h = canvas.clientHeight;
  if (!w || !h) return;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const g = canvas.getContext('2d')!;
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  const { sizes, labels, padL, rowHeight, x, y } = place(net, w, h),
    cols = sizes.length;
  const some = !!off?.size;
  const vals = sizes.map((n, c) =>
    Array.from({ length: n }, (_, i) =>
      some && off!.has(`${c}:${i}`) ? 0 : (trace?.[c]?.[i] ?? 0),
    ),
  );
  const val = (c: number, i: number) => vals[c][i];
  const wire = (c: number, j: number, o: number, v: number, alpha: number, width: number) => {
    g.strokeStyle = tone(v, alpha);
    g.lineWidth = width;
    g.beginPath();
    g.moveTo(x(c - 1, j), y(c - 1, j));
    g.lineTo(x(c, o), y(c, o));
    g.stroke();
  };
  // only the two strongest inputs per neuron, or it gets too busy
  for (let c = 1; c < cols; c++) {
    const L = net.layers[c - 1];
    // a wide layer shares the work out so thinly that its wires to the wheels would vanish:
    // show the five strongest, against the strongest one
    if (c === cols - 1 && sizes[c - 1] > 48) {
      L.weights.forEach((row: number[], o: number) => {
        const top = row
            .map((k, j) => [k * val(c - 1, j), j])
            .sort((a, b) => Math.abs(b[0]) - Math.abs(a[0]))
            .slice(0, 5),
          most = Math.abs(top[0][0]);
        if (most < 0.005) return;
        for (const [v, j] of top) {
          const k = Math.abs(v) / most;
          wire(c, j, o, Math.sign(v) * Math.max(0.5, k), 0.15 + 0.55 * k, 0.6 + 1.2 * k);
        }
      });
      continue;
    }
    for (let o = 0; o < sizes[c]; o++) {
      const row = L.weights[o];
      let b1 = -1,
        b2 = -1,
        v1 = 0,
        v2 = 0;
      for (let j = 0; j < row.length; j++) {
        const s = Math.abs(row[j] * val(c - 1, j));
        if (s > v1) {
          b2 = b1;
          v2 = v1;
          b1 = j;
          v1 = s;
        } else if (s > v2) {
          b2 = j;
          v2 = s;
        }
      }
      for (const [j, s] of [
        [b1, v1],
        [b2, v2],
      ] as const) {
        if (j < 0 || s < 0.02) continue;
        wire(
          c,
          j,
          o,
          row[j] * val(c - 1, j),
          Math.min(0.75, 0.12 + s * 0.5),
          Math.min(2.2, 0.5 + s),
        );
      }
    }
  }
  for (let c = 0; c < cols; c++) {
    const r = Math.max(1.6, Math.min(6, rowHeight(c) / 2 - 1));
    for (let i = 0; i < sizes[c]; i++) {
      g.fillStyle = tone(val(c, i));
      g.beginPath();
      g.arc(x(c, i), y(c, i), r, 0, Math.PI * 2);
      g.fill();
      const cut = off?.has(`${c}:${i}`);
      g.strokeStyle = cut ? '#f2f0ea' : 'rgba(242,240,234,.22)';
      g.lineWidth = cut ? 1.25 : 0.75;
      g.stroke();
      if (cut) {
        const k = Math.max(3, r * 0.75);
        g.beginPath();
        g.moveTo(x(c, i) - k, y(c, i) - k);
        g.lineTo(x(c, i) + k, y(c, i) + k);
        g.moveTo(x(c, i) + k, y(c, i) - k);
        g.lineTo(x(c, i) - k, y(c, i) + k);
        g.stroke();
      }
      if (under === `${c}:${i}`) {
        g.strokeStyle = '#f2f0ea';
        g.lineWidth = 1.5;
        g.beginPath();
        g.arc(x(c, i), y(c, i), Math.max(6, r + 3), 0, Math.PI * 2);
        g.stroke();
      }
    }
  }
  g.font = '12px ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, monospace';
  g.textBaseline = 'middle';
  if (!labels) {
    // small screens: just say which end is which
    g.fillStyle = 'rgba(242,240,234,.72)';
    ['L', 'R'].forEach((n, i) => g.fillText(n, x(cols - 1, i) + 11, y(cols - 1, i)));
    g.save();
    g.translate(8, h / 2);
    g.rotate(-Math.PI / 2);
    g.textAlign = 'center';
    g.fillText('sensors', 0, 0);
    g.restore();
    g.textAlign = 'left';
  } else {
    const names = inputNames(sizes[0]);
    const step = sizes[0] > 20 ? 2 : 1;
    g.textAlign = 'right';
    for (let i = 0; i < sizes[0]; i += step) {
      g.fillStyle = 'rgba(242,240,234,.62)';
      g.fillText(names[i].length > 23 ? names[i].slice(0, 22) + '…' : names[i], padL - 12, y(0, i));
    }
    g.textAlign = 'left';
    ['Left wheel', 'Right wheel'].forEach((n, i) => {
      g.fillStyle = 'rgba(242,240,234,.8)';
      g.fillText(
        `${n} ${val(cols - 1, i) >= 0 ? '+' : ''}${val(cols - 1, i).toFixed(2)}`,
        x(cols - 1, i) + 12,
        y(cols - 1, i),
      );
    });
  }
}
