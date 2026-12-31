// how big each network is against how it did. every dot is named, and is a link to its bot
import { type Data, esc } from '../data';
import type { Cleanup } from './shared';

type Box = { x0: number; y0: number; x1: number; y1: number };
const hit = (a: Box, b: Box) => a.x0 < b.x1 && a.x1 > b.x0 && a.y0 < b.y1 && a.y1 > b.y0;

export function mountSizeChart(box: HTMLElement, data: Data): Cleanup {
  const dots = data.standings.map((s) => ({ s, e: data.byId.get(s.id)! }));
  let width = 0;
  function draw() {
    const pad = getComputedStyle(box),
      W = Math.floor(box.clientWidth - parseFloat(pad.paddingLeft) - parseFloat(pad.paddingRight));
    if (W < 100 || W === width) return;
    width = W;
    const small = W < 640,
      H = small ? 480 : 440,
      L = small ? 34 : 44,
      R = small ? 10 : 24,
      T = 14,
      B = 50,
      FS = small ? 11 : 13;
    const lo = Math.log10(200),
      hi = Math.log10(50000),
      x = (n: number) => L + ((Math.log10(n) - lo) / (hi - lo)) * (W - L - R),
      y = (p: number) => T + (1 - (p - 15) / 60) * (H - T - B);
    const pts = dots.map(({ s, e }) => ({ s, e, x: x(e.parameters), y: y(s.pointsPct) }));
    // each name goes on the first free side of its dot
    const taken: Box[] = pts.map((p) => ({ x0: p.x - 8, y0: p.y - 8, x1: p.x + 8, y1: p.y + 8 }));
    const ticksX = W < 330 ? [300, 3000, 30000] : [300, 1000, 3000, 10000, 30000],
      ticksY = [20, 40, 60];
    for (const v of ticksY) taken.push({ x0: 0, x1: L - 4, y0: y(v) - 8, y1: y(v) + 8 });
    const pen = document.createElement('canvas').getContext('2d')!;
    pen.font = `500 ${FS}px system-ui, -apple-system, sans-serif`;
    const room = (p: (typeof pts)[0]) =>
      Math.min(...pts.filter((q) => q !== p).map((q) => Math.hypot(q.x - p.x, q.y - p.y)));
    const names = new Map<(typeof pts)[0], string>();
    let tries = 0,
      seed = 7;
    const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
    const label = (p: (typeof pts)[0]) => {
      const w = pen.measureText(p.e.name).width + 2,
        h = FS + 3;
      const sides = [
        { a: 'start', dx: 13, dy: 0 },
        { a: 'end', dx: -13, dy: 0 },
        { a: 'middle', dx: 0, dy: -19 },
        { a: 'middle', dx: 0, dy: 20 },
        { a: 'start', dx: 9, dy: -14 },
        { a: 'end', dx: -9, dy: -14 },
        { a: 'start', dx: 9, dy: 15 },
        { a: 'end', dx: -9, dy: 15 },
      ];
      const at = (side: (typeof sides)[0]) => {
        const left = p.x + side.dx - (side.a === 'end' ? w : side.a === 'middle' ? w / 2 : 0);
        return { x0: left, x1: left + w, y0: p.y + side.dy - h / 2, y1: p.y + side.dy + h / 2 };
      };
      // how far a dot is from the name. a name should be closest to its own dot
      const gap = (q: (typeof pts)[0], b: Box) =>
        Math.hypot(Math.max(b.x0 - q.x, q.x - b.x1, 0), Math.max(b.y0 - q.y, q.y - b.y1, 0));
      const free = sides.filter((side) => {
        const b = at(side);
        return b.x0 >= 2 && b.x1 <= W && b.y1 <= H - B && !taken.some((t) => hit(b, t));
      });
      // later tries sometimes pass over a good place, which can leave room for another name
      const clear = free.find(
          (x) =>
            (!tries || rnd() > 0.25) && pts.every((q) => q === p || gap(q, at(x)) > gap(p, at(x))),
        ),
        side = clear ?? free[0];
      if (!side) return 0;
      taken.push(at(side));
      names.set(
        p,
        `<text x="${(p.x + side.dx).toFixed(1)}" y="${(p.y + side.dy + FS * 0.35).toFixed(1)}" text-anchor="${side.a}">${esc(p.e.name)}</text>`,
      );
      return clear ? 3 : 2;
    };
    // the most crowded dots choose first. a dot left without a good place goes to the front of the
    // next try, and the best try is shown. the numbers are fixed, so the chart is always the same
    let order = [...pts].sort((a, b) => room(a) - room(b)),
      best = new Map(names),
      most = 0;
    const fixed = taken.length;
    for (; tries < 300 && most < 3 * pts.length; tries++) {
      taken.length = fixed;
      names.clear();
      const marks = new Map(order.map((p) => [p, label(p)])),
        total = [...marks.values()].reduce((a, b) => a + b, 0);
      if (total > most) {
        most = total;
        best = new Map(names);
      }
      const poor = order.filter((p) => marks.get(p)! < 3).reverse();
      order = [...poor, ...order.filter((p) => !poor.includes(p))];
    }
    box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" style="font-size:${FS}px" role="group" aria-label="Share of points against the number of weights and biases, one dot per network">
      <g class="size-grid" aria-hidden="true">${ticksY.map((v) => `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}"/><text x="${L - 8}" y="${y(v) + 4}" text-anchor="end">${v}%</text>`).join('')}
      ${ticksX.map((v) => `<text x="${x(v)}" y="${H - B + 20}" text-anchor="middle">${v.toLocaleString('en-US')}</text>`).join('')}
      <text class="size-axis" x="${(L + W - R) / 2}" y="${H - 6}" text-anchor="middle">${small ? 'Weights and biases' : 'Weights and biases (each step is about three times the last)'}</text><text class="size-axis" x="${L + 6}" y="${T + 8}">Share of points</text></g>
      ${pts.map((p) => `<a href="#/bot/${esc(p.e.id)}" aria-label="${esc(p.e.name)}: ${p.e.parameters.toLocaleString('en-US')} weights and biases, ${p.s.pointsPct.toFixed(1)}% of the points"><circle class="size-hit" cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="${Math.min(18, Math.max(6.5, room(p) / 2)).toFixed(1)}"/><circle class="size-dot" cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="6.5" fill="${esc(p.e.color)}"/>${best.get(p) ?? ''}</a>`).join('')}</svg><p class="size-tip" hidden></p>`;
    const tip = box.querySelector<HTMLElement>('.size-tip')!;
    box.querySelectorAll('a').forEach((a, i) => {
      const p = pts[i];
      const show = () => {
        tip.innerHTML = `<b>${esc(p.e.name)}</b>${p.e.parameters.toLocaleString('en-US')} weights and biases, ${p.s.pointsPct.toFixed(1)}% of the points`;
        tip.hidden = false;
        const w = tip.offsetWidth,
          h = tip.offsetHeight;
        const px = parseFloat(pad.paddingLeft),
          py = parseFloat(pad.paddingTop);
        tip.style.left = `${px + Math.max(0, Math.min(W - w, p.x - w / 2))}px`;
        tip.style.top = `${py + (p.y - h - 16 < 0 ? p.y + 16 : p.y - h - 16)}px`;
      };
      const hide = () => (tip.hidden = true);
      a.addEventListener('pointerenter', show);
      a.addEventListener('pointerleave', hide);
      a.addEventListener('focus', show);
      a.addEventListener('blur', hide);
    });
  }
  let raf = 0;
  const watch = new ResizeObserver(() => {
    cancelAnimationFrame(raf);
    raf = requestAnimationFrame(draw);
  });
  watch.observe(box);
  draw();
  return () => {
    watch.disconnect();
    cancelAnimationFrame(raf);
  };
}
