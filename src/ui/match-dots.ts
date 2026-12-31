// every scored match as one dot. the dots rearrange by length, by winner or by pairing,
// and clicking one plays that match
import { type FullData, type MatchRec, secs } from '../data';
import { RULES } from '../replay/sim';
import '../styles/features.css';

type View = 'length' | 'winner' | 'pairing';
const VIEWS: [View, string][] = [
  ['length', 'By length'],
  ['winner', 'By winner'],
  ['pairing', 'By pairing'],
];
type Mark = {
  x: number;
  y: number;
  text: string;
  align: CanvasTextAlign;
  strong?: boolean; // the first line of a note
  line?: number; // a line up the plot, this long
  rule?: number; // a line across the plot, this wide
};
const DRAW = '#5b6673';

export function matchDots(host: HTMLElement, data: FullData, pick: (m: MatchRec) => void) {
  const ms = data.matches,
    N = ms.length,
    ids = data.standings.map((s) => s.id),
    rank = new Map(ids.map((id, i) => [id, i])),
    name = (id: string) => data.byId.get(id)!.name,
    // "Claude Haiku" becomes "Haiku", for tight spots
    short = (id: string) => name(id).replace(/^(Claude|Gemini 4) /, ''),
    winner = (m: MatchRec) => (m.winner === null ? null : m.winner === 'a' ? m.a : m.b),
    draws = ms.filter((m) => m.winner === null).length;
  const bell = ms.filter((m) => m.winner === null && m.time >= RULES.duration - 0.01).length,
    lateWins = ms.filter((m) => m.winner !== null && m.time >= RULES.shrinkAt).length;
  host.innerHTML = `<div class="dots"><div class="dots-bar"><div class="seg" role="group" aria-label="Arrange the matches">${VIEWS.map(([v, label], i) => `<button type="button" class="seg-btn${i ? '' : ' on'}" data-view="${v}" aria-pressed="${!i}">${label}</button>`).join('')}</div><p class="dots-say" aria-live="polite"></p></div>
    <div class="dots-box"><canvas role="img" aria-label="${N.toLocaleString('en-US')} dots, one per match. The same results are listed match by match below and on the leaderboard."></canvas><div class="dots-tip" hidden></div></div>
    <div class="dots-key" role="group" aria-label="Pick out one network's wins">${ids.map((id, i) => `<button type="button" data-tone="${i + 1}" aria-pressed="false" style="--bot:${data.byId.get(id)!.color}"><i></i>${name(id)}</button>`).join('')}<button type="button" data-tone="0" aria-pressed="false" style="--bot:${DRAW}"><i></i>Draw</button></div></div>`;
  const canvas = host.querySelector('canvas')!,
    ctx = canvas.getContext('2d')!,
    tip = host.querySelector<HTMLElement>('.dots-tip')!,
    say = host.querySelector('.dots-say')!,
    key = host.querySelector<HTMLElement>('.dots-key')!;
  const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
  // drawn colour by colour, which is far quicker than switching for every dot
  const colors = [DRAW, ...ids.map((id) => data.byId.get(id)!.color)],
    tone = ms.map((m) => (m.winner === null ? 0 : 1 + rank.get(winner(m)!)!)),
    groups = colors.map((_, c) => ms.map((_, i) => i).filter((i) => tone[i] === c));
  const x = new Float32Array(N),
    y = new Float32Array(N),
    x0 = new Float32Array(N),
    y0 = new Float32Array(N),
    x1 = new Float32Array(N),
    y1 = new Float32Array(N),
    wait = Float32Array.from(ms, (_, i) => ((i * 2654435761) >>> 0) / 4294967296);
  let view: View = 'length',
    W = 0,
    H = 0,
    dot = 3,
    marks: Mark[] = [],
    begun = 0,
    raf = 0,
    over = -1,
    chosen = -1,
    lit = -1, // the colour picked out with the key, or -1 for all
    seen = false;

  const say1: Record<View, string> = {
    length: `Each dot is one match, placed by how long it lasted and coloured by who won. A tall column means many matches ended at that moment. ${((100 * lateWins) / (N - draws)).toFixed(0)}% of the ${(N - draws).toLocaleString('en-US')} matches with a winner ended after ${RULES.shrinkAt} seconds, when the ring starts to shrink.`,
    winner: `Each row is one network, and each dot is a match it won, from its quickest win on the left to its slowest on the right. The ${draws.toLocaleString('en-US')} draws are in grey at the bottom, ${draws - bell} of them from matches where both robots went out together.`,
    pairing:
      'Each square is one pairing and holds its 200 matches. If a square is mostly one colour, that network won most of them, and a grey square was mostly draws. Rows and columns run in leaderboard order.',
  };
  function layout() {
    W = canvas.clientWidth;
    marks = [];
    const small = W < 640;
    if (view === 'length') {
      H = small ? 430 : 410;
      const left = small ? 30 : 38,
        blockW = W * (small ? 0.3 : 0.3),
        plot = W - left - blockW - (small ? 14 : 44),
        bins = small ? 45 : 90,
        slot = plot / bins,
        head = small ? 76 : 44; // room above the tallest column
      let base = H - 50;
      const inBin: number[][] = Array.from({ length: bins }, () => []),
        late: number[] = [];
      ms.forEach((m, i) => {
        if (m.winner === null && m.time >= RULES.duration - 0.01) late.push(i);
        else inBin[Math.min(bins - 1, Math.floor((m.time / RULES.duration) * bins))].push(i);
      });
      const most = Math.max(...inBin.map((b) => b.length));
      let per = 1;
      while (per < 12 && (most / per) * (slot / per) > base - head) per++;
      const step = Math.min(slot / per, (base - head) / Math.ceil(most / per));
      dot = Math.max(1.1, step * 0.78);
      // the matches that ran to the bell, as one block
      const bx = W - blockW,
        cols = Math.floor(blockW / step),
        rows = Math.ceil(late.length / cols),
        tight = Math.min(1, (base - head - 40) / (rows * step));
      // no empty space above the tallest shape
      const spare = base - head - Math.max(Math.ceil(most / per) * step, rows * step * tight + 40);
      base -= spare;
      H -= spare;
      const top = base - rows * step * tight;
      inBin.forEach((b, k) => {
        b.sort((p, q) => tone[p] - tone[q]);
        b.forEach((i, n) => {
          x1[i] = left + k * slot + (n % per) * step;
          y1[i] = base - (Math.floor(n / per) + 1) * step;
        });
      });
      late.forEach((i, n) => {
        x1[i] = bx + (n % cols) * step;
        y1[i] = base - (Math.floor(n / cols) + 1) * step * tight;
      });
      // how many matches a height stands for
      for (let n = 100; (n / per) * step < base - head + 4; n += 100)
        marks.push({
          x: left - 8,
          y: base - (n / per) * step + 4,
          text: String(n),
          align: 'right',
          rule: plot,
        });
      marks.push({
        x: 0,
        y: 12,
        text: `Matches ending each ${small ? '' : 'half '}second`,
        align: 'left',
      });
      const wrap = small || blockW < 225; // the note over the block takes three lines
      const at = (sec: number) => left + (sec / RULES.duration) * plot;
      for (const s of small ? [0, 15, 30] : [0, 5, 10, 15, 20, 25, 30, 35, 40])
        marks.push({
          x: at(s),
          y: base + 18,
          text: `${s} s`,
          align: s ? 'center' : 'left',
          line: s === RULES.shrinkAt ? base - (small ? 44 : 0) : undefined,
        });
      marks.push({ x: left, y: H - 6, text: 'How long the match lasted', align: 'left' });
      // notes on what the shapes mean
      const noteAt = (x: number, y: number, lines: string[], align: CanvasTextAlign = 'left') =>
        lines.forEach((text, k) => marks.push({ x, y: y + k * 17, text, align, strong: !k }));
      const peak = inBin.reduce(
          (b, v, k) => (v.length > inBin[b].length && k < bins / 3 ? k : b),
          0,
        ),
        peakY = base - Math.ceil(inBin[peak].length / per) * step;
      const quick = left + (peak + 2) * slot + 12,
        crowded = quick + 160 > at(RULES.shrinkAt) - 190; // no room beside the next note: under it
      if (!small)
        noteAt(quick, peakY + (crowded ? 34 : 12), [
          'Quick wins',
          'one robot is pushed out',
          'in the first few seconds',
        ]);
      if (small) noteAt(at(RULES.shrinkAt) - 8, 44, ['The ring starts', 'to shrink'], 'right');
      else
        noteAt(
          at(RULES.shrinkAt) - 12,
          34,
          ['The ring starts to shrink', 'and more robots go out'],
          'right',
        );
      noteAt(
        bx,
        top - (wrap ? 44 : 28),
        wrap
          ? [
              `${bell.toLocaleString('en-US')} draws`,
              small ? 'both still inside' : 'both robots still inside',
              `at ${RULES.duration} ${small ? 's' : 'seconds'}`,
            ]
          : [
              `${bell.toLocaleString('en-US')} draws`,
              `both robots still inside at ${RULES.duration} seconds`,
            ],
      );
      marks.push({ x: bx, y: base + 18, text: `${RULES.duration} s, the bell`, align: 'left' });
    } else if (view === 'winner') {
      const lanes = [...ids.map((_, i) => i + 1), 0],
        label = small ? 0 : 190,
        room = W - label - 4,
        most = Math.max(...lanes.filter(Boolean).map((c) => groups[c].length));
      const laneH = small ? 40 : 34;
      const rowsIn = 6;
      const step = Math.min(room / Math.ceil(most / rowsIn), (laneH - (small ? 18 : 8)) / rowsIn);
      dot = Math.max(1.1, step * 0.8);
      let top = 6;
      for (const c of lanes) {
        const g = [...groups[c]].sort((p, q) => ms[p].time - ms[q].time),
          deep = c ? rowsIn : Math.ceil(g.length / Math.floor(room / step));
        marks.push({
          x: small ? 0 : label - 14,
          y: small ? top + 10 : top + (c ? (rowsIn * step) / 2 + 4 : 12),
          text: `${c ? name(ids[c - 1]) : 'Draws'}  ${g.length.toLocaleString('en-US')}`,
          align: small ? 'left' : 'right',
        });
        const y00 = top + (small ? 16 : 0);
        g.forEach((i, n) => {
          x1[i] = label + (c ? Math.floor(n / deep) : n % Math.floor(room / step)) * step;
          y1[i] = y00 + (c ? n % deep : Math.floor(n / Math.floor(room / step))) * step;
        });
        top += c ? laneH : deep * step + 14 + (small ? 16 : 0);
      }
      H = Math.max(300, top);
    } else {
      const label = small ? 100 : 160,
        n = ids.length,
        cell = Math.min((W - label) / (small ? n - 1 : n), 62),
        step = (cell - 5) / 15;
      dot = Math.max(1.1, step * 0.82);
      H = cell * n + (small ? 4 : 26);
      const left = label + (small ? 0 : (W - label - cell * n) / 2);
      const count = new Map<string, number>();
      const order = ms.map((_, i) => i).sort((p, q) => tone[p] - tone[q]);
      for (const i of order) {
        const a = rank.get(ms[i].a)!,
          b = rank.get(ms[i].b)!,
          row = Math.max(a, b),
          col = Math.min(a, b),
          key = `${row}|${col}`,
          k = count.get(key) ?? 0;
        count.set(key, k + 1);
        x1[i] = left + col * cell + (k % 15) * step;
        y1[i] = row * cell + Math.floor(k / 15) * step;
      }
      ids.forEach((id, i) => {
        if (i)
          marks.push({
            x: left - (small ? 8 : 12),
            y: i * cell + cell / 2 + (small ? 1 : 0),
            text: small ? short(id) : name(id),
            align: 'right',
          });
        if (i < n - 1 && !small)
          marks.push({
            x: left + i * cell + 2,
            y: i * cell + cell - 8,
            text: short(id),
            align: 'left',
          });
      });
    }
    canvas.style.height = `${H}px`;
  }
  function paint(now: number) {
    raf = 0;
    const dpr = Math.min(2, devicePixelRatio || 1);
    if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
      canvas.width = Math.round(W * dpr);
      canvas.height = Math.round(H * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    const t = calm ? 9 : (now - begun) / 1000;
    let moving = false;
    for (let i = 0; i < N; i++) {
      const u = Math.min(1, Math.max(0, (t - wait[i] * 0.5) / 0.9));
      if (u < 1) moving = true;
      const k = 1 - (1 - u) ** 4;
      x[i] = x0[i] + (x1[i] - x0[i]) * k;
      y[i] = y0[i] + (y1[i] - y0[i]) * k;
    }
    const settled = Math.min(1, Math.max(0, (t - 0.5) / 0.6));
    for (const m of marks) {
      ctx.globalAlpha = settled;
      ctx.fillStyle = 'rgba(242, 240, 234, 0.09)';
      if (m.rule) ctx.fillRect(m.x + 8, m.y - 4, m.rule, 1);
      if (m.line) ctx.fillRect(m.x, m.y - 18 - m.line, 1, m.line);
      ctx.font = `${m.strong ? 600 : 400} ${m.strong ? 14 : 12}px system-ui, -apple-system, 'Segoe UI', sans-serif`;
      ctx.fillStyle = m.strong ? '#f2f0ea' : '#a3adb9';
      ctx.textAlign = m.align;
      ctx.fillText(m.text, m.x, m.y);
    }
    ctx.globalAlpha = 1;
    groups.forEach((g, c) => {
      ctx.fillStyle = colors[c];
      ctx.globalAlpha = lit >= 0 && lit !== c ? 0.1 : c ? 0.95 : 1;
      for (const i of g) ctx.fillRect(x[i], y[i], dot, dot);
    });
    ctx.globalAlpha = 1;
    for (const i of [chosen, over])
      if (i >= 0) {
        ctx.strokeStyle = '#f2f0ea';
        ctx.lineWidth = 1.5;
        const r = Math.max(5, dot);
        ctx.strokeRect(x[i] + dot / 2 - r, y[i] + dot / 2 - r, r * 2, r * 2);
        ctx.fillStyle = tone[i] ? colors[tone[i]] : '#a3adb9';
        ctx.fillRect(x[i] + dot / 2 - r + 2.5, y[i] + dot / 2 - r + 2.5, r * 2 - 5, r * 2 - 5);
      }
    if (moving) redraw();
  }
  const redraw = () => (raf ||= requestAnimationFrame(paint));
  function arrange(first = false) {
    layout();
    if (first)
      for (let i = 0; i < N; i++) {
        x0[i] = W / 2 + (wait[i] - 0.5) * W * 0.5;
        y0[i] = H + 20 + wait[i] * 60;
      }
    else {
      x0.set(x);
      y0.set(y);
    }
    begun = performance.now();
    say.textContent = say1[view];
    key.hidden = view === 'winner'; // the rows there have names
    light(-1);
    over = -1;
    tip.hidden = true;
    redraw();
  }
  host.querySelectorAll<HTMLButtonElement>('[data-view]').forEach((b) =>
    b.addEventListener('click', () => {
      view = b.dataset.view as View;
      host.querySelectorAll('[data-view]').forEach((o) => {
        o.classList.toggle('on', o === b);
        o.setAttribute('aria-pressed', String(o === b));
      });
      arrange();
    }),
  );
  // pick out one colour, or all of them again
  function light(c: number) {
    lit = c;
    key
      .querySelectorAll('button')
      .forEach((b) => b.setAttribute('aria-pressed', String(+b.dataset.tone! === c)));
    redraw();
  }
  key.addEventListener('click', (e) => {
    const b = (e.target as HTMLElement).closest('button');
    if (b) light(+b.dataset.tone! === lit ? -1 : +b.dataset.tone!);
  });
  function nearest(e: PointerEvent | MouseEvent) {
    const r = canvas.getBoundingClientRect(),
      px = e.clientX - r.left - dot / 2,
      py = e.clientY - r.top - dot / 2;
    let best = -1,
      d = 13 * 13;
    for (let i = 0; i < N; i++) {
      if (lit >= 0 && tone[i] !== lit) continue;
      const q = (x[i] - px) ** 2 + (y[i] - py) ** 2;
      if (q < d) {
        d = q;
        best = i;
      }
    }
    return best;
  }
  function hover(i: number) {
    if (i === over) return;
    over = i;
    canvas.style.cursor = i >= 0 ? 'pointer' : '';
    tip.hidden = i < 0;
    if (i >= 0) {
      const m = ms[i],
        w = winner(m);
      tip.textContent = '';
      const head = document.createElement('b'),
        sub = document.createElement('span');
      head.textContent = `${name(m.a)} vs ${name(m.b)}`;
      sub.textContent = w
        ? `${name(w)} won in ${secs(m.time)} s`
        : `Draw after ${m.time.toFixed(0)} s`;
      tip.append(head, sub);
      const half = tip.offsetWidth / 2;
      tip.style.left = `${Math.min(W - half, Math.max(half, x[i]))}px`;
      tip.style.top = `${y[i]}px`;
      tip.classList.toggle('below', y[i] < 70);
    }
    redraw();
  }
  canvas.addEventListener('pointermove', (e) => e.pointerType === 'mouse' && hover(nearest(e)));
  canvas.addEventListener('pointerleave', () => hover(-1));
  canvas.addEventListener('click', (e) => {
    // a click is rounded to whole pixels, so with a mouse trust the dot already under it
    const i = over >= 0 ? over : nearest(e);
    if (i < 0) return;
    chosen = i;
    redraw();
    pick(ms[i]);
  });
  const io = new IntersectionObserver(
    (es) => {
      if (!es[0].isIntersecting || seen) return;
      seen = true;
      arrange(true);
    },
    { threshold: 0.15 },
  );
  layout(); // the right height straight away, so nothing below it jumps
  io.observe(canvas);
  let width = W;
  let resized = 0;
  const size = new ResizeObserver(() => {
    if (canvas.clientWidth === width) return;
    width = canvas.clientWidth;
    // on the next frame, because this changes the height of the canvas being watched
    cancelAnimationFrame(resized);
    resized = requestAnimationFrame(() => (seen ? arrange() : layout()));
  });
  size.observe(canvas);
  return {
    // show which match is playing
    mark(m: MatchRec | null) {
      chosen = ms.findIndex(
        (x) =>
          m !== null &&
          x.seed === m.seed &&
          ((x.a === m.a && x.b === m.b && x.aSlot === m.aSlot) ||
            (x.a === m.b && x.b === m.a && x.aSlot !== m.aSlot)),
      );
      if (seen) redraw(); // before that the first drawing shows it
    },
    destroy() {
      io.disconnect();
      size.disconnect();
      cancelAnimationFrame(resized);
      cancelAnimationFrame(raf);
    },
  };
}
