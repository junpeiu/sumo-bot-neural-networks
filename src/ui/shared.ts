import { type Data, type Entrant, esc } from '../data';
import '../styles/roster.css';

export type Cleanup = () => void;

// 1st, 2nd, 3rd
export const nth = (n: number) =>
  `${n}${n % 100 > 10 && n % 100 < 14 ? 'th' : (['th', 'st', 'nd', 'rd'][n % 10] ?? 'th')}`;
export const reduced = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
// what went wrong, in words. browsers each have their own text for a dropped connection
export const failed = (what: string, err: unknown) => {
  const text = (err as Error).message;
  return `${what} ${/fetch|load failed|network ?error/i.test(text) ? 'Check your internet connection and try again.' : text}`;
};
// a plain link to a page that keeps its choices in the address (?a=) is open whatever was chosen
export const isOpen = (href: string) => {
  const here = location.hash || '#/';
  return href === here || (/^#\/(arena|matches)$/.test(href) && href === here.split('?')[0]);
};
// open an address on this site. for the page already open, go back to its top
export const goTo = (href: string) => {
  if (isOpen(href)) scrollTo({ top: 0, behavior: reduced() ? 'auto' : 'smooth' });
  else location.hash = href;
};

// a page keeps its choices in its own address. if a link was followed a moment ago, the address is
// already the next page's and must be left alone
let shown = '';
export const nowShowing = () => {
  shown = location.hash;
};
export const keepInAddress = (to: string) => {
  if (location.hash !== shown) return;
  try {
    history.replaceState(history.state, '', to);
  } catch {
    // some browsers limit how often this may be called
  }
  nowShowing();
};

// change a button's text in place: Safari drops a click if the text is replaced during it
export const relabel = (button: HTMLElement, text: string) => {
  (button.firstChild as Text).data = text;
};
// write only what changed: these run on every frame
export const put = (el: HTMLElement, text: string) => {
  if (el.textContent !== text) el.textContent = text;
};
export const chip = (e: Entrant) =>
  `<span class="chip"><i style="background:${esc(e.color)}"></i>${esc(e.name)}</span>`;
export const wdl = (w: number, d: number, l: number) => `${w}-${d}-${l}`;
export const tint = (w: number, l: number, n: number) => {
  const k = (w - l) / Math.max(1, n);
  return k >= 0
    ? `rgba(255,106,61,${(k * 0.5).toFixed(3)})`
    : `rgba(90,169,230,${(-k * 0.5).toFixed(3)})`;
};
export const TAGS: Record<string, string> = {
  'fastest-win': 'Fastest win',
  'longest-win': 'Longest win',
  'fastest-loss': 'Fastest loss',
  'longest-loss': 'Longest loss',
  draw: 'A draw',
};

// roster helpers (styles in roster.css)
export const layersOf = (shape: string) =>
  shape
    .split(/[^0-9]+/)
    .map(Number)
    .filter((n) => n > 0);
// so every glyph uses the same scale
export const widestLayer = (data: Data) =>
  Math.max(2, ...data.entrants.flatMap((e) => layersOf(e.shape)));
// small drawing of a network: one bar per layer, taller = more neurons (square root scale,
// so a 192-wide layer does not flatten the small ones)
export function netGlyph(shape: string, max: number, step = 24, H = 52): string {
  const L = layersOf(shape);
  if (!L.length) return '';
  const h = (n: number) => 5 + (H - 5) * Math.sqrt(Math.min(1, n / max)),
    x = (i: number) => 2 + i * step,
    top = (n: number) => (H - h(n)) / 2,
    bot = (n: number) => (H + h(n)) / 2;
  const W = x(L.length - 1) + 2;
  let wires = '',
    bars = '';
  for (let i = 0; i < L.length; i++) {
    const a = L[i],
      b = L[i + 1];
    if (b !== undefined)
      wires += `<g style="--k:${i}"><path class="fan" d="M${x(i)} ${top(a)}L${x(i + 1)} ${top(b)}L${x(i + 1)} ${bot(b)}L${x(i)} ${bot(a)}Z"/><path class="wire" d="M${x(i)} ${top(a)}L${x(i + 1)} ${bot(b)}M${x(i)} ${bot(a)}L${x(i + 1)} ${top(b)}"/></g>`;
    bars += `<rect class="layer" style="--k:${i}" x="${x(i) - 2}" y="${top(a)}" width="4" height="${h(a)}" rx="2"/>`;
  }
  return `<svg class="glyph" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" aria-hidden="true" focusable="false">${wires}${bars}</svg>`;
}
export const shareBar = (pct: number) =>
  `<span class="share-bar" aria-hidden="true"><i style="--v:${Math.max(0, Math.min(1, pct / 100)).toFixed(4)}"></i></span>`;
// a share of the points: a large whole number, then small decimals. counts up when it comes into view
const parts = (v: number) => v.toFixed(1).split('.');
export const score = (v: number, delay = 0) =>
  `<span class="score" data-to="${v}"${delay ? ` data-delay="${delay}"` : ''}><b>${parts(v)[0]}</b><small>.${parts(v)[1]}%</small></span>`;
const setScore = (el: Element, v: number) => {
  const [whole, rest] = parts(v);
  el.children[0].textContent = whole;
  el.children[1].textContent = `.${rest}%`;
};
// adds .in the first time each element scrolls into view, and runs its count-ups
export function revealOnView(root: ParentNode, sel: string, stagger = 70): () => void {
  const els = [...root.querySelectorAll<HTMLElement>(sel)];
  if (
    matchMedia('(prefers-reduced-motion: reduce)').matches ||
    !('IntersectionObserver' in window)
  ) {
    els.forEach((el) => el.classList.add('in', 'done'));
    return () => {};
  }
  type Run = { el: HTMLElement; to: number; start: number };
  let runs: Run[] = [],
    raf = 0;
  const DUR = 1100;
  const tick = (now: number) => {
    runs = runs.filter((r) => {
      const t = Math.max(0, Math.min(1, (now - r.start) / DUR)),
        k = 1 - Math.pow(1 - t, 4);
      setScore(r.el, r.to * k);
      return t < 1;
    });
    raf = runs.length ? requestAnimationFrame(tick) : 0;
  };
  const io = new IntersectionObserver(
    (entries) => {
      let k = 0;
      const now = performance.now();
      for (const en of entries) {
        if (!en.isIntersecting) continue;
        const el = en.target as HTMLElement;
        io.unobserve(el);
        const d = k++ * stagger;
        el.style.setProperty('--d', `${d}ms`);
        el.classList.add('in');
        el.querySelectorAll<HTMLElement>('.score[data-to]').forEach((c) => {
          setScore(c, 0);
          runs.push({ el: c, to: +c.dataset.to!, start: now + d + 120 + +(c.dataset.delay ?? 0) });
        });
      }
      if (runs.length && !raf) raf = requestAnimationFrame(tick);
    },
    { threshold: 0.05, rootMargin: '0px 0px -6% 0px' },
  );
  els.forEach((el) => io.observe(el));
  return () => {
    io.disconnect();
    cancelAnimationFrame(raf);
    runs.forEach((r) => setScore(r.el, r.to));
    runs = [];
  };
}
export const arrow = `<svg class="arrow" viewBox="0 0 20 12" width="20" height="12" aria-hidden="true" focusable="false"><path d="M1 6h17M13 1l5 5-5 5"/></svg>`;
