import { installExactMath } from './replay/exact-math';
installExactMath(); // must run before any match is simulated
import { loadData, loadMatches, type Data } from './data';
import { mountHome } from './pages/home';
import { inkFooter } from './ui/ink';
import { goTo, isOpen, nowShowing, reduced } from './ui/shared';
import { connected, countView } from './backend';
import './styles/touch.css';
// other pages load when first visited, so the landing page stays light.
// the 3D ones (bot, matches, arena, drive) share one chunk with three.js
type Mount = (app: HTMLElement, data: Data, arg: string, q: URLSearchParams) => () => void;
const PAGES: Record<string, () => Promise<Mount>> = {
  leaderboard: () =>
    import('./pages/leaderboard').then((m) => (app, data) => m.leaderboard(app, data)),
  bots: () => import('./pages/bots').then((m) => (app, data) => m.botsIndex(app, data)),
  bot: () => import('./pages/bot').then((m) => (app, data, id) => m.botPage(app, data, id)),
  // these two also need every match, which loads alongside the page code
  matches: () =>
    Promise.all([import('./pages/matches'), loadMatches()]).then(
      ([m, all]) =>
        (app, data, _, q) =>
          m.matches(app, { ...data, ...all }, q),
    ),
  arena: () => import('./pages/arena').then((m) => (app, data, _, q) => m.arena(app, data, q)),
  drive: () => import('./pages/drive').then((m) => (app, data, _, q) => m.drive(app, data, q)),
  method: () => import('./pages/method').then((m) => (app, data) => m.method(app, data)),
};
// renders the films. not on the public site
if (import.meta.env.DEV || import.meta.env.MODE === 'film')
  PAGES.studio = () =>
    Promise.all([import('./pages/studio'), loadMatches()]).then(
      ([m, all]) =>
        (app, data) =>
          m.studio(app, { ...data, ...all }),
    );
const loaded = new Map<string, Promise<Mount>>();
function pageFor(name: string | undefined) {
  if (!name || !Object.hasOwn(PAGES, name)) return null;
  let p = loaded.get(name);
  if (!p) {
    p = PAGES[name]();
    loaded.set(name, p);
    p.catch(() => loaded.delete(name));
  }
  return p;
}
const app = document.getElementById('app')!;
let cleanup: (() => void) | null = null;
const SITE = 'Sumo Bot Neural Networks',
  HOME_TITLE = `${SITE}: my network vs {{agents}} AI agents`;
const PAGE_TITLES: Record<string, string> = {
  leaderboard: 'Leaderboard',
  matches: 'Matches',
  bots: 'Bots',
  method: 'Method',
  arena: 'Test arena',
  drive: 'Drive a robot yourself',
  studio: 'Studio',
};
// a broken address like #/bot/%E0 should give "not found", not an error
const decode = (s: string) => {
  try {
    return decodeURIComponent(s);
  } catch {
    return s;
  }
};
function titleFor(parts: string[], data: Data | null) {
  if (parts.length === 0) return HOME_TITLE;
  const page =
    parts[0] === 'bot'
      ? (data?.byId.get(decode(parts[1] ?? ''))?.name ?? 'Bot not found')
      : Object.hasOwn(PAGE_TITLES, parts[0])
        ? PAGE_TITLES[parts[0]]
        : 'Page not found';
  return `${page} · ${SITE}`;
}
const NOT_FOUND = `<div class="page"><h1>Page not found</h1><p class="lede">There is nothing at this address. Try one of these instead.</p>
  <p class="cta"><a class="btn primary" href="#/">Back to the start</a><a class="btn" href="#/leaderboard">Leaderboard</a><a class="btn" href="#/matches">Matches</a><a class="btn" href="#/bots">Bots</a><a class="btn" href="#/method">Method</a><a class="btn" href="#/arena">Test arena</a><a class="btn" href="#/drive">Drive</a></p></div>`;
// the browser's own scroll memory does not work with pages built by script, so each history entry
// keeps its place, and Back returns to it
history.scrollRestoration = 'manual';
let saving = 0;
const address = () => location.hash.split('?')[0];
let onScreen: string | null = null; // the address of the page being shown, or null while one loads
const keepPlace = () => {
  if (onScreen !== address()) return; // the address has moved on, so this place belongs to another page
  try {
    history.replaceState({ ...history.state, y: Math.round(scrollY) }, '');
  } catch {
    // some browsers limit how often this may be called
  }
};
let current = 0,
  wait = 0; // until the grey loading bars appear
async function route() {
  clearTimeout(saving);
  clearTimeout(wait);
  onScreen = null;
  nowShowing();
  const y: number = history.state?.y ?? 0;
  cleanup?.();
  cleanup = null;
  const id = ++current;
  const [path, query] = (location.hash.replace(/^#/, '') || '/').split('?');
  const parts = path.split('/').filter(Boolean);
  document.querySelectorAll<HTMLAnchorElement>('.nav nav a').forEach((a) => {
    const on =
      a.getAttribute('href') === `#/${parts[0] ?? ''}` ||
      (parts[0] === 'bot' && a.getAttribute('href') === '#/bots');
    a.classList.toggle('on', on);
    if (on) a.setAttribute('aria-current', 'page');
    else a.removeAttribute('aria-current');
  });
  const dress = () => {
    document.body.classList.toggle('is-home', parts.length === 0);
    document.body.classList.toggle('over-picture', parts.length === 0 || parts[0] === 'bots');
    window.scrollTo(0, 0);
  };
  // the old page stays up for a moment, so a page that is already loaded appears without a flash
  wait = window.setTimeout(
    () => {
      dress();
      app.innerHTML =
        '<div class="page"><div class="skeleton"></div><div class="skeleton short"></div></div>';
    },
    app.childElementCount ? 140 : 300,
  );
  document.title = titleFor(parts, null);
  try {
    const [data, mount] = await Promise.all([loadData(), pageFor(parts[0])]);
    if (id !== current) return; // a newer route started while this one loaded
    clearTimeout(wait);
    dress();
    document.title = titleFor(parts, data);
    const arg = decode(parts[1] ?? '');
    if (mount) cleanup = mount(app, data, arg, new URLSearchParams(query ?? ''));
    else if (parts.length === 0) cleanup = mountHome(app, data);
    else app.innerHTML = NOT_FOUND;
    const found = mount ? parts[0] !== 'bot' || data.byId.has(arg) : !parts.length;
    if (parts[0] !== 'studio')
      countView(
        !found
          ? 'not-found'
          : parts.length
            ? parts[0] === 'bot'
              ? `bot/${arg}`
              : parts[0]
            : 'home',
      );
  } catch (err) {
    if (id !== current) return;
    clearTimeout(wait);
    dress();
    console.error(err);
    document.title = `Could not load · ${SITE}`;
    app.innerHTML = `<div class="page"><h1>This page could not be loaded</h1><p class="lede">Something went wrong while loading the results, often a dropped connection. Reloading usually fixes it.</p>
  <p class="cta"><button type="button" class="btn primary" data-reload>Reload</button><a class="btn" href="#/">Back to the start</a></p></div>`;
    app.querySelector('[data-reload]')?.addEventListener('click', () => location.reload());
  }
  if (y) window.scrollTo(0, y);
  onScreen = address();
  progress();
}
// for screen readers: move focus to the new page's heading
function focusPage() {
  const h1 = app.querySelector<HTMLElement>('h1');
  if (h1) {
    h1.tabIndex = -1;
    h1.dataset.routeFocus = '';
    h1.focus({ preventScroll: true });
  } else app.focus({ preventScroll: true });
}
async function navigate() {
  await route();
  if (document.body.classList.contains('studio')) return;
  if (!reduced()) {
    // opacity only: moving the page would shift anything pinned to the window
    app.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 420, easing: 'ease-out' });
    app
      .querySelector(':scope > .page:not(.has-photo, .drive)')
      ?.animate([{ transform: 'translateY(12px)' }, { transform: 'none' }], {
        duration: 420,
        easing: 'cubic-bezier(.16,1,.3,1)',
      });
  }
  focusPage();
}
// skip link: routes live in the hash, so focus the content instead of following #app
document.getElementById('skip')!.addEventListener('click', (e) => {
  e.preventDefault();
  focusPage();
  app.scrollIntoView({ block: 'start' });
});
// quick jump, by keyboard only: Ctrl K, Cmd K or /
const jump = () => import('./ui/jump').then((m) => m.openJump()).catch(() => {}); // offline: nothing to open
addEventListener('keydown', (e) => {
  const typing = (e.target as HTMLElement).closest?.('input, select, textarea, dialog');
  if (document.documentElement.classList.contains('window-filled')) return; // in a match
  if ((e.key?.toLowerCase() === 'k' && (e.metaKey || e.ctrlKey)) || (e.key === '/' && !typing)) {
    e.preventDefault();
    jump();
  }
});
// reading progress bar
const bar = document.getElementById('progress')!,
  track = bar.parentElement!;
let ticking = false;
function progress() {
  ticking = false;
  const max = document.documentElement.scrollHeight - innerHeight,
    long = max > innerHeight * 0.5 && !document.body.classList.contains('studio');
  document.body.classList.toggle('scrolled', scrollY > 24);
  track.classList.toggle('on', long);
  bar.style.transform = `scaleX(${long ? Math.min(1, Math.max(0, scrollY / max)).toFixed(4) : 0})`;
}
const tick = () => {
  if (!ticking) {
    ticking = true;
    requestAnimationFrame(progress);
  }
};
addEventListener(
  'scroll',
  () => {
    tick();
    clearTimeout(saving);
    saving = window.setTimeout(keepPlace, 160);
  },
  { passive: true },
);
// a link to the page already open goes back to its top
addEventListener('click', (e) => {
  const a = (e.target as Element).closest?.<HTMLAnchorElement>('a[href^="#/"]');
  // the contents list on a page has already moved to its section
  if (!a || e.defaultPrevented || e.metaKey || e.ctrlKey || e.shiftKey || e.button) return;
  keepPlace();
  if (!isOpen(a.getAttribute('href')!)) return;
  e.preventDefault();
  goTo(a.getAttribute('href')!);
});
addEventListener('resize', tick);
new ResizeObserver(tick).observe(document.body);
if (connected) document.getElementById('foot-count')!.hidden = false;
// footer drawing
const ink = document.getElementById('foot-ink')!;
ink.innerHTML = inkFooter();
const finish = (el: SVGElement) => {
  el.style.strokeDasharray = 'none';
  el.style.strokeDashoffset = '0';
  el.style.opacity = '1';
};
function inkIn() {
  const marks = [...ink.querySelectorAll<SVGElement>('[pathLength], .flame, text')];
  if (reduced()) {
    marks.forEach(finish);
    return;
  }
  for (const el of marks) {
    const delay = +(el.style.getPropertyValue('--d') || 0),
      line = el.hasAttribute('pathLength');
    const keys = line
      ? [
          { strokeDashoffset: 1, opacity: 1 },
          { strokeDashoffset: 0, opacity: 1 },
        ]
      : [{ opacity: 0 }, { opacity: 1 }];
    const run = el.animate(keys, {
      duration: line ? 900 : 600,
      delay,
      easing: 'cubic-bezier(.16,1,.3,1)',
      fill: 'backwards',
    });
    run.onfinish = () => finish(el);
  }
}
let inked = false;
new IntersectionObserver(
  ([e]) => {
    ink.classList.toggle('live', e.isIntersecting);
    if (e.isIntersecting && !inked) {
      inked = true;
      inkIn();
    }
  },
  { threshold: 0.3 },
).observe(ink);
document.getElementById('foot-top')!.addEventListener('click', () => {
  window.scrollTo({ top: 0, behavior: reduced() ? 'auto' : 'smooth' });
  focusPage();
});
// fetch a page's code when a link to it is pointed at or touched
const warm = (e: Event) => {
  const href = (e.target as Element).closest?.('a')?.getAttribute('href') ?? '';
  pageFor(href.match(/^#\/(\w+)/)?.[1])?.catch(() => {});
};
for (const type of ['pointerover', 'touchstart', 'focusin'])
  addEventListener(type, warm, { passive: true });
// after a new deploy, old page files are gone: reload once to get the new ones
addEventListener('vite:preloadError', () => {
  if (!navigator.onLine) return; // offline: a reload would only show the browser's error page
  const last = +(sessionStorage.getItem('reloaded') ?? 0);
  if (Date.now() - last > 10000) {
    sessionStorage.setItem('reloaded', String(Date.now()));
    location.reload();
  }
});
addEventListener('hashchange', navigate);
route();
