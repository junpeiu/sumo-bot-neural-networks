import { esc } from '../data';
import { type Cleanup } from './shared';

// "On this page" links. They scroll instead of changing the hash, since the hash holds the route.
export function mountToc(page: HTMLElement): Cleanup {
  const list = page.querySelector<HTMLElement>('.toc ol')!,
    body = page.querySelector<HTMLElement>('.method-body')!;
  const slug = (t: string) =>
    'm-' +
    t
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, '-')
      .replace(/^-|-$/g, '');
  let heads: HTMLElement[] = [],
    ticking = 0;
  const mark = (id: string) =>
    list.querySelectorAll('a').forEach((a) => {
      const on = a.dataset.to === id;
      a.classList.toggle('on', on);
      if (on) a.setAttribute('aria-current', 'location');
      else a.removeAttribute('aria-current');
    });
  const build = () => {
    heads = [...body.querySelectorAll<HTMLElement>('h2')];
    const seen = new Set<string>();
    heads.forEach((h) => {
      if (!h.id) {
        let id = slug(h.textContent ?? ''),
          n = 2;
        while (seen.has(id) || (document.getElementById(id) && document.getElementById(id) !== h))
          id = `${slug(h.textContent ?? '')}-${n++}`;
        h.id = id;
      }
      seen.add(h.id);
    });
    list.innerHTML = heads
      .map(
        (h) =>
          `<li><a href="${esc(location.hash || '#/')}" data-to="${esc(h.id)}">${esc(h.textContent)}</a></li>`,
      )
      .join('');
    spy();
  };
  // current section = last heading above the top third of the screen
  const spy = () => {
    ticking = 0;
    let cur = heads[0];
    for (const h of heads) if (h.getBoundingClientRect().top < innerHeight * 0.33) cur = h;
    if (cur) mark(cur.id);
  };
  const onScroll = () => {
    if (!ticking) ticking = requestAnimationFrame(spy);
  };
  const onClick = (ev: MouseEvent) => {
    const a = (ev.target as HTMLElement).closest<HTMLAnchorElement>('a[data-to]');
    if (!a) return;
    ev.preventDefault();
    const h = document.getElementById(a.dataset.to!);
    if (!h) return;
    h.scrollIntoView({
      behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth',
      block: 'start',
    });
    h.setAttribute('tabindex', '-1');
    h.focus({ preventScroll: true });
    mark(h.id);
  };
  list.addEventListener('click', onClick);
  addEventListener('scroll', onScroll, { passive: true });
  build();
  let queued = 0;
  const mo = new MutationObserver(() => {
    if (!queued)
      queued = requestAnimationFrame(() => {
        queued = 0;
        if (body.querySelectorAll('h2').length !== heads.length) build();
      });
  });
  mo.observe(body, { childList: true, subtree: true });
  return () => {
    removeEventListener('scroll', onScroll);
    cancelAnimationFrame(ticking);
    mo.disconnect();
    cancelAnimationFrame(queued);
    list.removeEventListener('click', onClick);
  };
}
