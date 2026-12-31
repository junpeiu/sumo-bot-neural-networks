// quick jump: press Ctrl K (Cmd K on a Mac) or / and type a page, a bot or a pairing like "grok vs opus"
import { type Data, esc, loadData, PRACTICE_BOTS } from '../data';
import { goTo } from './shared';

type Item = { label: string; hint: string; href: string; dot?: string[]; also?: string };
const PAGES: Item[] = [
  { label: 'Leaderboard', hint: 'Page', href: '#/leaderboard', also: 'results standings ranking' },
  { label: 'Matches', hint: 'Page', href: '#/matches' },
  { label: 'Drive a robot yourself', hint: 'Page', href: '#/drive' },
  { label: 'Bots', hint: 'Page', href: '#/bots' },
  { label: 'Method', hint: 'Page', href: '#/method' },
  { label: 'Test arena', hint: 'Page', href: '#/arena' },
  { label: 'Start', hint: 'Page', href: '#/', also: 'home landing' },
];
const words = (s: string) =>
  s
    .toLowerCase()
    .split(/[^a-z0-9.]+/)
    .filter(Boolean);
// every typed word must start some word of the text
const fits = (text: string, query: string) => {
  const t = words(text);
  return words(query).every((q) => t.some((w) => w.startsWith(q)));
};

function find(data: Data, q: string): Item[] {
  const all = data.standings.map((s) => data.byId.get(s.id)!);
  const sides = q.split(/\s+(?:vs?\.?|against|x)(?:\s+|$)/i);
  if (sides.length > 1) {
    const [l, r] = sides;
    const out: Item[] = [];
    for (const a of all.filter((e) => fits(e.name, l)))
      for (const b of all.filter((e) => e !== a && fits(e.name, r ?? '')))
        out.push({
          label: `${a.name} vs ${b.name}`,
          hint: 'Matches',
          href: `#/matches?a=${encodeURIComponent(a.id)}&b=${encodeURIComponent(b.id)}`,
          dot: [a.color, b.color],
        });
    // a practice bot on either side: Matches wants the entrant first
    for (const [x, y] of [
      [l, r],
      [r, l],
    ])
      if (x && y)
        for (const a of all.filter((e) => fits(e.name, x)))
          for (const p of PRACTICE_BOTS.filter((p) => fits(p, y)))
            out.push({
              label: `${a.name} vs ${p}`,
              hint: 'Matches',
              href: `#/matches?a=${encodeURIComponent(a.id)}&b=${p}`,
              dot: [a.color],
            });
    const me = /^(me|i|you)$/i;
    const rival = me.test(l.trim()) ? (r ?? '') : me.test((r ?? '').trim()) ? l : null;
    if (rival !== null)
      out.unshift(
        ...all
          .filter((e) => fits(e.name, rival))
          .map((b) => ({
            label: `You vs ${b.name}`,
            hint: 'Drive',
            href: `#/drive?vs=${encodeURIComponent(b.id)}`,
            dot: [b.color],
          })),
      );
    return out.slice(0, 9);
  }
  const bots = all
    .filter((e) => fits(`${e.name} ${e.builder}`, q))
    .map((e): Item => ({
      label: e.name,
      hint: 'Bot',
      href: `#/bot/${encodeURIComponent(e.id)}`,
      dot: [e.color],
    }));
  const pages = PAGES.filter((p) => fits(`${p.label} ${p.also ?? ''}`, q));
  // "grok" and "drive grok" both offer a drive against it
  const rivals = [...all, ...PRACTICE_BOTS.map((p) => ({ id: p, name: p, color: '#7b8794' }))];
  const seats = q
    ? rivals
        .filter((e) => fits(e.name, q) || (/\s/.test(q) && fits(`Drive against ${e.name}`, q)))
        .slice(0, 3)
        .map((e): Item => ({
          label: `Drive against ${e.name}`,
          hint: 'Drive',
          href: `#/drive?vs=${encodeURIComponent(e.id)}`,
          dot: [e.color],
        }))
    : [];
  return (q ? [...bots, ...pages, ...seats] : [...pages, ...bots]).slice(0, 9);
}

export function openJump() {
  if (document.querySelector('dialog.jump')) return;
  const d = document.createElement('dialog');
  d.className = 'jump';
  d.setAttribute('aria-label', 'Quick jump');
  d.innerHTML = `<input type="text" role="combobox" aria-expanded="true" aria-controls="jump-list" aria-autocomplete="list" placeholder="A page, a bot, or grok vs opus" autocomplete="off" spellcheck="false" aria-label="Jump to a page, a bot or a pairing"><ul id="jump-list" role="listbox" aria-label="Results"></ul><p class="none" role="status"></p><p class="jump-keys" aria-hidden="true"><span><kbd>↑</kbd><kbd>↓</kbd> choose</span><span><kbd>↵</kbd> open</span><span><kbd>esc</kbd> close</span></p>`;
  document.body.append(d);
  const input = d.querySelector('input')!,
    list = d.querySelector('ul')!,
    none = d.querySelector<HTMLElement>('.none')!;
  let items: Item[] = [],
    on = 0,
    data: Data | null = null;
  const mark = () => {
    [...list.children].forEach((li, i) => {
      li.classList.toggle('on', i === on);
      li.setAttribute('aria-selected', String(i === on));
    });
    input.setAttribute('aria-activedescendant', items.length ? `jump-${on}` : '');
  };
  const draw = () => {
    if (!data) return;
    items = find(data, input.value.trim());
    on = 0;
    none.textContent = items.length
      ? ''
      : 'Nothing by that name. Try a bot, or two bots with "vs" between them.';
    list.innerHTML = items
      .map(
        (x, i) =>
          `<li id="jump-${i}" role="option" data-i="${i}"><span class="jump-dots">${(x.dot ?? []).map((c) => `<i style="background:${esc(c)}"></i>`).join('')}</span><span>${esc(x.label)}</span><em>${esc(x.hint)}</em></li>`,
      )
      .join('');
    mark();
  };
  const go = (i: number) => {
    const x = items[i];
    if (!x) return;
    d.close();
    goTo(x.href);
  };
  input.addEventListener('input', draw);
  input.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault();
      if (items.length) on = (on + (e.key === 'ArrowDown' ? 1 : items.length - 1)) % items.length;
      mark();
      list.children[on]?.scrollIntoView({ block: 'nearest' });
    } else if (e.key === 'Enter') {
      e.preventDefault();
      go(on);
    }
  });
  list.addEventListener('pointermove', (e) => {
    const i = (e.target as HTMLElement).closest<HTMLElement>('[data-i]')?.dataset.i;
    if (i !== undefined && +i !== on) {
      on = +i;
      mark();
    }
  });
  list.addEventListener('click', (e) => {
    const i = (e.target as HTMLElement).closest<HTMLElement>('[data-i]')?.dataset.i;
    if (i !== undefined) go(+i);
  });
  // a click outside the box closes it, unless the press began inside (selecting text)
  let outside = false;
  d.addEventListener('pointerdown', (e) => (outside = e.target === d));
  d.addEventListener('click', (e) => e.target === d && outside && d.close());
  const leave = () => d.close();
  addEventListener('hashchange', leave); // the browser's Back button
  d.addEventListener('close', () => {
    removeEventListener('hashchange', leave);
    d.remove();
  });
  d.showModal();
  input.focus();
  loadData()
    .then((x) => {
      data = x;
      draw();
    })
    .catch(() => (none.textContent = 'Could not load the list of bots.'));
}
