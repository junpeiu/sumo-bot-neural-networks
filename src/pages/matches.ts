import { type FullData, type MatchRec, esc, PRACTICE_BOTS, secs } from '../data';
import { type Cleanup, keepInAddress, reduced } from '../ui/shared';
import { createViewer, type ViewerSpec } from '../replay/viewer';
import { matchDots } from '../ui/match-dots';

const count = (n: number, one: string, more = `${one}s`) => `${n} ${n === 1 ? one : more}`;

export function matches(app: HTMLElement, data: FullData, params: URLSearchParams): Cleanup {
  const ids = data.standings.map((s) => s.id);
  const bot = (id: string | null) => (id && data.byId.has(id) ? id : null),
    known = (id: string | null) => bot(id) ?? (id && PRACTICE_BOTS.includes(id) ? id : null);
  let a = known(params.get('a')),
    b = known(params.get('b')),
    side = Number(params.get('side'));
  // practice bots go second, so a link written the other way round is turned over
  if (a && !bot(a)) {
    [a, b] = [bot(b), a];
    side = 1 - side;
  }
  a ??= ids.find((x) => x !== b)!;
  if (!b || a === b) b = ids.find((x) => x !== a)!;
  const opt = (sel: string, withPractice: boolean) =>
    ids
      .map(
        (id) =>
          `<option value="${esc(id)}"${id === sel ? ' selected' : ''}>${esc(data.byId.get(id)!.name)}</option>`,
      )
      .join('') +
    (withPractice
      ? `<optgroup label="Practice bots">${PRACTICE_BOTS.map((p) => `<option value="${p}"${p === sel ? ' selected' : ''}>${p}</option>`).join('')}</optgroup>`
      : '');
  app.innerHTML = `<div class="page"><h1>Matches</h1><p class="lede">All ${data.matches.length.toLocaleString('en-US')} matches of the tournament are here, one dot each. Point at a dot to see who played, or select it to watch that match below.</p>
    <div id="dots"></div>
    <h2 id="watch">Watch a match</h2><p class="lede">Or choose two bots and a starting position. Every match replays exactly as it was scored.</p>
    <form class="match-form"><label>Bot<select name="a">${opt(a, false)}</select></label><span class="vs">vs</span><label>Opponent<select name="b">${opt(b, true)}</select></label></form>
    <p class="tally"></p><div id="viewer"></div><h2>All 200 matches for this pairing</h2><div class="seed-list" role="group" aria-label="All 200 matches for this pairing"></div></div>`;
  const viewer = createViewer(app.querySelector('#viewer')!, data);
  const form = app.querySelector('form')!;
  let dots: ReturnType<typeof matchDots> | null = null,
    playing: MatchRec | null = null;
  let sides = [a, b],
    named = ['a', 'b', 'seed'].some((k) => params.has(k)); // the visitor chose something
  // open a given match, or the first one with a winner
  function refresh(want?: { seed: number; aSlot: number }) {
    const one = form.elements.namedItem('a') as HTMLSelectElement,
      two = form.elements.namedItem('b') as HTMLSelectElement;
    // the same bot on both sides: the other side takes the bot that was here before
    if (one.value === two.value) {
      if (one.value === sides[0]) one.value = bot(sides[1]) ?? ids.find((x) => x !== two.value)!;
      else two.value = sides[0];
    }
    const A = one.value,
      B = two.value;
    sides = [A, B];
    const list = app.querySelector<HTMLElement>('.seed-list')!,
      tally = app.querySelector<HTMLElement>('.tally')!;
    // results are stored once per pair, so flip them to put the left bot first
    let ms: MatchRec[] = PRACTICE_BOTS.includes(B)
      ? (data.practice.find((p) => p.id === A)?.matches.filter((m) => m.b === B) ?? [])
      : data.matches
          .filter((m) => (m.a === A && m.b === B) || (m.a === B && m.b === A))
          .map((m) =>
            m.a === A
              ? m
              : ({
                  ...m,
                  a: m.b,
                  b: m.a,
                  aSlot: 1 - m.aSlot,
                  winner: m.winner === null ? null : m.winner === 'a' ? 'b' : 'a',
                } as MatchRec),
          );
    const w = ms.filter((m) => m.winner === 'a').length,
      l = ms.filter((m) => m.winner === 'b').length,
      d = ms.length - w - l;
    const nameA = data.byId.get(A)!.name;
    tally.textContent = ms.length
      ? `${nameA}: ${count(w, 'win')}, ${count(d, 'draw')}, ${count(l, 'loss', 'losses')} over ${ms.length} matches.`
      : 'No recorded matches for this pairing.';
    list.innerHTML = ms
      .map(
        (m, i) =>
          `<button type="button" class="seed-btn ${m.winner === 'a' ? 'w' : m.winner === 'b' ? 'l' : 'd'}" data-i="${i}" title="${m.winner === 'a' ? 'Win' : m.winner === 'b' ? 'Loss' : 'Draw'} in ${secs(m.time)} s, starting ${m.aSlot === 0 ? 'left' : 'right'}" aria-label="${m.winner === 'a' ? 'Win' : m.winner === 'b' ? 'Loss' : 'Draw'} in ${secs(m.time)} s, starting ${m.aSlot === 0 ? 'left' : 'right'}">${m.winner === 'a' ? 'W' : m.winner === 'b' ? 'L' : 'D'}<small>${m.time.toFixed(0)}s</small></button>`,
      )
      .join('');
    // a picked match goes in the address, so the link opens the same one
    const show = (i: number, picked = true) => {
      const m = ms[i];
      if (!m) return;
      const q = new URLSearchParams({ a: A, b: B });
      if (picked) {
        q.set('seed', String(m.seed));
        q.set('side', String(m.aSlot));
      }
      if (picked || named) keepInAddress(`#/matches?${q}`);
      list.querySelectorAll('.seed-btn').forEach((x, k) => {
        x.classList.toggle('on', k === i);
        x.setAttribute('aria-pressed', String(k === i));
      });
      viewer.load({ a: m.a, b: m.b, seed: m.seed, aSlot: m.aSlot } as ViewerSpec);
      playing = picked ? m : null;
      dots?.mark(playing);
    };
    list.querySelectorAll<HTMLButtonElement>('.seed-btn').forEach((x) =>
      x.addEventListener('click', () => {
        show(+x.dataset.i!);
        toRing();
      }),
    );
    const asked = want ? ms.findIndex((m) => m.seed === want.seed && m.aSlot === want.aSlot) : -1;
    if (asked >= 0) show(asked);
    else
      show(
        Math.max(
          0,
          ms.findIndex((m) => m.winner !== null),
        ),
        false,
      );
  }
  // the lists are further down the page than the ring
  function toRing(atOnce = false) {
    app
      .querySelector('#viewer .stage')!
      .scrollIntoView({ block: 'center', behavior: atOnce || reduced() ? 'auto' : 'smooth' });
  }
  form.addEventListener('change', () => {
    named = true;
    refresh();
  });
  form.addEventListener('submit', (e) => e.preventDefault());
  refresh(params.has('seed') ? { seed: Number(params.get('seed')), aSlot: side } : undefined);
  dots = matchDots(app.querySelector<HTMLElement>('#dots')!, data, (m) => {
    (form.elements.namedItem('a') as HTMLSelectElement).value = m.a;
    (form.elements.namedItem('b') as HTMLSelectElement).value = m.b;
    refresh(m);
    toRing();
  });
  if (playing) dots.mark(playing);
  // a link to one match opens at the ring, and a link to a pairing at its heading. a page seen
  // before keeps its place instead
  if (named && history.state?.y === undefined) {
    if (params.has('seed')) toRing(true);
    else app.querySelector('#watch')!.scrollIntoView();
  }
  return () => {
    dots?.destroy();
    viewer.destroy();
  };
}
