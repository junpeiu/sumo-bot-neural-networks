// The last section of the landing page: the visitor's robot from behind, facing a rival they choose.
// W or the button opens the Drive page and starts the match. Pictures: showcase/pathtrace/turn.py
import { type Data, esc, loadTurn } from '../data';
import { CHAPTERS } from '../content';
import { readTally } from '../replay/tally';
import { type Cleanup, reduced, goTo, nth } from '../ui/shared';
import '../styles/turn.css';

const seat = (id: string) => `#/drive?vs=${encodeURIComponent(id)}&go=1`;

export function turnMarkup(data: Data) {
  const pick = data.standings[0].id; // the winner
  return `<section class="chapter turn">
    <div class="turn-pic" aria-hidden="true"><div class="turn-frame"><picture><source media="(max-aspect-ratio: 1/1)" srcset="./turn/tall.webp" /><img src="./turn/wide-1400.webp" srcset="./turn/wide-1400.webp 1400w, ./turn/wide-2400.webp 2400w" sizes="max(100vw, 178vh)" alt="" loading="lazy" decoding="async" /></picture></div></div>
    <div class="turn-copy">
      <div class="turn-head"><h2>${esc(CHAPTERS.turn.title)}</h2><p>${esc(CHAPTERS.turn.body)}</p></div>
      <div class="turn-go">
        <fieldset class="rivals"><legend class="sr">Choose a network to face, from first place to last</legend>${data.standings
          .map((s) => {
            const e = data.byId.get(s.id)!;
            return `<label style="--bot:${esc(e.color)}" title="${esc(e.name)}"><input type="radio" name="rival" value="${esc(s.id)}" aria-label="${esc(e.name)}, finished ${nth(s.rank)}"${s.id === pick ? ' checked' : ''} /><i></i></label>`;
          })
          .join('')}</fieldset>
        <p class="rival-ends" style="--n:${data.standings.length}" aria-hidden="true"><span>Finished first</span><span>Finished last</span></p>
        <p class="rival-now"></p>
        <div class="cta"><a class="btn primary turn-start" href="${seat(pick)}">Take the wheel</a><span class="turn-key">or press <kbd>W</kbd></span></div>
        <p class="turn-also">${esc(CHAPTERS.turn.also)} <a class="link" href="#/matches">See every match</a></p>
      </div>
    </div></section>`;
}

export function mountTurn(app: HTMLElement, data: Data): Cleanup {
  const section = app.querySelector<HTMLElement>('.turn')!,
    frame = section.querySelector<HTMLElement>('.turn-frame')!,
    start = section.querySelector<HTMLAnchorElement>('.turn-start')!,
    now = section.querySelector<HTMLElement>('.rival-now')!,
    radios = [...section.querySelectorAll<HTMLInputElement>('.rivals input')],
    tall = matchMedia('(max-aspect-ratio: 1/1)'),
    tally = readTally(),
    layers = [new Image(), new Image()]; // the rival, twice, so one colour can fade into the next
  let alive = true,
    reshape = () => {}, // when the window turns from wide to tall or back
    asked = 0,
    front = 0,
    touched = false,
    seen = 0; // how much of the window the section fills
  layers.forEach((im) => {
    im.className = 'rival';
    im.alt = '';
    frame.append(im);
  });
  const chosen = () => radios.find((r) => r.checked)!.value;
  const src = (id: string) => `./turn/${tall.matches ? 'tall' : 'wide'}-${id}.webp`;
  // put this entrant's robot in the picture
  async function paint(id: string, fade: boolean) {
    const mine = ++asked,
      next = layers[1 - front];
    next.src = src(id);
    try {
      await next.decode();
    } catch {
      return; // no picture: the one before it stays
    }
    if (!alive || mine !== asked) return;
    front = 1 - front;
    layers.forEach((im) => im.classList.toggle('quick', !fade));
    next.classList.add('on');
    layers[1 - front].classList.remove('on');
  }
  const say = () => {
    const id = chosen(),
      s = data.standings.find((x) => x.id === id)!,
      e = data.byId.get(id)!;
    now.innerHTML = `<b>${esc(e.name)}</b><span>finished ${nth(s.rank)} of ${data.standings.length}${tally[id]?.[0] ? ', and you have beaten it' : ''}</span>`;
    start.href = seat(id);
    section.style.setProperty('--rival', e.color);
  };
  // the first time it comes into view, the rival runs through all of them, from last place to first
  async function roll() {
    const last = chosen(),
      ids = radios.map((r) => r.value).reverse(),
      through = ids.slice(0, ids.indexOf(last) + 1);
    const pics = await Promise.all(
      through.map((id) => {
        const im = new Image();
        im.src = src(id);
        return im.decode().then(
          () => im, // held until the roll is over, so the browser keeps it decoded
          () => null,
        );
      }),
    );
    for (const id of through) {
      if (!alive || touched || pics.includes(null)) break;
      radios.forEach((r) => r.parentElement!.classList.toggle('lit', r.value === id));
      await paint(id, false);
      await new Promise((r) => setTimeout(r, 90));
    }
    radios.forEach((r) => r.parentElement!.classList.remove('lit'));
  }
  // everything heavy waits until the section is near
  let loaded: Promise<void> | null = null;
  const load = () =>
    (loaded ??= loadTurn()
      .then((where) => {
        const put = () => {
          const r = where[tall.matches ? 'tall' : 'wide'].rival;
          for (const im of layers)
            Object.assign(im.style, {
              left: `${r.x}%`,
              top: `${r.y}%`,
              width: `${r.w}%`,
              height: `${r.h}%`,
            });
        };
        put();
        reshape = () => {
          put();
          paint(chosen(), false);
        };
        if (alive) tall.addEventListener('change', reshape);
        paint(chosen(), false);
      })
      .catch((err) => {
        loaded = null; // ask again next time
        throw err;
      }));
  const near = new IntersectionObserver(
    ([en]) => {
      if (!en.isIntersecting) return;
      near.disconnect();
      load().catch(() => {});
      // the Drive page's code, so the start is quick
      const saver = (navigator as Navigator & { connection?: { saveData?: boolean } }).connection;
      if (!saver?.saveData)
        Promise.all([import('./drive'), import('../world/arena3d')]).catch(() => {});
    },
    { rootMargin: '80% 0px' },
  );
  near.observe(section);
  const view = new IntersectionObserver(
    ([en]) => {
      seen = en.intersectionRect.height / innerHeight;
      if (seen > 0.5 && !section.classList.contains('in')) {
        section.classList.add('in');
        if (!reduced())
          load()
            .then(roll)
            .catch(() => {});
      }
    },
    { threshold: [0, 0.2, 0.4, 0.5, 0.6, 0.8, 1] },
  );
  view.observe(section);
  radios.forEach((r) =>
    r.addEventListener('change', () => {
      touched = true;
      say();
      load()
        .then(() => paint(r.value, true))
        .catch(() => {});
    }),
  );
  // W starts, as it will drive forwards a moment later
  const onKey = (e: KeyboardEvent) => {
    if (e.code !== 'KeyW' || e.repeat || e.metaKey || e.ctrlKey || e.altKey || seen < 0.5) return;
    if ((e.target as HTMLElement).closest?.('input:not([type=radio]), select, textarea, dialog'))
      return;
    e.preventDefault();
    goTo(start.getAttribute('href')!);
  };
  addEventListener('keydown', onKey);
  say();
  return () => {
    alive = false;
    near.disconnect();
    view.disconnect();
    removeEventListener('keydown', onKey);
    tall.removeEventListener('change', reshape);
  };
}
