// Landing page film (made by showcase/film.mjs) and its live readouts.
// The readouts use values saved with each frame, so they match the picture.
import { homeMarkup, CHAPTER_VIEW } from './home';
import { attribution } from '../replay/engine';
import { drawBrain, inputNames } from '../replay/brain';
import { pushRow } from '../replay/panels';
import { type Data, loadBot, esc, secs } from '../data';
import type { FilmManifest, FilmRow } from './studio';

type Net = Awaited<ReturnType<typeof loadBot>>;

export function mountFilm(app: HTMLElement, data: Data): () => void {
  app.innerHTML = homeMarkup(data);
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const stage = document.createElement('div');
  stage.className = 'film';
  stage.setAttribute('aria-hidden', 'true');
  const video = document.createElement('video');
  video.muted = true;
  video.loop = true;
  video.playsInline = true;
  video.preload = reduce ? 'metadata' : 'auto'; // with reduced motion it never plays, so skip the download
  video.poster = './film/first.webp'; // the frame the film starts on
  video.setAttribute('muted', '');
  video.setAttribute('playsinline', '');
  stage.append(video);
  document.body.prepend(stage);
  const io = new IntersectionObserver(
    (es) => es.forEach((e) => e.target.classList.toggle('in', e.isIntersecting)),
    { threshold: 0, rootMargin: '0px 0px -18% 0px' },
  );
  app.querySelectorAll('.reveal').forEach((el) => io.observe(el));
  const chapters = [...app.querySelectorAll<HTMLElement>('.chapter')],
    sensorBars = [...app.querySelectorAll<HTMLElement>('.sensor .axis i')],
    // each readout runs while any part of it is on screen
    [sensors, brain, clock] = ['.sensor-panel', '.brain-live', '.readout'].map((s) =>
      app.querySelector<HTMLElement>(s)!,
    ),
    onScreen = (el: HTMLElement) => {
      const b = el.getBoundingClientRect();
      return b.bottom > 0 && b.top < innerHeight;
    };
  const brainCanvas = app.querySelector<HTMLCanvasElement>('#home-brain')!,
    pushList = app.querySelector<HTMLElement>('#home-push')!,
    nowPlaying = app.querySelector<HTMLElement>('.now-playing')!,
    nowMatch = nowPlaying.querySelector('a')!,
    pause = nowPlaying.querySelector('button')!;
  let stopped = reduce; // by the visitor, or from the start with reduced motion
  let film: FilmManifest | null = null,
    rows: FilmRow[] = [],
    alive = true,
    raf = 0,
    last = 0,
    sincePush = 1,
    labelled = -1,
    resting = false;
  const turn = app.querySelector<HTMLElement>('.turn')!;
  const nets = new Map<string, Net>();

  fetch('./film/loop.json')
    .then((r) => (r.ok ? r.json() : Promise.reject(new Error('no film'))))
    .then((m: FilmManifest) => {
      if (!alive) return;
      film = m;
      // 720p on small screens and data saver
      const saver = (navigator as Navigator & { connection?: { saveData?: boolean } }).connection
          ?.saveData,
        small = window.innerWidth < 900 || window.innerWidth * devicePixelRatio < 1300;
      // the first play skips the fade from black, so it goes on from the poster
      video.src = `./film/${saver || small ? m.files.sd : m.files.hd}#t=0.6`;
      play();
      fetch(`./film/${m.track}`)
        .then((r) => r.json())
        .then((t: FilmRow[]) => {
          if (alive) rows = t;
        })
        .catch(() => {});
      for (const id of new Set(m.matches.map((x) => x.left))) {
        const e = data.byId.get(id);
        if (e)
          loadBot(e)
            .then((net) => nets.set(id, net))
            .catch(() => {});
      }
    })
    .catch(() => {});

  const me = data.byId.get('junpei')?.name,
    who = (name: string) => esc(name === me ? `${name} (me)` : name);
  const label = (i: number) => {
    const m = film!.matches[i];
    labelled = i;
    nowPlaying.hidden = false;
    nowMatch.href = `#/matches?${new URLSearchParams({ a: m.a, b: m.b, seed: String(m.seed), side: String(m.aSlot) })}`;
    nowMatch.innerHTML = `<i style="background:${esc(m.colors[0])}"></i>${who(m.names[0])} <span>vs</span> <i style="background:${esc(m.colors[1])}"></i>${who(m.names[1])}`;
  };
  function frame(now: number) {
    raf = requestAnimationFrame(frame);
    const dt = Math.min(0.05, (now - last) / 1000 || 0);
    last = now;
    const mid = window.scrollY + window.innerHeight / 2;
    let chapter = 0;
    for (let i = 0; i < chapters.length; i++) if (mid >= chapters[i].offsetTop) chapter = i;
    const view = CHAPTER_VIEW[chapter] ?? {};
    // hide the pill while text from this chapter or the next is behind it
    const pill = nowPlaying.getBoundingClientRect(),
      covered = [chapters[chapter], chapters[chapter + 1]].some((c) => {
        const b = c?.querySelector('.copy, .panel, .turn-pic')?.getBoundingClientRect();
        return (
          !!b &&
          pill.left < b.right &&
          pill.right > b.left &&
          pill.top < b.bottom &&
          pill.bottom > b.top
        );
      });
    nowPlaying.classList.toggle('away', covered);
    stage.classList.toggle('dim', !!view.dim);
    // the last section covers the film, so it rests there
    const top = turn.getBoundingClientRect().top,
      covers = top < 2;
    // its top edge melts into the film while it slides in, and is solid once it fills the window
    if (top < innerHeight)
      turn.style.setProperty(
        '--melt',
        Math.max(0, Math.min(1, top / (innerHeight * 0.4))).toFixed(3),
      );
    if (covers !== resting) {
      resting = covers;
      stage.classList.toggle('covered', covers);
      if (resting) video.pause();
      else play();
    }
    if (!film || !rows.length) return;
    const row =
      rows[Math.max(0, Math.min(rows.length - 1, Math.floor(video.currentTime * film.fps)))];
    if (!row) return;
    if (row.m !== labelled && film.matches[row.m]) label(row.m);
    if (onScreen(sensors))
      for (let i = 0; i < sensorBars.length; i++)
        sensorBars[i].style.transform = `scaleX(${(row.obs[i] ?? 0).toFixed(3)})`;
    const net = nets.get(film.matches[row.m]?.left ?? '');
    if (net && row.trace.length && onScreen(brain)) {
      drawBrain(brainCanvas, net, row.trace);
      sincePush += dt;
      if (sincePush > 0.2) {
        sincePush = 0;
        pushList.innerHTML = attribution(net, row.trace, inputNames(row.trace[0].length))
          .slice(0, 3)
          .map(pushRow)
          .join('');
      }
    }
    if (onScreen(clock)) {
      app.querySelector('#ro-time')!.textContent = `${secs(row.t)} s`;
      app.querySelector('#ro-ring')!.textContent = `${(2 * row.r).toFixed(1)} m`;
      const now = app.querySelector<HTMLElement>('#ro-now')!;
      now.style.left = `${Math.min(100, (100 * row.t) / 45).toFixed(2)}%`;
      now.style.height = `${(20 * row.r).toFixed(1)}%`;
    }
  }
  raf = requestAnimationFrame(frame);
  // no need to play the film in a hidden tab
  const onVisible = () => (document.hidden ? video.pause() : play());
  function play() {
    if (stopped || resting || !video.src) return;
    video.play().catch(() => {
      /* autoplay blocked, keep the poster */
    });
  }
  const showState = () => {
    pause.classList.toggle('off', video.paused);
    pause.setAttribute('aria-label', video.paused ? 'Play the film' : 'Pause the film');
  };
  for (const type of ['play', 'pause']) video.addEventListener(type, showState);
  showState();
  pause.addEventListener('click', () => {
    stopped = !video.paused;
    if (stopped) video.pause();
    else play();
  });
  document.addEventListener('visibilitychange', onVisible);
  return () => {
    alive = false;
    document.removeEventListener('visibilitychange', onVisible);
    cancelAnimationFrame(raf);
    io.disconnect();
    video.pause();
    video.removeAttribute('src');
    video.load();
    stage.remove();
  };
}
