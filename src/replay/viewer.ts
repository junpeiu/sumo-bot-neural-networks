// replay viewer: one match (two bots + a seed) with a look inside each brain.
// featured matches play as recorded video. the rest run live in 3D
import { Bout, ringText, type Side } from './engine';
import { LiveView } from './live';
import { brainPanels, holdRoom } from './panels';
import { loadSide } from './side';
import { RULES } from './sim';
import { type Data, esc, secs } from '../data';
import { failed, put, relabel } from '../ui/shared';
export type ViewerSpec = { a: string; b: string; seed: number; aSlot: number };
const TICKS = 60; // simulation ticks per second
const LEAD = 150; // taking over: at least this many ticks (2.5 s) before the end

// recorded clips, from clips/index.json (written by showcase/clips.mjs)
type Clip = { file: string; seconds: number };
let clipList: Promise<Record<string, Clip>> | null = null;
const clips = () =>
  (clipList ??= fetch('./clips/index.json')
    .then((r) => (r.ok ? r.json() : { clips: {} }))
    .then((j) => j.clips ?? {})
    .catch(() => {
      clipList = null; // ask again next time
      return {};
    }));
export const clipKey = (s: ViewerSpec) => `${s.a}|${s.b}|${s.seed}|${s.aSlot}`;
export function createViewer(host: HTMLElement, data: Data) {
  host.innerHTML = `<div class="viewer">
    <div class="stage"><canvas class="stage-canvas" role="img" aria-label="The match, seen from above the ring"></canvas><video class="stage-video" aria-label="The match, as a recording" muted playsinline preload="auto" disableremoteplayback hidden></video>
      <div class="hud"><div class="hud-sides"></div><div class="hud-clock"><span class="clock">0.0 s</span><span class="ring">${ringText(RULES.radius)}</span></div></div>
      <div class="result" role="status"></div><div class="stage-loading">Loading match</div></div>
    <div class="controls" role="group" aria-label="Replay controls">
      <button class="btn js-play" type="button">Pause</button><button class="btn js-restart" type="button">Restart</button>
      <div class="seg" role="group" aria-label="Speed">${[0.5, 1, 2, 4].map((s) => `<button type="button" class="seg-btn${s === 1 ? ' on' : ''}" data-speed="${s}" aria-pressed="${s === 1}">${s}x</button>`).join('')}</div>
      <label class="check"><input type="checkbox" class="js-sensors"> Sensor lines</label><button class="btn js-take" type="button" title="Drive one of these robots yourself from this moment">Drive from here</button><span class="seed"></span>
    </div>
    <div class="brains"></div></div>`;
  const $ = <E extends HTMLElement>(s: string) => host.querySelector(s) as E;
  const stageEl = $('.stage'),
    video = $<HTMLVideoElement>('.stage-video');
  const live = new LiveView(stageEl, $<HTMLCanvasElement>('.stage-canvas'));
  let mode: 'video' | 'live' = 'live',
    bout: Bout | null = null,
    playing = true,
    speed = 1,
    raf = 0,
    last = 0,
    visible = true,
    endedAt = 0,
    alive = true;
  let panels: ReturnType<typeof brainPanels> | null = null;
  let clipEvents: AbortController | null = null;

  const setPlayLabel = (t: string) => relabel($('.js-play'), t);
  $('.js-play').addEventListener('click', () => {
    if (mode === 'video') {
      if (video.ended) restart();
      else if (video.paused) video.play().catch(() => {});
      else video.pause();
      return;
    }
    if (lost || bout?.done) {
      restart();
      return;
    }
    playing = !playing;
    setPlayLabel(playing ? 'Pause' : 'Play');
  });
  video.addEventListener('play', () => setPlayLabel('Pause'));
  video.addEventListener('pause', () => setPlayLabel(video.ended ? 'Replay' : 'Play'));
  $('.js-restart').addEventListener('click', () => restart());
  host.querySelectorAll<HTMLButtonElement>('.seg-btn').forEach((b) =>
    b.addEventListener('click', () => {
      speed = +b.dataset.speed!;
      video.playbackRate = speed;
      host.querySelectorAll('.seg-btn').forEach((x) => {
        x.classList.toggle('on', x === b);
        x.setAttribute('aria-pressed', String(x === b));
      });
    }),
  );
  $<HTMLInputElement>('.js-sensors').addEventListener('change', (e) => {
    live.showSensors = (e.target as HTMLInputElement).checked;
  });
  // hand the visitor the losing robot from this moment, or from just before the end
  $('.js-take').addEventListener('click', () => {
    if (!current || !bout || !spec) return;
    const end = new Bout(current.sides, current.seed);
    end.seek(1e9);
    const loser = end.sim.winner === null ? 0 : 1 - end.sim.winner,
      ids = spec.aSlot === 0 ? [spec.a, spec.b] : [spec.b, spec.a],
      from = Math.max(0, Math.min(bout.sim.tick, end.sim.tick - LEAD));
    location.hash = `#/drive?${new URLSearchParams({
      vs: ids[1 - loser],
      as: ids[loser],
      seed: String(current.seed),
      side: String(loser),
      from: String(from),
    })}`;
  });
  const io = new IntersectionObserver((es) => (visible = es[0].isIntersecting));
  io.observe(host);
  // nothing is fetched until the viewer is close to the screen: the 3D world is a few MB
  const close = new Promise<void>((go) => {
    const near = new IntersectionObserver(
      (es) => {
        if (!es.some((e) => e.isIntersecting)) return;
        near.disconnect();
        go();
      },
      { rootMargin: '150px 0px' },
    );
    near.observe(host);
  });
  let current: { sides: [Side, Side]; seed: number } | null = null,
    spec: ViewerSpec | null = null,
    lost: ViewerSpec | null = null; // a match that did not load
  function fresh() {
    bout = new Bout(current!.sides, current!.seed);
    endedAt = 0;
    $('.result').textContent = '';
  }
  function restart() {
    if (lost) load(lost);
    if (!current) return;
    fresh();
    if (mode === 'video') {
      video.currentTime = 0;
      video.play().catch(() => {});
      return;
    }
    live.reset();
    playing = true;
    setPlayLabel('Pause');
  }
  let loading = 0;
  async function load(next: ViewerSpec) {
    const id = ++loading;
    lost = null;
    $('.stage-loading').hidden = false;
    $('.stage-loading').classList.remove('error');
    $('.stage-loading').textContent = 'Loading match';
    $<HTMLButtonElement>('.js-take').disabled = true;
    holdRoom(
      $('.brains'),
      [next.a, next.b].map((b) => data.byId.get(b)?.shape ?? ''),
    );
    await close;
    if (id !== loading || !alive) return;
    try {
      const [[A, B], list] = await Promise.all([
        Promise.all([loadSide(data, next.a), loadSide(data, next.b)]),
        clips(),
      ]);
      if (id !== loading || !alive) return;
      const sides: [Side, Side] = next.aSlot === 0 ? [A, B] : [B, A];
      current = { sides, seed: next.seed };
      spec = next;
      $<HTMLButtonElement>('.js-take').disabled = false;
      bout = null; // the match before it stops, and its names and networks go
      $('.result').textContent = '';
      $('.hud-sides').innerHTML = sides
        .map(
          (s) =>
            `<span class="chip"><i style="background:${esc(s.color)}"></i>${esc(s.name)}</span>`,
        )
        .join('<span class="vs">vs</span>');
      $('.seed').textContent = `seed ${next.seed}`;
      panels = brainPanels($('.brains'), sides);
      // a pairing seen from the other side uses the same recording
      const clip =
        list[clipKey(next)] ??
        list[clipKey({ a: next.b, b: next.a, seed: next.seed, aSlot: 1 - next.aSlot })];
      if (clip) playClip(clip);
      else await playLive();
      if (id !== loading || !alive) return;
      if (mode === 'live') $('.stage-loading').hidden = true;
    } catch (err) {
      if (id !== loading || !alive) return; // another match was picked meanwhile
      // nothing of the match before it stays on the page
      lost = next;
      current = bout = panels = null;
      video.pause();
      for (const s of ['.brains', '.hud-sides', '.seed', '.result']) $(s).textContent = '';
      const box = $('.stage-loading');
      box.classList.add('error');
      box.innerHTML = `<p>${esc(failed('Could not load this match.', err))}</p><button type="button" class="btn">Try again</button>`;
      box.querySelector('button')!.addEventListener('click', () => load(next));
    }
  }
  // recorded video: the simulation follows the video's clock, so the panels match the picture
  function playClip(clip: Clip) {
    mode = 'video';
    $('.check').hidden = true; // sensor lines are drawn in the live view only
    live.drag = false;
    stageEl.classList.add('recorded');
    live.hidden = true;
    video.hidden = false;
    fresh();
    video.src = `./${clip.file}`;
    video.playbackRate = speed;
    clipEvents?.abort(); // drop the listeners of the clip shown before
    clipEvents = new AbortController();
    const opts = { once: true, signal: clipEvents.signal };
    const ready = () => ($('.stage-loading').hidden = true);
    video.addEventListener('loadeddata', ready, opts);
    video.addEventListener(
      'error',
      () => {
        if (mode === 'video' && current) playLive().then(ready); // no video: run it live instead
      },
      opts,
    );
    video.play().catch(() => setPlayLabel('Play'));
  }
  async function playLive() {
    clipEvents?.abort();
    mode = 'live';
    $('.check').hidden = false;
    live.drag = true;
    stageEl.classList.remove('recorded');
    video.pause();
    video.removeAttribute('src');
    video.load();
    video.hidden = true;
    live.hidden = false;
    await live.ready();
    if (!alive) return;
    live.setBots(current!.sides.map((x) => x.color));
    fresh();
    live.reset();
    playing = false; // it starts once everything is there
    await live.whole();
    if (alive && mode === 'live') restart();
  }
  function frame(now: number) {
    raf = requestAnimationFrame(frame);
    const dt = live.held ? 0 : Math.min(0.05, (now - last) / 1000 || 0);
    last = now;
    if (!visible || !bout) return;
    if (mode === 'video') {
      const tick = Math.round(video.currentTime * TICKS);
      if (bout.sim.tick > tick) fresh(); // went back: replay from the start
      bout.seek(tick);
    } else {
      if (playing) bout.advance(dt, speed);
      live.frame(bout.sim, playing ? dt : 0, playing);
    }
    put($('.clock'), `${secs(bout.time)} s`);
    put($('.ring'), ringText(bout.sim.radius));
    if (bout.done && !endedAt) {
      endedAt = now;
      const r = $('.result');
      r.textContent = bout.resultText;
      if (mode === 'live') setPlayLabel('Replay');
    }
    panels?.update(bout, dt);
  }
  raf = requestAnimationFrame(frame);
  return {
    load,
    destroy() {
      alive = false;
      clipEvents?.abort();
      cancelAnimationFrame(raf);
      io.disconnect();
      video.pause();
      video.removeAttribute('src');
      video.load();
      live.dispose();
    },
  };
}
