// test arena: set up any match (2, 4 or 6 bots, any seed) and run it live in the browser.
// the same simulation that scored the tournament, with the same 3D view as the replays
import { type Data, loadBot, esc, PRACTICE_BOTS, PRACTICE_NOTES, secs } from '../data';
import { type Cleanup, failed, keepInAddress, put, relabel } from '../ui/shared';
import { Bout, ringText, type Side } from '../replay/engine';
import { LiveView } from '../replay/live';
import { brainPanels } from '../replay/panels';
import { RULES, createNetworkRunner } from '../replay/sim';

const SIZES = [2, 4, 6];
const STEP_TICKS = RULES.hz / RULES.decisionHz; // one decision
const PRACTICE_COLORS = ['#56616d', '#7f8b98', '#aab4bf', '#cfd6dd']; // greys, spread so four can be told apart
// for a bot picked twice, or a network loaded from a file
const SPARE_COLORS = ['#00e5ff', '#ff3b30', '#d500f9', '#8d6e63', '#3d5a80', '#6a4c93']; // far from every entrant
type Pick = { id: string; name: string; color: string; net?: () => Promise<unknown> };

export function arena(app: HTMLElement, data: Data, params: URLSearchParams): Cleanup {
  const ids = data.standings.map((s) => s.id);
  const own = new Map<string, { name: string; net: unknown }>(); // networks loaded from files
  const pick = (id: string): Pick | null => {
    const e = data.byId.get(id);
    if (e) return { id, name: e.name, color: e.color, net: () => loadBot(e) };
    const p = PRACTICE_BOTS.indexOf(id);
    if (p >= 0) return { id, name: id, color: PRACTICE_COLORS[p] };
    const f = own.get(id);
    if (f) return { id, name: f.name, color: SPARE_COLORS[0], net: async () => f.net };
    return null;
  };
  const asked = ['a', 'b'].map((k) => params.get(k) ?? '').map((x) => (pick(x) ? x : null)),
    others = ids.filter((x) => !asked.includes(x));
  const chosen = [...asked.map((x) => x ?? others.shift()!), ...others].slice(0, 6);
  let size = 2,
    seed = Math.floor(Math.random() * 1000) + 1;

  app.innerHTML = `<div class="page arena"><h1>Test arena</h1>
    <p class="lede">Set up your own match. Pick any of the ${data.entrants.length} networks, the practice bots or a network file of your own, and press Start. The match is worked out live in your browser, with the same simulation that scored the tournament. The tournament itself was one against one, so matches with four or six robots only ever happen here. You can also switch off some of a network's neurons and see how well it copes.</p>
    <form class="arena-setup" autocomplete="off">
      <div class="arena-row">
        <div class="field"><span>Format</span><div class="seg js-size" role="group" aria-label="Number of bots">${SIZES.map((n) => `<button type="button" class="seg-btn" data-n="${n}">${n === 2 ? '1 vs 1' : `${n} bots`}</button>`).join('')}</div></div>
        <label class="field"><span>Starting position (seed)</span><span class="seed-in"><input class="js-seed" type="number" min="1" max="4294967295" inputmode="numeric"><button class="btn js-new" type="button">New</button></span></label>
        <div class="field"><span>Your own network</span><span class="seed-in"><button class="btn js-file" type="button">Load a file</button><input class="js-file-in" type="file" accept=".json,application/json" hidden></span></div>
      </div>
      <div class="arena-bots"></div>
      <p class="fine js-own">Network files use the same JSON format as the downloads on each bot's page. The file stays in your browser.</p>
      <p class="notice" role="alert" hidden></p>
    </form>
    <div class="viewer">
      <div class="stage"><canvas class="stage-canvas" role="img" aria-label="The match, seen from above the ring"></canvas>
        <div class="hud"><div class="hud-sides"></div><div class="hud-clock"><span class="clock">0.0 s</span><span class="ring">${ringText(RULES.radius)}</span></div></div>
        <div class="result" role="status"></div><div class="stage-loading">Loading the arena</div></div>
      <div class="controls" role="group" aria-label="Match controls">
        <button class="btn primary js-play" type="button">Start</button><button class="btn js-restart" type="button">Restart</button><button class="btn js-step" type="button" title="Move forward one decision, 1/20 s">Step</button>
        <div class="seg" role="group" aria-label="Speed">${[0.5, 1, 2, 4].map((s) => `<button type="button" class="seg-btn${s === 1 ? ' on' : ''}" data-speed="${s}" aria-pressed="${s === 1}">${s}x</button>`).join('')}</div>
        <label class="check"><input type="checkbox" class="js-sensors"> Sensor lines</label>
      </div>
      <div class="brains"></div></div>
    <div class="arena-more">
      <section><h2>This session</h2><ol class="arena-log"><li class="empty">Results from your matches show up here.</li></ol></section>
      <section><h2>The rules</h2><dl class="arena-rules">
        <div><dt>Match length</dt><dd>${RULES.duration} s</dd></div>
        <div><dt>Ring</dt><dd>${RULES.radius * 2} m across, shrinks from ${RULES.shrinkAt} s</dd></div>
        <div><dt>Physics, decisions</dt><dd>${RULES.hz} Hz, ${RULES.decisionHz} Hz</dd></div>
        <div><dt>Each bot</dt><dd>${RULES.botRadius * 2} m wide, ${RULES.mass} kg</dd></div>
      </dl><p class="fine">Push the others out of the ring. The last bot inside wins. If time runs out, or the last bots leave together, it is a draw. Every bot has the same body, motors and sensors.</p></section>
    </div></div>`;

  const $ = <E extends HTMLElement>(s: string) => app.querySelector(s) as E;
  const stageEl = $('.stage'),
    form = $<HTMLFormElement>('.arena-setup'),
    seedIn = $<HTMLInputElement>('.js-seed'),
    fileIn = $<HTMLInputElement>('.js-file-in'),
    notice = $('.notice');
  const tell = (text: string) => {
    notice.textContent = text;
    notice.hidden = !text;
  };
  const live = new LiveView(stageEl, $<HTMLCanvasElement>('.stage-canvas'));
  let finished: Bout | null = null;
  let bout: Bout | null = null,
    panels: ReturnType<typeof brainPanels> | null = null,
    playing = false,
    started = false,
    logged = false,
    speed = 1,
    raf = 0,
    last = 0,
    visible = true,
    alive = true,
    busy = false, // a match is being set up
    eager = false, // Start was pressed meanwhile
    build = 0;

  // the contender menus
  const options = (sel: string) =>
    `<optgroup label="Entrants">${ids.map((id) => `<option value="${esc(id)}"${id === sel ? ' selected' : ''}>${esc(data.byId.get(id)!.name)}</option>`).join('')}</optgroup>` +
    `<optgroup label="Practice bots">${PRACTICE_BOTS.map((p) => `<option value="${p}" title="${esc(PRACTICE_NOTES[p])}"${p === sel ? ' selected' : ''}>${p}</option>`).join('')}</optgroup>` +
    (own.size
      ? `<optgroup label="Your networks">${[...own].map(([id, f]) => `<option value="${esc(id)}"${id === sel ? ' selected' : ''}>${esc(f.name)}</option>`).join('')}</optgroup>`
      : '');
  function drawMenus() {
    while (chosen.length < size) chosen.push(ids.find((x) => !chosen.includes(x)) ?? ids[0]);
    $('.arena-bots').innerHTML = chosen
      .slice(0, size)
      .map(
        (id, i) =>
          `<label class="field"><span><i class="dot" style="background:${esc(colors()[i])}"></i>Bot ${i + 1}</span><select data-i="${i}">${options(id)}</select></label>`,
      )
      .join('');
    app.querySelectorAll<HTMLButtonElement>('.js-size .seg-btn').forEach((b) => {
      b.classList.toggle('on', +b.dataset.n! === size);
      b.setAttribute('aria-pressed', String(+b.dataset.n! === size));
    });
    seedIn.value = String(seed);
  }
  // each bot's colour. a colour already on the mat goes to the next spare one
  function colors() {
    const used = new Set<string>();
    return chosen.slice(0, size).map((id) => {
      let c = pick(id)!.color;
      if (used.has(c)) c = SPARE_COLORS.find((x) => !used.has(x)) ?? c;
      used.add(c);
      return c;
    });
  }

  // set up a fresh match from the menus, paused at the start
  async function setup() {
    const id = ++build;
    busy = true;
    playing = started = false; // the match before it stops
    setPlay();
    tell('');
    $('.result').textContent = '';
    const cs = colors(),
      picks = chosen.slice(0, size).map((x) => pick(x)!);
    const seen = new Map<string, number>();
    try {
      const [sides] = await Promise.all([
        Promise.all(
          picks.map(async (p, i): Promise<Side> => {
            const n = (seen.get(p.name) ?? 0) + 1;
            seen.set(p.name, n);
            const name = n > 1 ? `${p.name} ${n}` : p.name;
            return p.net
              ? { name, color: cs[i], net: await p.net() }
              : { name, color: cs[i], script: p.id };
          }),
        ),
        live.ready(),
      ]);
      if (id !== build || !alive) return;
      $('.result').textContent = ''; // the last match may have ended while this one loaded
      panels = brainPanels($('.brains'), sides, true); // before the match: it runs on the copies made here
      bout = new Bout(sides, seed);
      playing = started = logged = false;
      live.setBots(cs);
      live.reset();
      setPlay();
      $('.hud-sides').classList.toggle('many', size > 2);
      $('.hud-sides').innerHTML = sides
        .map(
          (s) =>
            `<span class="chip"><i style="background:${esc(s.color)}"></i>${esc(s.name)}</span>`,
        )
        .join(size === 2 ? '<span class="vs">vs</span>' : '');
      await live.whole();
      if (id !== build || !alive) return;
      busy = false;
      $('.stage-loading').hidden = true;
      $('.stage-loading').classList.remove('error');
      if (eager) {
        eager = false;
        playing = started = true;
        setPlay();
      }
      // a link to this match up (networks from files stay out of it)
      const q = new URLSearchParams();
      chosen.slice(0, 2).forEach((x, i) => !own.has(x) && q.set(i ? 'b' : 'a', x));
      keepInAddress(`#/arena${String(q) && `?${q}`}`);
    } catch (err) {
      if (id !== build || !alive) return; // another match was set up meanwhile
      busy = false;
      bout = null; // the last match does not go on behind the message
      playing = started = eager = false;
      setPlay();
      $('.stage-loading').textContent = failed('Could not set up this match.', err);
      $('.stage-loading').classList.add('error');
      $('.stage-loading').hidden = false;
    }
  }
  const setPlay = () => {
    const text = bout?.done ? 'Again' : playing ? 'Pause' : started ? 'Play' : 'Start';
    relabel($('.js-play'), text);
  };
  function restart() {
    if (!bout) return;
    bout = new Bout(bout.sides, seed);
    live.reset();
    $('.result').textContent = '';
    logged = false;
  }

  // the same bots from another starting position. neurons that are off stay off
  function reseed() {
    if (!bout || busy) {
      setup();
      return;
    }
    restart();
    playing = started = false;
    setPlay();
  }

  // setup controls
  app.querySelectorAll<HTMLButtonElement>('.js-size .seg-btn').forEach((b) =>
    b.addEventListener('click', () => {
      size = +b.dataset.n!;
      drawMenus();
      setup();
    }),
  );
  form.addEventListener('change', (e) => {
    const t = e.target as HTMLElement;
    if (t instanceof HTMLSelectElement && t.dataset.i) {
      chosen[+t.dataset.i] = t.value;
      // the menu keeps the keyboard, only the colours are drawn again
      const cs = colors();
      app
        .querySelectorAll<HTMLElement>('.arena-bots .dot')
        .forEach((dot, i) => (dot.style.background = cs[i]));
      setup();
    } else if (t === seedIn) {
      const v = Math.round(+seedIn.value);
      seedIn.value = String(v >= 1 && v <= 4294967295 ? v : seed);
      if (+seedIn.value !== v) {
        tell('A starting position is a whole number from 1 to 4294967295.');
        return;
      }
      tell('');
      seed = v;
      reseed();
    }
  });
  form.addEventListener('submit', (e) => e.preventDefault());
  $('.js-new').addEventListener('click', () => {
    seed = Math.floor(Math.random() * 999999) + 1;
    seedIn.value = String(seed);
    reseed();
  });
  $('.js-file').addEventListener('click', () => fileIn.click());
  fileIn.addEventListener('change', async () => {
    const file = fileIn.files?.[0];
    fileIn.value = '';
    if (!file) return;
    try {
      if (file.size > 20e6) throw new Error('The file is over 20 MB.');
      let net: unknown;
      try {
        net = JSON.parse(await file.text());
        if (!(net as { layers?: unknown[] }).layers?.length) throw new TypeError();
        createNetworkRunner(net as never); // throws if the network is not usable
      } catch (err) {
        if (err instanceof TypeError || err instanceof SyntaxError)
          throw new Error('It does not hold a network in this format.');
        throw new Error(`${(err as Error).message}.`);
      }
      const id = `file${own.size + 1}`;
      own.set(id, { name: file.name.replace(/\.json$/i, '').slice(0, 40) || 'Your network', net });
      chosen[0] = id;
      drawMenus();
      setup();
    } catch (err) {
      tell(`That file could not be used: ${(err as Error).message}`);
    }
  });

  // match controls
  $('.js-play').addEventListener('click', () => {
    if (busy || !bout) {
      eager = true;
      if (!busy) setup(); // it failed to load: try again
      return;
    }
    if (bout.done) {
      restart();
      playing = true;
    } else playing = !playing;
    started = true;
    setPlay();
  });
  // back to the start; keeps playing if the match was running
  $('.js-restart').addEventListener('click', () => {
    restart();
    setPlay();
  });
  $('.js-step').addEventListener('click', () => {
    if (!bout || bout.done) return;
    playing = false;
    started = true;
    bout.seek(bout.sim.tick + STEP_TICKS);
    setPlay();
  });
  app.querySelectorAll<HTMLButtonElement>('.controls .seg-btn').forEach((b) =>
    b.addEventListener('click', () => {
      speed = +b.dataset.speed!;
      app.querySelectorAll('.controls .seg-btn').forEach((x) => {
        x.classList.toggle('on', x === b);
        x.setAttribute('aria-pressed', String(x === b));
      });
    }),
  );
  $<HTMLInputElement>('.js-sensors').addEventListener('change', (e) => {
    live.showSensors = (e.target as HTMLInputElement).checked;
  });
  const io = new IntersectionObserver((es) => (visible = es[0].isIntersecting));
  io.observe($('.viewer')); // the ring or the networks under it

  function finish(b: Bout) {
    const r = $('.result');
    r.textContent = b.resultText;
    playing = false;
    setPlay();
    if (logged) return;
    logged = true;
    const log = $('.arena-log');
    log.querySelector('.empty')?.remove();
    const li = document.createElement('li');
    li.innerHTML = `<span class="mono">seed ${b.seed}</span><span>${b.sides
      .map((s, i) => {
        const n = panels?.cuts(i) ?? 0;
        return `<i class="dot" style="background:${esc(s.color)}"></i>${esc(s.name)}${n ? ` (${n} ${n === 1 ? 'neuron' : 'neurons'} off)` : ''}`;
      })
      .join(
        ', ',
      )}</span><b>${esc(b.resultText)}${b.sim.winner !== null ? ` in ${secs(b.time)} s` : ''}</b>`;
    log.prepend(li);
    while (log.children.length > 8) log.lastElementChild!.remove();
  }
  function frame(now: number) {
    raf = requestAnimationFrame(frame);
    const dt = live.held ? 0 : Math.min(0.05, (now - last) / 1000 || 0);
    last = now;
    const b = bout;
    if (!visible || !b) return;
    if (playing) b.advance(dt, speed);
    live.frame(b.sim, playing || b.done ? dt : 0, playing); // after the end the loser still falls
    put($('.clock'), `${secs(b.time)} s`);
    put($('.ring'), ringText(b.sim.radius));
    if (b.done && finished !== b) {
      finished = b; // each match is scored once
      finish(b);
    }
    panels?.update(b, dt);
  }

  drawMenus();
  setup();
  raf = requestAnimationFrame(frame);
  return () => {
    alive = false;
    cancelAnimationFrame(raf);
    io.disconnect();
    live.dispose();
  };
}
