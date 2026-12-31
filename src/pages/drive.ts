// drive a robot yourself: against any network, from the start or from a moment in a recorded match.
// a finished match becomes a link that replays it from the driver's own inputs
import { type Data, esc, PRACTICE_BOTS, secs } from '../data';
import { type Cleanup, failed, keepInAddress, nth, put, reduced } from '../ui/shared';
import { Bout, ringText, type Side } from '../replay/engine';
import { LiveView } from '../replay/live';
import { brainPanels, holdRoom } from '../replay/panels';
import { loadSide } from '../replay/side';
import { ArenaSound } from '../replay/sound';
import {
  Stick,
  TUNE,
  NORMAL,
  CONTROLS,
  atRest,
  packLog,
  unpackLog,
  wheelsOf,
} from '../replay/drive';
import { tunePanel } from '../ui/tune';
import { RULES } from '../replay/sim';
import { readTally, saveTally } from '../replay/tally';
import { connected, countEvent, readRecord, recordDrive, type Record3 } from '../backend';
import { Shove, matchesIn, peopleShare, shares } from '../ui/shove';
import '../styles/turn.css';
import '../styles/features.css';

const YOU = '#ff6a3d';
const STEP = RULES.hz / RULES.decisionHz; // ticks per decision
// 95% range for a share of points from n matches (Wilson)
export function wilson(p: number, n: number): [number, number] {
  const z = 1.96,
    d = 1 + (z * z) / n,
    mid = (p + (z * z) / (2 * n)) / d,
    half = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / d;
  return [Math.max(0, mid - half), Math.min(1, mid + half)];
}
const int = (v: string | null, lo: number, hi: number, fallback: number) => {
  const n = Math.round(Number(v ?? NaN));
  return Number.isFinite(n) && n >= lo && n <= hi ? n : fallback;
};

export function drive(app: HTMLElement, data: Data, params: URLSearchParams): Cleanup {
  const known = (id: string | null) =>
    !!id && (data.byId.has(id) || PRACTICE_BOTS.includes(id)) ? id : null;
  const order = data.standings.map((s) => s.id); // first place to last
  const nameOf = (id: string) => data.byId.get(id)?.name ?? id;
  const colorOf = (id: string) => data.byId.get(id)?.color ?? '#7b8794';
  let tally = readTally();
  let everyone: Map<string, Record3> | null = null; // all visitors' record, by robot
  const beaten = (id: string) => (tally[id]?.[0] ?? 0) > 0;

  // what this page was opened for
  const as = known(params.get('as')), // the robot being taken over
    log = params.get('r') ? unpackLog(params.get('r')!) : null; // someone's recorded inputs
  const gone = params.has('vs') && !known(params.get('vs')); // a robot that is not here
  let vs = known(params.get('vs')) ?? order[0],
    seed = int(params.get('seed'), 1, 4294967295, 0) || newSeed(),
    slot = int(params.get('side'), 0, 1, 0);
  let from = as ? Math.floor(int(params.get('from'), 0, 2700, 0) / STEP) * STEP : 0;
  let mode: 'free' | 'takeover' | 'replay' = log && !gone ? 'replay' : as ? 'takeover' : 'free';
  function newSeed() {
    return Math.floor(Math.random() * 999999) + 1;
  }

  // from the landing page: the window is filled at once and the match starts as soon as the ring has loaded
  const go = params.get('go') === '1' && !gone && mode === 'free';
  const touch = matchMedia('(pointer: coarse)').matches;
  const tuning = params.get('tune') === '1'; // the test panel: key strengths and driving alone
  let alone = false;

  app.innerHTML = `<div class="page drive${go ? ' filled' : ''}"><div class="drive-top">
      <div class="drive-head"><h1></h1><p class="lede js-lede"></p></div>
      <div class="starters" style="--n:${data.standings.length}" role="group" aria-label="Choose an opponent, from first place to last">${data.standings
        .map(
          (s) =>
            `<button type="button" class="rung" data-id="${esc(s.id)}" style="--bot:${esc(colorOf(s.id))}"><img src="./portraits/${esc(s.id)}.webp" width="320" height="316" alt="" decoding="async" draggable="false"><span class="rung-name"><b>${s.rank}</b>${esc(nameOf(s.id))}</span></button>`,
        )
        .join('')}</div>
      <div class="drive-frame"><div class="viewer">
        <div class="stage drive-stage" tabindex="0" role="application" aria-label="The ring. Drive with the arrow keys or W, A, S and D."><canvas class="stage-canvas"></canvas>
          <div class="stage-loading"><span>Loading the ring</span></div>
          <div class="hud"><div class="hud-sides"></div><div class="hud-clock"><span class="clock">0.0 s</span><span class="ring">${ringText(RULES.radius)}</span></div></div>
          <div class="count" aria-live="assertive" hidden></div>${touch && !log ? '<p class="count-tip">Put a thumb on the ring and push it the way you want to go.</p>' : ''}
          <div class="stick" aria-hidden="true" hidden><i></i></div>
          <div class="drive-play"></div>
          <div class="drive-card" hidden></div></div>
        <button class="drive-back" type="button" aria-label="Back to the choice of opponent"><svg viewBox="0 0 20 20" width="20" height="20" aria-hidden="true"><path d="M17 10H3.5M9 4l-6 6 6 6"/></svg>${touch ? '' : '<kbd>Esc</kbd>'}</button>
        <div class="controls" role="group" aria-label="Match controls">
          <button class="btn primary js-go" type="button">Start</button>
          <div class="seg" role="group" aria-label="Speed"><button type="button" class="seg-btn on" data-speed="1" aria-pressed="true">Full speed</button><button type="button" class="seg-btn" data-speed="0.5" aria-pressed="false">Half speed</button></div>
          <div class="seg js-cam" role="group" aria-label="Camera"><button type="button" class="seg-btn on" data-cam="chase" aria-pressed="true">Behind you</button><button type="button" class="seg-btn" data-cam="above" aria-pressed="false">Whole ring</button></div>
          <label class="check"><input type="checkbox" class="js-sound"> Sound</label>
          <label class="check net-check"><input type="checkbox" class="js-net"> Its network</label>
          <span class="keys"><kbd>W</kbd><kbd>A</kbd><kbd>S</kbd><kbd>D</kbd> or arrow keys</span>
        </div></div></div></div>
    <p class="sr js-said" role="status"></p>
    <section class="everyone" hidden><h2></h2><p></p></section>
    <section class="you"></section>
    <div class="drive-more"><section><h2>What you are up against</h2><p>Your opponent reads 15 sensors 20 times a second and answers each time with two wheel powers. This is the network that does it.<span class="net-note"> Tick "Its network" during a match to watch it work.</span></p><div class="brains-home"><div class="brains"></div></div></section>
      <section><h2>How to push</h2><ul class="tips"><li>Ease off before the rope. At full speed you cross the ring in about two seconds.</li><li>Two robots nose to nose are evenly matched. Push it from the side instead: its wheels only push forwards and backwards.</li><li>Stay near the middle. From 30 seconds the ring shrinks, and whoever is further out goes first.</li><li>If it charges and you are near the rope, turn along the edge, because backing up takes you out of the ring.</li></ul>
      <p class="fine">Your inputs go through the same 20 decisions a second as a network's, into the same simulation that scored the tournament. Matches you drive here are not part of the tournament.${connected ? ' At full speed they are added to the record of everyone who has driven here. What is kept is the result and how you drove, with nothing about who you are. I may use them later to train a network that drives the way people do.' : ''}</p></section></div></div>`;
  const $ = <E extends HTMLElement>(s: string) => app.querySelector(s) as E;
  const stageEl = $('.drive-stage'),
    card = $('.drive-card'),
    count = $('.count'),
    knob = $('.stick');
  // a match fills the window. Escape or the arrow brings the page back
  const page = $('.drive'),
    viewer = $('.viewer');
  const filled = () => page.classList.contains('filled');
  function fill(on: boolean) {
    const grow = on && !filled() && !reduced(),
      r = viewer.getBoundingClientRect();
    page.classList.toggle('filled', on);
    document.documentElement.classList.toggle('window-filled', on);
    stageEl.tabIndex = on ? 0 : -1;
    showNet();
    // the frame opens out to the edges of the window
    if (grow)
      viewer.animate(
        [
          {
            clipPath: `inset(${Math.max(0, r.top)}px ${Math.max(0, innerWidth - r.right)}px ${Math.max(0, innerHeight - r.bottom)}px ${Math.max(0, r.left)}px round 14px)`,
          },
          { clipPath: 'inset(0px 0px 0px 0px round 0px)' },
        ],
        { duration: 460, easing: 'cubic-bezier(.16,1,.3,1)' },
      );
  }
  // the opponent's network, over the ring while it is ticked and back on the page otherwise
  function showNet() {
    const over = filled() && $<HTMLInputElement>('.js-net').checked,
      brains = $('.brains');
    brains.classList.toggle('over', over);
    (over ? viewer : $('.brains-home')).append(brains);
  }
  const live = new LiveView(stageEl, $<HTMLCanvasElement>('.stage-canvas')),
    stick = new Stick(),
    sound = new ArenaSound();
  live.drag = false;
  live.chase = slot;
  let bout: Bout | null = null,
    state: 'loading' | 'failed' | 'ready' | 'count' | 'on' | 'over' = 'loading',
    mine: number[] = [], // this match's inputs, one per decision
    panels: ReturnType<typeof brainPanels> | null = null,
    first: Bout | null = null, // the same start one step on: what the network sees before anyone has moved
    speed = params.get('half') === '1' ? 0.5 : 1,
    pace = speed, // the speed this match was driven at
    chase = true,
    ready = 0, // countdown, seconds left
    recorded: { time: string; end: 'lost' | 'won' | 'both' | 'bell' } | null = null, // how the taken-over match really ended
    queued = go, // start as soon as the match is ready
    seen = true, // the ring is on screen
    raf = 0,
    last = 0,
    acc = 0,
    alive = true,
    build = 0,
    counted: { which: 0 | 1 | 2; sent: Promise<Record3 | null> } | null = null; // this match, on its way to everyone's record

  // how the match being taken over went without the visitor
  const ended = () => {
    const { time, end } = recorded!,
      who = nameOf(as!);
    return end === 'lost'
      ? `In the recording ${who} was out at ${time} s.`
      : end === 'won'
        ? `In the recording ${who} won at ${time} s.`
        : end === 'both'
          ? `In the recording both robots went out together at ${time} s.`
          : 'In the recording it was a draw at the bell.';
  };
  const words = () => {
    const h = $('h1'),
      p = $('.js-lede'),
      sorry = gone
        ? 'That link names a robot that is not here, so here is a fresh match instead. '
        : (params.has('r') || params.has('end')) && mode !== 'replay'
          ? 'That replay link is incomplete or out of date, so here is a fresh match instead. '
          : '';
    if (mode === 'replay') {
      h.textContent = 'Watch this attempt';
      p.textContent = `A visitor drove this match against ${nameOf(vs)}. Your browser is running the match again from the inputs they recorded.`;
    } else if (mode === 'takeover') {
      h.textContent = 'Could you have saved it?';
      p.innerHTML = esc(
        `${sorry}You take over from ${nameOf(as!)}, ${(from / RULES.hz).toFixed(1)} seconds into a recorded match against ${nameOf(vs)}.${recorded ? ` ${ended()}` : ''} `,
      ).concat('<a class="link" href="#/drive">Choose an opponent instead</a>');
    } else {
      h.textContent = 'Now you drive.';
      p.textContent = `${sorry}You get the same robot, motors and ring as the networks. Pick an opponent, then ${touch ? 'tap' : 'click'} the ring to start.`;
    }
    $('.keys').hidden = mode === 'replay';
    $('.starters').hidden = mode !== 'free';
    page.classList.toggle('still', mode !== 'takeover' && slot === 0); // the picture shown while loading
    page.classList.toggle('midway', mode === 'takeover');
    const sides = [
      [mode === 'replay' ? 'A visitor' : 'You', YOU],
      [nameOf(vs), colorOf(vs)],
    ].map(([n, c]) => `<span class="chip"><i style="background:${esc(c)}"></i>${esc(n)}</span>`);
    $('.hud-sides').innerHTML = (slot ? sides.reverse() : sides).join('<span class="vs">vs</span>');
    drawPlay();
  };
  // the button in the middle of the ring. the whole ring can be clicked too
  const drawPlay = () => {
    const press = touch ? 'Tap' : 'Click',
      label =
        state === 'failed'
          ? 'Try again'
          : mode === 'replay'
            ? 'Play'
            : `${press} to ${mode === 'takeover' ? 'take over' : 'drive'}`;
    $('.drive-play').innerHTML =
      `<button type="button" class="btn primary" data-do="go"><svg viewBox="0 0 12 14" width="14" height="16" aria-hidden="true"><path d="M1 1.2v11.6L11 7z"/></svg>${label}</button>${
        mode === 'replay'
          ? '<button type="button" class="btn" data-do="mine">Try it yourself</button>'
          : touch || mode === 'takeover'
            ? ''
            : '<span class="turn-key">or press <kbd>W</kbd></span>'
      }`;
  };
  let centred = '';
  const drawField = () =>
    app.querySelectorAll<HTMLButtonElement>('.rung').forEach((b) => {
      const id = b.dataset.id!,
        on = id === vs && mode === 'free';
      b.classList.toggle('on', on);
      b.classList.toggle('beaten', beaten(id));
      b.setAttribute('aria-pressed', String(on));
      b.setAttribute(
        'aria-label',
        `${nameOf(id)}, finished ${nth(order.indexOf(id) + 1)}${beaten(id) ? ', beaten' : ''}`,
      );
      if (on && vs !== centred) {
        const row = b.parentElement!;
        row.scrollTo({
          left: b.offsetLeft - (row.clientWidth - b.offsetWidth) / 2,
          behavior: centred && !reduced() ? 'smooth' : 'instant',
        } as ScrollToOptions);
        centred = vs;
      }
    });
  // the visitor as one more row of the leaderboard
  const drawYou = () => {
    const t = Object.values(tally).reduce(
        (s, x) => [s[0] + x[0], s[1] + x[1], s[2] + x[2]],
        [0, 0, 0],
      ),
      n = t[0] + t[1] + t[2],
      el = $('.you');
    if (!n) {
      el.innerHTML = '';
      return;
    }
    const p = (t[0] + t[1] / 2) / n,
      [lo, hi] = wilson(p, n),
      above = data.standings.filter((s) => s.pointsPct > p * 100).length;
    el.innerHTML = `<h2>You, as an entrant</h2><p>${n} ${n === 1 ? 'match' : 'matches'} at full speed: ${t[0]} won, ${t[1]} drawn, ${t[2]} lost. That is <b>${(p * 100).toFixed(1)}%</b> of the points, which would sit ${above === 0 ? 'at the top of' : above === data.standings.length ? 'below everyone in' : `just below ${esc(nameOf(data.standings[above - 1].id))} in`} the table.</p>
      <div class="you-axis" role="img" aria-label="Your share of points is ${(p * 100).toFixed(1)}%, with a rough 95% range from ${(lo * 100).toFixed(0)}% to ${(hi * 100).toFixed(0)}%"><span class="you-range" style="left:${lo * 100}%;right:${100 - hi * 100}%"></span>${data.standings.map((s) => `<i style="left:${s.pointsPct}%;background:${esc(colorOf(s.id))}" title="${esc(nameOf(s.id))} ${s.pointsPct.toFixed(1)}%"></i>`).join('')}<b style="left:${p * 100}%"></b><small style="left:0">0%</small><small style="left:50%">50%</small><small style="left:100%">100%</small></div>
      <p class="fine">The band is a rough 95% range. After ${n === 1 ? 'one match' : `${n} matches`} it is ${hi - lo > 0.5 ? 'enormous' : 'still wide'}, which is why every network here played ${data.standings[0].played.toLocaleString('en-US')}. Half-speed matches are practice and do not count. Your own record is kept in this browser only. <button type="button" class="link js-clear">Clear it</button></p>`;
    el.querySelector('.js-clear')!.addEventListener('click', () => {
      tally = {};
      saveTally(tally);
      drawField();
      drawYou();
    });
  };
  // everyone's record against the chosen robot
  const gauge = new Shove();
  $('.everyone').append(gauge.el);
  const drawEveryone = () => {
    const el = $('.everyone'),
      r = everyone?.get(vs) ?? [0, 0, 0],
      n = matchesIn(r),
      name = nameOf(vs);
    el.hidden = !everyone || mode !== 'free' || !data.byId.has(vs);
    if (el.hidden) return;
    gauge.rival(name, colorOf(vs));
    gauge.show(r);
    $('.everyone h2').textContent = `Everyone against ${name}`;
    $('.everyone p').innerHTML = n
      ? `People have taken <b>${shares(peopleShare(r), peopleShare(r))[0]}</b> of the points, over ${n.toLocaleString('en-US')} ${n === 1 ? 'match' : 'matches'} driven here at full speed. A draw is half a point each.`
      : `Nobody has finished a match against ${esc(name)} yet. Yours would be the first on the record.`;
  };
  const setGo = () =>
    ($('.js-go').textContent =
      state === 'on' || state === 'count'
        ? 'Start over'
        : state === 'over'
          ? 'Again'
          : state === 'failed'
            ? 'Try again'
            : 'Start');
  const setSpeed = (v: number) => {
    speed = v;
    app.querySelectorAll<HTMLButtonElement>('[data-speed]').forEach((b) => {
      b.classList.toggle('on', +b.dataset.speed! === v);
      b.setAttribute('aria-pressed', String(+b.dataset.speed! === v));
    });
  };

  // the seat: the visitor's inputs, or a recorded attempt's
  function seat(): Side {
    const at = (tick: number) => Math.floor((tick - from) / STEP);
    return {
      name: mode === 'replay' ? 'A visitor' : 'You',
      color: YOU,
      from,
      drive: (tick) => {
        if (mode === 'replay') return wheelsOf(log![at(tick)] ?? atRest);
        if (alone) return wheelsOf(stick.next());
        return wheelsOf((mine[at(tick)] ??= stick.next()));
      },
    };
  }
  // how a match ended, in short. a replay link carries it, so a link that was cut off or that
  // needs a network we no longer have is noticed instead of showing a different match
  const ending = (b: Bout) => `${b.sim.tick}-${b.sim.winner ?? 'd'}`;
  // true once this match is ready; false if it failed or something else was picked meanwhile
  async function setup(): Promise<boolean> {
    const id = ++build;
    state = 'loading';
    page.classList.remove('failed');
    sound.hush();
    if ($('.stage-loading').classList.contains('error')) {
      $('.stage-loading').innerHTML = '<span>Loading the ring</span>';
      $('.stage-loading').classList.remove('error');
    }
    card.hidden = true;
    count.hidden = true;
    words();
    drawField();
    drawEveryone();
    setGo();
    try {
      const [rival, taken] = await Promise.all([
        loadSide(data, vs),
        as ? loadSide(data, as) : null,
        live.ready(),
      ]);
      if (id !== build || !alive) return false;
      if (taken && !recorded) {
        // how the recorded match ended, for comparison
        const seats: [Side, Side] = slot === 0 ? [taken, rival] : [rival, taken],
          real = new Bout(seats, seed);
        real.seek(1e9);
        const w = real.sim.winner;
        recorded = {
          time: secs(real.time),
          end:
            w === null
              ? real.sim.reason === 'Time limit'
                ? 'bell'
                : 'both'
              : w === slot
                ? 'won'
                : 'lost',
        };
        // a link that starts after the end starts shortly before it instead
        if (from > real.sim.tick - 30)
          from = Math.max(0, Math.floor((real.sim.tick - 150) / STEP) * STEP);
        words();
      }
      const match = () => {
        const me = { ...seat(), net: taken?.net, script: taken?.script };
        return new Bout(slot === 0 ? [me, rival] : [rival, me], seed);
      };
      if (mode === 'replay') {
        const whole = match();
        whole.seek(1e9);
        if (ending(whole) !== params.get('end')) {
          mode = as ? 'takeover' : 'free';
          words();
          drawField();
        }
      }
      mine = [];
      bout = match();
      if (alone) clearRing(bout);
      if (from) bout.seek(from);
      live.setBots(bout.sides.map((s) => s.color));
      live.chase = chase ? slot : null;
      live.reset();
      stick.release();
      const still: Side = { name: '', color: '', drive: () => wheelsOf(atRest) };
      first = new Bout(slot === 0 ? [still, rival] : [rival, still], seed);
      first.seek(1);
      panels = brainPanels($('.brains'), [rival]);
      await live.whole();
      if (id !== build || !alive) return false;
      $('.stage-loading').classList.add('done');
      state = 'ready';
      setGo();
      link();
      if (queued) begin();
      return true;
    } catch (err) {
      if (id !== build || !alive) return false;
      state = 'failed';
      page.classList.add('failed');
      queued = false;
      setGo();
      drawPlay();
      $('.stage-loading').textContent = failed('Could not load this match.', err);
      $('.stage-loading').classList.add('error');
      $('.stage-loading').classList.remove('done');
      return false;
    }
  }
  const address = (withLog = false) => {
    const q = new URLSearchParams({ vs });
    if (tuning) q.set('tune', '1');
    if (as) q.set('as', as);
    if (as || withLog) {
      q.set('seed', String(seed));
      q.set('side', String(slot));
    }
    if (from) q.set('from', String(from));
    if (withLog) {
      if (pace !== 1) q.set('half', '1');
      q.set('end', ending(bout!));
      q.set('r', packLog(mode === 'replay' ? log! : mine)); // last, so a shortened link loses this
    }
    return `#/drive?${q}`;
  };
  const link = () => {
    if (mode !== 'replay') keepInAddress(address());
  };

  // the card over the ring after a match
  function showCard() {
    const b = bout!,
      won = b.sim.winner === slot,
      draw = b.sim.winner === null,
      t = secs(b.time),
      [harder, easier] = near();
    const who = mode === 'replay' ? 'They' : 'You';
    const head = won
        ? `${who} won in ${t} s`
        : draw
          ? b.sim.reason === 'Time limit'
            ? 'A draw at the bell'
            : 'Both out together: a draw'
          : `Out after ${t} s`,
      line =
        mode === 'takeover' && recorded
          ? recorded.end === 'lost'
            ? won
              ? `${esc(nameOf(as!))} lost this match at ${recorded.time} s. You turned it round.`
              : draw
                ? `${esc(nameOf(as!))} lost this match at ${recorded.time} s. You saved the draw.`
                : `${esc(nameOf(as!))} lasted until ${recorded.time} s from the same spot.`
            : esc(ended())
          : won
            ? mode === 'free' && harder
              ? `Next up the table is ${esc(nameOf(harder))}.`
              : vs === order[0] && mode === 'free'
                ? 'You just beat the network that finished first.'
                : ''
            : draw
              ? 'That is half a point each. Two thirds of the matches between the networks end this way.'
              : `${esc(nameOf(vs))} ${b.sim.reason === 'Last bot standing' ? `stayed in the ring and ${mode === 'replay' ? 'they' : 'you'} did not` : 'held on'}.`;
    card.innerHTML = `<h2>${head}</h2>${line ? `<p>${line}</p>` : ''}<div class="cta">${
      mode === 'replay'
        ? '<button type="button" class="btn primary" data-do="mine">Try it yourself</button><button type="button" class="btn" data-do="go">Watch again</button>'
        : `${won && harder ? '<button type="button" class="btn primary" data-do="harder">Next opponent</button><button type="button" class="btn" data-do="go">Again</button>' : `<button type="button" class="btn primary" data-do="go">Try again</button>${!won && easier ? '<button type="button" class="btn" data-do="easier">An easier one</button>' : ''}`}<button type="button" class="btn" data-do="share">Copy a replay link</button>`
    }</div>`;
    const added = counted && everyone ? addToAll(b, counted) : null;
    if (added) card.querySelector('.cta')!.before(added);
    card.hidden = false;
    $('.js-said').textContent = [...card.querySelectorAll('h2, p')]
      .map((x) => x.textContent)
      .join('. ');
    // unless the visitor has moved on to something else
    const at = document.activeElement;
    if (!at || at === document.body || stageEl.contains(at))
      card.querySelector<HTMLElement>('button')?.focus({ preventScroll: true });
  }
  // everyone's record on the card: as it was, and then with this match in it
  function addToAll(b: Bout, { which, sent }: NonNullable<typeof counted>) {
    const box = document.createElement('div'),
      name = nameOf(vs),
      gauge = new Shove(),
      minus = (r: Record3) => r.map((x, i) => x - +(i === which)) as Record3;
    box.className = 'card-all';
    box.style.setProperty('--bot', colorOf(vs));
    box.innerHTML = `<p class="card-all-h">Everyone against ${esc(name)}</p><p class="card-all-say"></p>`;
    box.firstElementChild!.after(gauge.el);
    gauge.rival(name, colorOf(vs));
    gauge.show(before);
    const say = box.lastElementChild!;
    Promise.all([sent, new Promise((r) => setTimeout(r, 1150))]).then(([now]) => {
      if (!alive || bout !== b || !box.isConnected) return;
      if (!now) {
        say.textContent = 'This match could not be added just now.';
        return;
      }
      const was = minus(now),
        [from, to] = shares(peopleShare(was), peopleShare(now)),
        yours = ['Your win', 'Your draw', 'That loss'][which];
      gauge.add(now, which);
      say.innerHTML = !matchesIn(was)
        ? 'The first match on the record.'
        : from !== to
          ? `${yours} took people from ${from} to <b>${to}<svg viewBox="0 0 10 9" aria-hidden="true"${peopleShare(now) < peopleShare(was) ? ' class="down"' : ''}><path d="M5 0l5 9H0z"/></svg></b> of the points.`
          : `People are ${which === 2 && !now[0] && !now[1] ? 'still ' : ''}on <b>${to}</b> of the points.${matchesIn(now) > 2000 ? ' One match barely moves it now.' : ''}`;
      $('.js-said').textContent += ` ${say.textContent}`;
    });
    return box;
  }
  // the opponents one place up and one place down
  const near = (): (string | undefined)[] => {
    const i = mode === 'free' ? order.indexOf(vs) : -1;
    return i < 0 ? [] : [order[i - 1], order[i + 1]];
  };
  // fill the window, and count down once the match is ready
  function start() {
    if (!filled()) fill(true);
    queued = true;
    if (state === 'loading') return;
    if (state === 'ready') begin();
    else {
      if (mode === 'free') seed = newSeed();
      setup();
    }
  }
  // back to the page. a match that is still running is dropped and does not count
  function leave() {
    fill(false);
    queued = false;
    letGo();
    knob.hidden = true;
    if (state !== 'loading' && state !== 'ready') {
      if (mode === 'free') seed = newSeed();
      setup();
    }
    app.querySelector<HTMLElement>('.drive-play .btn')?.focus({ preventScroll: true });
  }
  // driving alone: the opponent is taken out of the ring
  function clearRing(b: Bout) {
    Object.assign(b.sim.bots[1 - slot], { alive: false, x: 200, y: 200 });
    sound.gone(1 - slot);
  }
  // one tick with nobody to beat: no winner, no shrinking ring, and a fall puts you back
  function practise(b: Bout, home: object) {
    b.seek(b.sim.tick + 1);
    const me = b.sim.bots[slot];
    if (!me.alive) {
      Object.assign(me, home, { action: [0, 0] });
      live.reset();
    }
    b.sim.done = false;
    b.sim.winner = null;
    b.sim.reason = '';
    if (b.sim.tick >= 25 * RULES.hz) b.sim.tick -= 25 * RULES.hz;
  }
  let home: object = {},
    before: Record3 = [0, 0, 0]; // everyone's record without this match
  function begin() {
    if (alone) home = { ...bout!.sim.bots[slot] };
    counted = null;
    if (mode !== 'replay' && !tuning) countEvent('drive/started');
    queued = false;
    card.hidden = true;
    state = 'count';
    pace = speed;
    $('.js-said').textContent = '';
    ready = mode === 'replay' ? 0.4 : 2.4;
    acc = 0;
    setGo();
    stageEl.focus({ preventScroll: true });
  }
  function over() {
    const b = bout!;
    state = 'over';
    sound.update(b.sim, 0);
    sound.end(b.sim.winner === slot ? 'won' : b.sim.winner === null ? 'draw' : 'lost');
    knob.hidden = true;
    setGo();
    if (mode === 'free' && pace === 1 && !tuning && data.byId.has(vs)) {
      const r = (tally[vs] ??= [0, 0, 0]);
      const which = b.sim.winner === slot ? 0 : b.sim.winner === null ? 1 : 2;
      r[which]++;
      saveTally(tally);
      drawField();
      drawYou();
      before = everyone?.get(vs) ?? [0, 0, 0];
      if (connected)
        counted = {
          which,
          sent: recordDrive({
            bot: vs,
            net: data.byId.get(vs)!.sha256.slice(0, 8),
            controls: CONTROLS,
            seed,
            side: slot,
            result: (['win', 'draw', 'loss'] as const)[which],
            ticks: b.sim.tick,
            log: packLog(mine),
          }),
        };
      counted?.sent.then(() => alive && drawEveryone());
    }
    setTimeout(() => {
      if (alive && state === 'over' && bout === b) showCard();
    }, 650);
  }
  async function share(button: HTMLButtonElement) {
    const url = `${location.origin}${location.pathname}${address(true)}`;
    const b = bout!,
      text = `I drove a sumo robot against ${nameOf(vs)}: ${b.sim.winner === slot ? `won in ${secs(b.time)} s` : b.sim.winner === null ? 'a draw' : `out after ${secs(b.time)} s`}.`;
    try {
      if (touch && navigator.share) {
        await navigator.share({ text, url });
        return;
      }
      await navigator.clipboard.writeText(url);
      button.textContent = 'Link copied';
    } catch (err) {
      if ((err as Error).name === 'AbortError') return; // closed the share sheet
      const box = document.createElement('input');
      box.className = 'share-url';
      box.readOnly = true;
      box.value = url;
      box.setAttribute('aria-label', 'Link to this match');
      button.replaceWith(box);
      box.select();
    }
  }
  viewer.addEventListener('click', (e) => {
    const b = (e.target as HTMLElement).closest<HTMLButtonElement>('button[data-do]');
    if (!b) {
      if (!filled() && stageEl.contains(e.target as Node)) start(); // anywhere on the ring
      return;
    }
    const what = b.dataset.do;
    if (what === 'go') start();
    else if (what === 'share') share(b);
    else if (what === 'harder' || what === 'easier') {
      vs = near()[what === 'harder' ? 0 : 1]!;
      start();
    } else if (what === 'mine') {
      const q = new URLSearchParams({ vs });
      if (as)
        for (const [k, v] of Object.entries({ as, seed, side: slot, from })) q.set(k, String(v));
      else q.set('go', '1');
      location.hash = `#/drive?${q}`;
    }
  });
  $('.js-go').addEventListener('click', start);
  $('.drive-back').addEventListener('click', leave);
  $('.js-net').addEventListener('change', () => {
    showNet();
    if (driving()) stageEl.focus({ preventScroll: true });
  });
  app.querySelectorAll<HTMLButtonElement>('.rung').forEach((b) =>
    b.addEventListener('click', () => {
      if (b.dataset.id === vs) return;
      vs = b.dataset.id!;
      seed = newSeed();
      setup();
    }),
  );
  app.querySelectorAll<HTMLButtonElement>('[data-speed]').forEach((b) =>
    b.addEventListener('click', () => {
      if (+b.dataset.speed! === speed) return;
      setSpeed(+b.dataset.speed!);
      if (driving()) start(); // no changing speed halfway through: a new match instead
    }),
  );
  app.querySelectorAll<HTMLButtonElement>('[data-cam]').forEach((b) =>
    b.addEventListener('click', () => {
      chase = b.dataset.cam === 'chase';
      live.chase = chase ? slot : null;
      app.querySelectorAll<HTMLButtonElement>('[data-cam]').forEach((x) => {
        x.classList.toggle('on', x === b);
        x.setAttribute('aria-pressed', String(x === b));
      });
      stageEl.focus({ preventScroll: true });
    }),
  );
  $<HTMLInputElement>('.js-sound').addEventListener('change', (e) => {
    sound.set((e.target as HTMLInputElement).checked);
    if (driving()) stageEl.focus({ preventScroll: true });
  });

  // keys: only taken over while a match is running, so the page scrolls normally otherwise
  const driving = () => mode !== 'replay' && (state === 'on' || state === 'count');
  const pressed = new Set<string>(); // driving keys still physically down
  const onKey = (e: KeyboardEvent) => {
    if (e.type === 'keyup') {
      pressed.delete(e.code);
      stick.key(e, false);
      return;
    }
    const typing = (e.target as HTMLElement).closest?.(
      'input:not([type=checkbox]), select, textarea, dialog',
    );
    if (e.code === 'Escape' && filled()) return leave();
    if (typing) return;
    const plain = !e.repeat && !e.metaKey && !e.ctrlKey && !e.altKey;
    if (
      e.code === 'KeyW' &&
      plain &&
      (!filled() || state === 'failed') &&
      seen &&
      mode !== 'replay'
    ) {
      e.preventDefault();
      start();
      stick.key(e, true); // held down, it drives forward from the start
      pressed.add(e.code);
      return;
    }
    if (driving()) {
      if (stick.key(e, true)) {
        pressed.add(e.code);
        e.preventDefault();
      } else if (e.code === 'Space' && document.activeElement === stageEl) e.preventDefault(); // would scroll the page
    } else if (pressed.has(e.code))
      e.preventDefault(); // still held from the match that just ended: do not scroll
    else if (e.code === 'Enter' && document.activeElement === stageEl) start();
  };
  addEventListener('keydown', onKey);
  addEventListener('keyup', onKey);
  const letGo = () => {
    stick.release();
    pressed.clear();
  };
  addEventListener('blur', letGo);
  // no need to draw the ring once the page is scrolled past it
  const view = new IntersectionObserver(([en]) => (seen = en.intersectionRatio > 0.15), {
    threshold: [0, 0.15, 0.3],
  });
  view.observe(stageEl);
  // thumb: the stick appears where the finger lands
  let origin: { x: number; y: number; id: number } | null = null;
  const REACH = 52;
  const onDown = (e: PointerEvent) => {
    if (!driving() || origin || (e.target as HTMLElement).closest('button')) return;
    if (e.pointerType === 'mouse') return;
    e.preventDefault();
    const r = stageEl.getBoundingClientRect();
    origin = { x: e.clientX, y: e.clientY, id: e.pointerId };
    stageEl.setPointerCapture(e.pointerId);
    knob.style.left = `${e.clientX - r.left}px`;
    knob.style.top = `${e.clientY - r.top}px`;
    knob.hidden = false;
    stick.thumb = { x: 0, y: 0 };
  };
  const onMove = (e: PointerEvent) => {
    if (!origin || e.pointerId !== origin.id) return;
    const dx = e.clientX - origin.x,
      dy = e.clientY - origin.y,
      k = Math.min(1, REACH / Math.max(1, Math.hypot(dx, dy)));
    stick.thumb = { x: (dx * k) / REACH, y: (-dy * k) / REACH };
    knob.querySelector('i')!.style.transform = `translate(${dx * k}px, ${dy * k}px)`;
  };
  const onUp = (e: PointerEvent) => {
    if (!origin || e.pointerId !== origin.id) return;
    origin = null;
    stick.thumb = null;
    knob.hidden = true;
    knob.querySelector('i')!.style.transform = '';
  };
  stageEl.addEventListener('pointerdown', onDown);
  stageEl.addEventListener('pointermove', onMove);
  stageEl.addEventListener('pointerup', onUp);
  stageEl.addEventListener('pointercancel', onUp);
  stageEl.addEventListener('contextmenu', (e) => driving() && e.preventDefault());

  function frame(now: number) {
    raf = requestAnimationFrame(frame);
    stageEl.classList.toggle('live', driving());
    const dt = live.held ? 0 : Math.min(0.05, (now - last) / 1000 || 0);
    last = now;
    const b = bout;
    if (!b) return;
    // the panel shows the network's side only
    const { sides, traces } = b.sim.tick ? b : first!;
    panels?.update({ sides: [sides[1 - slot]], traces: [traces[1 - slot]] }, dt);
    if (!seen && !filled()) return;
    if (state === 'count') {
      ready -= dt;
      const n = Math.ceil(ready / 0.8);
      count.hidden = n <= 0 || mode === 'replay';
      if (!count.hidden && count.textContent !== String(n)) {
        count.innerHTML = `<b>${n}</b>`;
        sound.count();
      }
      if (ready <= 0) {
        state = 'on';
        sound.start();
        count.hidden = true;
      }
    } else if (state === 'on') {
      // by hand rather than bout.advance, so inputs are read at the right moment
      acc += dt * RULES.hz * speed;
      while (acc >= 1 && !b.done) {
        if (alone) practise(b, home);
        else b.seek(b.sim.tick + 1);
        acc--;
      }
      sound.update(b.sim, 1, chase ? slot : null);
      if (b.done) over();
    }
    live.frame(
      b.sim,
      state === 'on' || state === 'over' ? dt * (state === 'on' ? speed : 1) : 0,
      false,
    );
    put($('.clock'), `${secs(b.time)} s`);
    put($('.ring'), ringText(b.sim.radius));
  }
  if (tuning)
    tunePanel(viewer, $('.net-check'), {
      alone(on) {
        alone = on;
        seed = newSeed();
        setup();
      },
      done: () => driving() && stageEl.focus({ preventScroll: true }),
    });
  setSpeed(speed);
  drawYou();
  readRecord().then((r) => {
    if (!alive) return;
    everyone = r;
    drawEveryone();
  });
  holdRoom($('.brains'), [data.byId.get(vs)?.shape ?? '']);
  fill(go);
  setup();
  raf = requestAnimationFrame(frame);
  return () => {
    alive = false;
    cancelAnimationFrame(raf);
    removeEventListener('keydown', onKey);
    removeEventListener('keyup', onKey);
    removeEventListener('blur', letGo);
    view.disconnect();
    document.documentElement.classList.remove('window-filled');
    Object.assign(TUNE, NORMAL); // nothing of the test panel stays
    sound.dispose();
    live.dispose();
  };
}
