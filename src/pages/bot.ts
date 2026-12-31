import {
  type Data,
  esc,
  fmtMinutes,
  kindLabel,
  PRACTICE_BOTS,
  PRACTICE_NOTES,
  loadBot,
  secs,
} from '../data';
import {
  type Cleanup,
  chip,
  wdl,
  tint,
  TAGS,
  netGlyph,
  widestLayer,
  revealOnView,
  failed,
} from '../ui/shared';
import { createViewer } from '../replay/viewer';
import { decisionMap } from '../ui/decision-map';

export function botPage(app: HTMLElement, data: Data, id: string): Cleanup {
  const e = data.byId.get(id),
    s = data.standings.find((x) => x.id === id),
    p = data.practice.find((x) => x.id === id);
  if (!e || !s) {
    app.innerHTML = `<div class="page"><h1>Bot not found</h1><p class="lede">There is no entrant called "${esc(id)}". <a class="link" href="#/bots">See all bots</a></p></div>`;
    return () => {};
  }
  const replays = data.replays.filter((r) => r.bot === id);
  // coming back to this page shows the replay that was picked before
  const first = Math.min(history.state?.pick ?? 0, Math.max(0, replays.length - 1));
  const label = (tag: string) =>
    TAGS[tag] ??
    (tag.startsWith('vs-')
      ? `vs ${data.byId.get(tag.slice(3))?.name ?? tag.slice(3)}`
      : tag.startsWith('practice-')
        ? `Practice: ${tag.slice(9)}`
        : tag);
  const outcome = (r: { a: string; winner: string | null; time: number }) => {
    const me = r.a === id ? 'a' : 'b';
    return r.winner === null
      ? `Draw after ${r.time.toFixed(0)} s`
      : r.winner === me
        ? `Won in ${secs(r.time)} s`
        : `Lost in ${secs(r.time)} s`;
  };
  app.innerHTML = `<div class="page bot" style="--bot:${esc(e.color)}">
    <a class="link back" href="#/bots">All bots</a>
    <header class="bot-head"><p class="tag">${kindLabel(e)}</p><h1>${esc(e.name)}</h1><p class="lede">${esc(e.tagline)}</p><p class="cta"><a class="btn primary" href="#/drive?vs=${encodeURIComponent(e.id)}&go=1">Drive against it</a></p><div class="bot-shape rv">${netGlyph(e.shape, widestLayer(data), 76, 190)}</div></header>
    <dl class="stats"><div><dt>Rank</dt><dd>${s.rank}<small> of ${data.standings.length}</small></dd></div><div><dt>Share of points</dt><dd>${s.pointsPct.toFixed(1)}%</dd></div><div><dt>Wins, draws, losses</dt><dd class="wdl">${wdl(s.wins, s.draws, s.losses)}</dd></div><div><dt>Average win</dt><dd>${s.avgWinTime ? s.avgWinTime.toFixed(1) + ' s' : 'none'}</dd></div></dl>
    <h2>Replays</h2><p class="lede">Pick a match. Some play as recorded video; the others run live in your browser, where you can drag the ring to turn it. The panels underneath show each network firing as the match plays.</p>
    <div class="replay-picker" role="group" aria-label="Replays">${replays.map((r, i) => `<button type="button" class="pick${i === first ? ' on' : ''}" data-i="${i}" aria-pressed="${i === first}"><strong>${esc(label(r.tag))}</strong><span>${esc(r.caption || outcome(r))}</span></button>`).join('') || '<p class="empty">No replays for this bot yet.</p>'}</div>
    <div id="viewer"></div>
    <section class="map-sec"><h2>What it would do from anywhere</h2><p class="lede">Drag the opponent around the ring. Each line is where this network drives in the next second if it starts from that spot.</p><div id="map"></div></section>
    <div class="two">
      <section><h2>How it was built</h2><p>${esc(e.method)}</p>
        <dl class="facts"><div><dt>Built by</dt><dd>${esc(e.builder)}</dd></div><div><dt>Network</dt><dd>${esc(e.shape)} (${e.parameters.toLocaleString('en-US')} weights and biases)</dd></div><div><dt>Inputs</dt><dd>${e.usesMemory ? '15 sensors plus 21 short-memory features' : 'The 15 sensors, no memory'}</dd></div><div><dt>Training time</dt><dd>${fmtMinutes(e)}</dd></div></dl>
        <p class="fine">${esc(e.notes)}</p>
        <h2>Training method</h2>${e.explain && e.explain !== e.method ? `<p>${esc(e.explain)}</p>` : ''}<dl class="facts">${e.details.map((d) => `<div><dt>${esc(d.label)}</dt><dd>${esc(d.value)}</dd></div>`).join('')}</dl>
        ${e.kind === 'agent' ? '<p class="fine">Written from the agent\'s own summary of its work, so it uses the field\'s technical terms.</p>' : ''}
        <p class="fine"><a class="link" href="#/arena?a=${encodeURIComponent(e.id)}">Set up a match in the test arena</a> or <a class="link" href="./${esc(e.botFile)}" download>download the network file</a>.</p></section>
      <section><h2>Against the practice bots</h2><p class="fine">200 matches against each, from other starting positions than the baselines on the leaderboard.</p><div class="prac-tiles">${PRACTICE_BOTS.map(
        (b) => {
          const v = p?.vs[b];
          return `<a class="tile" href="#/matches?a=${esc(id)}&b=${b}"><strong>${b}</strong><span>${esc(PRACTICE_NOTES[b])}</span><b>${v ? wdl(v.wins, v.draws, v.losses) : 'no data'}</b></a>`;
        },
      ).join('')}</div>
        <h2>Head to head</h2><ul class="h2h">${data.standings
          .filter((o) => o.id !== id)
          .map((o) => {
            const v = s.vs[o.id],
              oe = data.byId.get(o.id)!;
            return `<li><a href="#/matches?a=${esc(id)}&b=${esc(o.id)}" style="background:${tint(v[0], v[2], v[0] + v[1] + v[2])}">${chip(oe)}<b>${wdl(v[0], v[1], v[2])}</b></a></li>`;
          })
          .join('')}</ul></section>
    </div>
    <nav class="bot-turn" aria-label="Other bots">${[-1, 1]
      .map((d) => {
        const o = data.standings[data.standings.indexOf(s) + d];
        return o
          ? `<a class="${d < 0 ? 'prev' : 'next'}" href="#/bot/${esc(o.id)}"><span>${d < 0 ? 'One place up' : 'One place down'}</span><b>${o.rank}. ${esc(o.name)}</b></a>`
          : '';
      })
      .join('')}</nav></div>`;
  const viewer = createViewer(app.querySelector('#viewer')!, data),
    stopReveal = revealOnView(app, '.bot-shape');
  const show = (i: number) => {
    const r = replays[i];
    if (r) viewer.load({ a: r.a, b: r.b, seed: r.seed, aSlot: r.aSlot });
  };
  app.querySelectorAll<HTMLButtonElement>('.pick').forEach((b) =>
    b.addEventListener('click', () => {
      app.querySelectorAll('.pick').forEach((x) => {
        x.classList.toggle('on', x === b);
        x.setAttribute('aria-pressed', String(x === b));
      });
      show(+b.dataset.i!);
      history.replaceState({ ...history.state, pick: +b.dataset.i! }, '');
    }),
  );
  // the picked one stays in sight in the row
  const row = app.querySelector<HTMLElement>('.replay-picker')!,
    on = row.querySelector<HTMLElement>('.pick.on');
  if (first && on) row.scrollLeft = on.offsetLeft - (row.clientWidth - on.offsetWidth) / 2;
  if (replays.length) show(first);
  else viewer.load({ a: id, b: 'Charger', seed: data.seeds.practice[0], aSlot: 0 });
  let map: Cleanup | null = null,
    gone = false;
  const mapBox = app.querySelector<HTMLElement>('#map')!;
  const showMap = () => {
    mapBox.textContent = '';
    loadBot(e).then(
      (net) => {
        if (!gone) map = decisionMap(mapBox, net, e.name);
      },
      (err) => {
        if (gone) return;
        mapBox.innerHTML = `<p class="fine">${esc(failed('Could not load this network.', err))} <button type="button" class="link">Try again</button></p>`;
        mapBox.querySelector('button')!.addEventListener('click', showMap);
      },
    );
  };
  showMap();
  return () => {
    gone = true;
    map?.();
    stopReveal();
    viewer.destroy();
  };
}
