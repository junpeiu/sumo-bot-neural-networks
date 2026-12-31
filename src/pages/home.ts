// Landing page. The film behind it is in home-film.ts.
import { type Data, type Entrant, esc, kindLabel, maker } from '../data';
import { HERO, CHAPTERS, SENSOR_GROUPS } from '../content';
import { SENSOR_NAMES } from '../replay/sim';
import { PUSH_NOTE } from '../replay/panels';
import { mountFilm } from './home-film';
import { turnMarkup, mountTurn } from './home-turn';
import { netGlyph, widestLayer, shareBar, score, revealOnView, arrow } from '../ui/shared';
import '../styles/roster.css';
// per chapter: whether the film is dimmed behind it
export type Chapter = { dim?: boolean };
export const CHAPTER_VIEW: Chapter[] = [
  {},
  {},
  { dim: true },
  {},
  {},
  {},
  { dim: true },
  { dim: true },
  {},
  {},
];
export function homeMarkup(data: Data) {
  return `
  <section class="chapter hero"><div class="copy enter">
    <h1>${esc(HERO.title)}</h1><p class="lede">${esc(HERO.body)}</p>
    <div class="cta"><a class="btn primary" href="#/leaderboard">See the results</a><a class="btn" href="#/drive">Drive a robot</a></div></div></section>
  <section class="chapter"><div class="copy reveal"><h2>${esc(CHAPTERS.premise.title)}</h2>${CHAPTERS.premise.body.map((p) => `<p>${esc(p)}</p>`).join('')}</div></section>
  <section class="chapter block"><div class="panel reveal"><h2>${esc(CHAPTERS.rules.title)}</h2><p class="lede">${esc(CHAPTERS.rules.body)}</p>
    <div class="rule-tiles">${CHAPTERS.rules.tiles.map((t) => `<div class="rule"><b>${esc(t.value)}</b><strong>${esc(t.label)}</strong><span>${esc(t.note)}</span></div>`).join('')}</div>
    <a class="link" href="#/arena">Run your own matches in the test arena</a></div></section>
  <section class="chapter"><div class="copy wide reveal"><h2>${esc(CHAPTERS.sensors.title)}</h2><p>${esc(CHAPTERS.sensors.body)}</p>
    <div class="sensor-panel" role="group" aria-label="Live sensor readings of the robot that started on the left">${SENSOR_GROUPS.map(
      ([label, from, to]) =>
        `<p class="sensor-group">${esc(label)}</p>` +
        SENSOR_NAMES.slice(from, to)
          .map(
            (n) =>
              `<div class="sensor"><span>${esc(n)}</span><div class="axis"><i></i></div></div>`,
          )
          .join(''),
    ).join('')}</div></div></section>
  <section class="chapter"><div class="copy wide reveal"><h2>${esc(CHAPTERS.brain.title)}</h2><p>${esc(CHAPTERS.brain.body)}</p>
    <div class="brain-live"><canvas class="brain-canvas" id="home-brain" aria-hidden="true"></canvas><p class="push-title">Pushing the wheels right now</p><ol class="push" id="home-push"></ol>${PUSH_NOTE}</div></div></section>
  <section class="chapter"><div class="copy reveal"><h2>${esc(CHAPTERS.shrink.title)}</h2><p>${esc(CHAPTERS.shrink.body)}</p>
    <dl class="readout"><div><dt>Match clock</dt><dd id="ro-time">0.0 s</dd></div><div><dt>Ring width</dt><dd id="ro-ring">10.0 m</dd></div></dl>
    <figure class="shrink"><div class="shrink-band" role="img" aria-label="Ring width over a match: 10 metres until 30 seconds, then narrowing steadily to 3.5 metres at 45 seconds"><svg viewBox="0 0 45 10" preserveAspectRatio="none" aria-hidden="true"><path d="M0 0H30L45 3.25V6.75L30 10H0Z" /></svg><i id="ro-now"></i><b style="left:0">10 m</b><b style="right:0">3.5 m</b></div>
    <div class="shrink-axis" aria-hidden="true"><span style="left:0">0 s</span><span style="left:66.667%">30 s</span><span style="left:100%">45 s</span></div><figcaption>The ring's width from start to bell. The line marks where the match behind this text is now.</figcaption></figure></div></section>
  <section class="chapter block"><div class="panel reveal"><h2>${esc(CHAPTERS.entrants.title)}</h2><p class="lede">${esc(CHAPTERS.entrants.body)}</p><p class="how">${esc(CHAPTERS.entrants.how)}</p>
    ${makersMarkup(data)}
    <a class="go-link" href="#/bots">How each one was built and trained ${arrow}</a></div></section>
  <section class="chapter block"><div class="panel reveal"><h2>${esc(CHAPTERS.result.title)}</h2><p class="lede">${esc(CHAPTERS.result.body)}</p>
    <div class="standings-head" aria-hidden="true"><span></span><span>Entrant</span><span>Share of points <b>50% is an even record</b></span><span class="st-wdl"><span>Won</span><span>Drawn</span><span>Lost</span></span></div>
    <ol class="standings rv">${standingsRows(data)}</ol>
    <p class="fine">${esc(CHAPTERS.resultNote)} <a class="link" href="#/method">Protocol and limitations</a></p>
    <a class="go-link" href="#/leaderboard">Full leaderboard and head-to-head grid ${arrow}</a></div></section>
  ${facingMarkup(data)}
  ${turnMarkup(data)}
  <div class="now-playing" hidden><a title="Open this match"></a><button type="button"><svg viewBox="0 0 16 16" aria-hidden="true"><path class="bars" d="M5 3.5v9M11 3.5v9" /><path class="tri" d="M5 3l8 5-8 5z" /></svg></button></div>`;
}
// the entrants by who made them, each with a small drawing of its network
function makersMarkup(data: Data) {
  const max = widestLayer(data),
    makers = new Map<string, Entrant[]>();
  for (const e of data.entrants) {
    const who = e.kind === 'agent' ? maker(e) : kindLabel(e);
    makers.set(who, [...(makers.get(who) ?? []), e]);
  }
  return `<dl class="makers">${[...makers]
    .map(
      ([who, list]) =>
        `<div class="rv"><dt>${esc(who)}</dt><dd>${list
          .map(
            (e) =>
              `<a class="maker" href="#/bot/${esc(e.id)}" style="--bot:${esc(e.color)}">${netGlyph(e.shape, max, 11, 32)}<span>${esc(e.name)}</span></a>`,
          )
          .join('')}</dd></div>`,
    )
    .join('')}</dl>`;
}
// one bar per network, in finishing order: left of the line for pushes in reverse
function facingMarkup(data: Data) {
  const f = data.facing;
  if (!Object.keys(f).length) return '';
  const rows = data.standings.map((s) => {
    const r = f[s.id],
      back = r?.pushed ? (100 * r.backwards) / r.pushed : 0;
    return `<li style="--back:${(back / 100).toFixed(4)}"><span class="f-name">${s.rank}. ${esc(s.name)}</span><span class="f-bar" aria-hidden="true"><i></i><b></b></span><span class="f-pct">${back > 0 && back < 1 ? '<1' : Math.round(back)}%</span></li>`;
  });
  const pushes = Object.values(f).reduce((n, r) => n + r.pushed, 0);
  return `<section class="chapter"><div class="copy wide reveal"><h2>${esc(CHAPTERS.facing.title)}</h2><p>${esc(CHAPTERS.facing.body)}</p>
    <div class="facing"><p class="facing-head" aria-hidden="true"><span></span><span class="f-ends"><span>in reverse</span><span>head-on</span></span><span></span></p>
    <ol aria-label="Share of winning pushes made in reverse">${rows.join('')}</ol></div>
    <p>${esc(CHAPTERS.facing.after)}</p><p class="fine">The orange share of each network's winning pushes was made in reverse. Counted over all ${pushes.toLocaleString('en-US')} wins that ended in a push.</p></div></section>`;
}
function standingsRows(data: Data) {
  return data.standings
    .map((s, i) => {
      const e = data.byId.get(s.id)!;
      return `<li class="kind-${e.kind}" data-place="${s.rank}" style="--bot:${esc(e.color)};--i:${i}"><a class="st-row" href="#/bot/${esc(e.id)}">
      <span class="st-rank"><span class="sr">Rank </span><b>${s.rank}</b></span><span class="st-name"><i class="dot"></i><strong>${esc(e.name)}</strong>${e.kind === 'agent' ? '' : `<em>${kindLabel(e)}</em>`}</span>
      <span class="st-bar">${shareBar(s.pointsPct)}</span><span class="st-pct">${score(s.pointsPct, i * 45)}<span class="sr"> of points</span></span>
      <span class="st-wdl"><span>${s.wins.toLocaleString('en-US')}<i class="sr"> won</i></span><span>${s.draws.toLocaleString('en-US')}<i class="sr"> drawn</i></span><span>${s.losses.toLocaleString('en-US')}<i class="sr"> lost</i></span></span></a></li>`;
    })
    .join('');
}

export function mountHome(app: HTMLElement, data: Data) {
  const stopFilm = mountFilm(app, data);
  const stopRows = revealOnView(app, '.makers > div, .standings', 55),
    stopTurn = mountTurn(app, data);
  return () => {
    stopTurn();
    stopRows();
    stopFilm();
  };
}
