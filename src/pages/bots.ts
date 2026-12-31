// who the entrants are and how each was made. how they did is on the leaderboard
import { type Data, esc, fmtMinutes, kindLabel } from '../data';
import { SIZE } from '../content';
import { type Cleanup, widestLayer, netGlyph, revealOnView, arrow } from '../ui/shared';
import { mountLineup } from '../ui/lineup';
import { mountSizeChart } from '../ui/size-chart';

export function botsIndex(app: HTMLElement, data: Data): Cleanup {
  const max = widestLayer(data);
  app.innerHTML = `<div class="page roster-page has-photo"><div class="photo" aria-hidden="true"></div><h1>Bots</h1><p class="lede">Who the ${data.entrants.length} entrants are and how each one was made, in finishing order. Pick one to see its replays, its training and a live view inside its network. The scores are on the <a class="link" href="#/leaderboard">leaderboard</a>.</p>
    <p class="roster-key">${netGlyph('15-32-32-2', max, 16, 30)}<span>Each drawing is the network's shape: one bar per layer, from the sensor inputs on the left to the two wheel powers on the right. Taller bars are wider layers.</span></p>
    <div class="roster-head" aria-hidden="true"><span></span><span>Entrant</span><span>Network</span><span>How it learned</span></div>
    <ol class="roster">${data.standings
      .map((s) => {
        const e = data.byId.get(s.id)!;
        return `<li class="roster-item rv kind-${e.kind}" style="--bot:${esc(e.color)}"><a class="roster-row" href="#/bot/${esc(e.id)}">
      <span class="r-rank"><span class="sr">Finished </span>${s.rank}</span>
      <span class="r-who"><span class="r-name"><i class="dot"></i>${esc(e.name)}</span>${e.kind === 'agent' ? '' : `<span class="r-kind">${kindLabel(e)}</span>`}<span class="r-tag">${esc(e.tagline)}</span></span>
      <span class="r-net">${netGlyph(e.shape, max)}<span class="r-shape"><span class="sr">Network </span>${esc(e.shape)}</span></span>
      <span class="r-made"><b>${esc(e.learned)}</b><span>${e.parameters.toLocaleString('en-US')} weights and biases</span><span>Trained for ${fmtMinutes(e)}</span>${e.usesMemory ? '<span>Has a short memory</span>' : ''}</span>
      <span class="r-go">${arrow}</span></a></li>`;
      })
      .join('')}</ol>
    <section class="size"><h2>${esc(SIZE.title)}</h2><p class="lede">${esc(SIZE.body)}</p><div class="size-chart"></div></section></div>`;
  const stopReveal = revealOnView(app, '.roster-item'),
    stopLineup = mountLineup(app.querySelector<HTMLElement>('.photo')!, data),
    stopChart = mountSizeChart(app.querySelector<HTMLElement>('.size-chart')!, data);
  return () => {
    stopReveal();
    stopLineup();
    stopChart();
  };
}
