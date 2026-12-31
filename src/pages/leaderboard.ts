import { type Data, esc, kindLabel, maker, baselineRecord } from '../data';
import { type Cleanup, chip, score, wdl, tint } from '../ui/shared';

export function leaderboard(app: HTMLElement, data: Data): Cleanup {
  const standings = data.standings;
  const ids = standings.map((s) => s.id),
    nameOf = (id: string) => data.byId.get(id)!.name;
  const ci = data.intervals?.tracks.open ?? {};
  // every range is drawn on the same scale, 15% to 75% of the points
  const ciCells = (id?: string) => {
    const c = id ? ci[id] : undefined;
    if (!c) return '<td class="num ci"></td><td class="num opt"></td>';
    const x = (v: number) => ((100 * (v - 15)) / 60).toFixed(1);
    return `<td class="num ci"><span class="whisker" aria-hidden="true"><i style="left:${x(c.lo)}%;right:${(100 - +x(c.hi)).toFixed(1)}%"></i></span>${c.lo.toFixed(1)}–${c.hi.toFixed(1)}</td><td class="num opt">${c.rankLo === c.rankHi ? c.rankLo : `${c.rankLo}–${c.rankHi}`}</td>`;
  };

  type Row = { pct: number; html: string };
  const rows: Row[] = standings.map((s) => {
    const e = data.byId.get(s.id)!;
    return {
      pct: s.pointsPct,
      html: `<tr data-href="#/bot/${esc(e.id)}" data-place="${s.rank}" class="kind-${e.kind}"><td class="rank"><b>${s.rank}</b></td><td><a href="#/bot/${esc(e.id)}" class="who" style="--bot:${esc(e.color)}"><strong>${esc(e.name)}</strong><span>${e.kind === 'agent' ? esc(maker(e)) : kindLabel(e)}</span></a></td><td class="num opt">${s.points.toLocaleString('en-US')}</td><td class="num">${score(s.pointsPct)}</td>${ciCells(s.id)}<td class="num">${wdl(s.wins, s.draws, s.losses)}</td><td class="num opt">${s.avgWinTime ? s.avgWinTime.toFixed(1) + ' s' : 'none'}</td></tr>`,
    };
  });
  for (const b of data.baselines) {
    const r = baselineRecord(data, b);
    rows.push({
      pct: r.pointsPct,
      html: `<tr class="baseline"><td class="rank" aria-label="not ranked">–</td><td><span class="who"><strong>${esc(b.name)}</strong><span>Baseline. ${esc(b.note)}</span></span></td><td class="num opt">${(r.wins + r.draws / 2).toLocaleString('en-US')}</td><td class="num">${score(r.pointsPct)}</td>${ciCells()}<td class="num">${wdl(r.wins, r.draws, r.losses)}</td><td class="num opt"></td></tr>`,
    });
  }
  // baselines sit where their share puts them, entrants keep their rank order
  rows.sort((x, y) => y.pct - x.pct);

  const ciNote = data.intervals
    ? ' The 95% range shows how much a share depends on which starting positions were used.<span class="opt"> The rank range is the places an entrant took in 95% of the same redraws.</span> They do not say how a second training run would turn out.'
    : '';
  app.innerHTML = `<div class="page">
    <h1>Leaderboard</h1><p class="lede">How the tournament finished. Every pair of networks played 200 matches, and the share is how much of the points on offer each one took, with a win worth 1, a draw one half and a loss nothing. How each network was made is on the <a class="link" href="#/bots">Bots</a> page.</p>
    <div class="table-wrap"><table class="board ranked"><thead><tr><th><span class="sr">Rank</span></th><th>Entrant</th><th class="num opt">Points</th><th class="num">Share</th><th class="num" title="95% interval for the share">95% range</th><th class="num opt" title="95% interval for the rank">Rank range</th><th class="num">W-D-L</th><th class="num opt">Avg win</th></tr></thead><tbody>
    ${rows.map((r) => r.html).join('')}
    </tbody></table></div>
    <p class="fine">Grey rows are baselines, an untrained network and four hand-written practice bots, and are not ranked.<span class="opt"> They played all ${ids.length} networks, one more than an entrant can, so compare shares and not points.</span>${ciNote} My network has a short memory, which the rules did not allow the agents. <a class="link" href="#/method">How it was scored, and the limitations</a></p>
    <h2>Head to head</h2><p class="lede">Read across: the row bot's wins, draws and losses against the column bot. Orange means the row bot came out ahead, blue behind. Select a cell to watch that pairing.</p>
    <div class="table-wrap"><table class="grid"><thead><tr><th aria-label="Entrant"></th>${ids.map((id) => `<th><span>${esc(data.byId.get(id)!.name)}</span></th>`).join('')}</tr></thead><tbody>
    ${standings
      .map(
        (s) =>
          `<tr><th>${chip(data.byId.get(s.id)!)}</th>${ids
            .map((o) => {
              if (o === s.id) return '<td class="self"></td>';
              const v = s.vs[o];
              return `<td style="background:${tint(v[0], v[2], v[0] + v[1] + v[2])}"><a href="#/matches?a=${esc(s.id)}&b=${esc(o)}" aria-label="${esc(nameOf(s.id))} against ${esc(nameOf(o))}: ${v[0]} won, ${v[1]} drawn, ${v[2]} lost">${wdl(v[0], v[1], v[2])}</a></td>`;
            })
            .join('')}</tr>`,
      )
      .join('')}
    </tbody></table></div></div>`;

  app.querySelectorAll<HTMLElement>('tr[data-href]').forEach((tr) => {
    tr.addEventListener('click', (e) => {
      if ((e.target as HTMLElement).closest('a')) return;
      if (e.metaKey || e.ctrlKey) window.open(tr.dataset.href!, '_blank');
      else location.hash = tr.dataset.href!;
    });
  });
  return () => {};
}
