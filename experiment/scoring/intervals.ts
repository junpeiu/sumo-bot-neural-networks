// 95% intervals for each entrant's share and rank, by bootstrapping the 100 starting positions.
// One resample = 100 starts drawn with replacement (both sides of a start stay together).
// usage: npx tsx experiment/scoring/intervals.ts   (run after tournament.ts)
import { readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { random } from '../../engine/simulation.ts';

const data = join(dirname(fileURLToPath(import.meta.url)), '../../public');
const index = JSON.parse(readFileSync(join(data, 'index.json'), 'utf8'));
const rr = JSON.parse(readFileSync(join(data, 'results/roundrobin-open.json'), 'utf8'));
const entrants = index.leagues.open as { id: string; usesMemory: boolean }[];
const [lo, hi] = index.seeds.roundRobin as [number, number];
const starts = hi - lo + 1;
const RESAMPLES = 4000;

const pct = (xs: number[], q: number) => {
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.max(0, Math.round(q * (s.length - 1))))];
};

function track(ids: string[]) {
  // points and games per entrant per start, counting only matches inside the track
  const pts = new Map(ids.map((id) => [id, new Float64Array(starts)]));
  const games = new Map(ids.map((id) => [id, new Float64Array(starts)]));
  for (const m of rr.matches) {
    if (!pts.has(m.a) || !pts.has(m.b)) continue;
    const k = m.seed - lo;
    games.get(m.a)![k]++;
    games.get(m.b)![k]++;
    const pa = m.winner === 'a' ? 1 : m.winner === null ? 0.5 : 0;
    pts.get(m.a)![k] += pa;
    pts.get(m.b)![k] += 1 - pa;
  }
  const share = (id: string, pick: number[]) => {
    let p = 0,
      g = 0;
    for (const k of pick) {
      p += pts.get(id)![k];
      g += games.get(id)![k];
    }
    return (100 * p) / g;
  };
  const all = Array.from({ length: starts }, (_, k) => k);
  const est = new Map(ids.map((id) => [id, share(id, all)]));
  const order = [...ids].sort((a, b) => est.get(b)! - est.get(a)!);

  const rand = random(20261221);
  const shares = new Map(ids.map((id) => [id, [] as number[]]));
  const ranks = new Map(ids.map((id) => [id, [] as number[]]));
  const ahead = new Map(ids.map((id) => [id, 0]));
  for (let r = 0; r < RESAMPLES; r++) {
    const pick = Array.from({ length: starts }, () => Math.floor(rand() * starts));
    const s = new Map(ids.map((id) => [id, share(id, pick)]));
    for (const id of ids) {
      shares.get(id)!.push(s.get(id)!);
      ranks.get(id)!.push(1 + ids.filter((o) => s.get(o)! > s.get(id)!).length);
    }
    // how often each entrant stays ahead of the one ranked just below it
    order.forEach((id, i) => {
      const next = order[i + 1];
      if (next && s.get(id)! > s.get(next)!) ahead.set(id, ahead.get(id)! + 1);
    });
  }
  return Object.fromEntries(
    order.map((id, i) => [
      id,
      {
        share: +est.get(id)!.toFixed(1),
        lo: +pct(shares.get(id)!, 0.025).toFixed(1),
        hi: +pct(shares.get(id)!, 0.975).toFixed(1),
        rankLo: pct(ranks.get(id)!, 0.025),
        rankHi: pct(ranks.get(id)!, 0.975),
        aheadOfNext: order[i + 1] ? +(ahead.get(id)! / RESAMPLES).toFixed(3) : null,
      },
    ]),
  );
}

const out = {
  generated: new Date().toISOString(),
  method: 'bootstrap over starting positions, 95% percentile intervals',
  resamples: RESAMPLES,
  starts,
  tracks: {
    open: track(entrants.map((e) => e.id)),
    // the agents alone, for the figure on the Method page
    sensors: track(entrants.filter((e) => !e.usesMemory).map((e) => e.id)),
  },
};
writeFileSync(join(data, 'results/intervals-open.json'), JSON.stringify(out, null, 1));
for (const [t, rows] of Object.entries(out.tracks)) {
  console.log(`\n${t}`);
  for (const [id, r] of Object.entries(rows as Record<string, any>))
    console.log(
      `${id.padEnd(18)} ${r.share.toFixed(1)}%  [${r.lo}, ${r.hi}]  rank ${r.rankLo}-${r.rankHi}  ahead of next ${r.aheadOfNext ?? '-'}`,
    );
}
