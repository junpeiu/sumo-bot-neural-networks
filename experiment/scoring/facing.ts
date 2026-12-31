// which way each network faces when it wins: replays every decided match and looks at the last
// contact. a robot is round and its motors push equally hard both ways, so nothing favours a side.
// usage: npx tsx experiment/scoring/facing.ts [--fresh] (after tournament.ts)
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { RULES, Simulation, networkPolicy } from '../../engine/simulation.ts';
import { installExactMath } from '../../src/replay/exact-math.ts';
import { madeWith, noteMade } from './reuse.ts';
installExactMath(); // same maths as the tournament, so the matches come out the same
const data = join(dirname(fileURLToPath(import.meta.url)), '../../public');
const read = (p: string) => JSON.parse(readFileSync(join(data, p), 'utf8'));
const entrants = read('index.json').leagues.open,
  { matches } = read('results/roundrobin-open.json');
const nets = new Map(entrants.map((e: any) => [e.id, read(e.botFile)]));
// wins: all of them. pushed: those with contact in the last second. backwards: of those, the
// ones where the opponent was behind the winner at the last touch
const out: Record<string, { wins: number; pushed: number; backwards: number }> = {};
for (const e of entrants) out[e.id] = { wins: 0, pushed: 0, backwards: 0 };
// if everyone from last time is still here unchanged, only the new entrants' matches are counted
const path = join(data, 'results/facing-open.json'),
  made = madeWith('facing'),
  kept =
    existsSync(path) &&
    Object.entries(made).every(([id, sha]) =>
      entrants.some((e: any) => e.id === id && e.sha256 === sha),
    )
      ? made
      : {};
if (Object.keys(kept).length) Object.assign(out, read('results/facing-open.json'));
for (const m of matches) {
  if (!m.winner || (kept[m.a] && kept[m.b])) continue;
  const ids = m.aSlot === 0 ? [m.a, m.b] : [m.b, m.a],
    policies = ids.map((id) => networkPolicy(nets.get(id))),
    sim = new Simulation(m.seed, 2),
    slot = ids.indexOf(m[m.winner]);
  let touch = -1,
    behind = false;
  while (!sim.done) {
    sim.step(policies);
    const me = sim.bots[slot],
      other = sim.bots[1 - slot],
      dx = other.x - me.x,
      dy = other.y - me.y;
    if (Math.hypot(dx, dy) < 2 * RULES.botRadius + 0.005) {
      touch = sim.time;
      behind = dx * Math.cos(me.angle) + dy * Math.sin(me.angle) < 0;
    }
  }
  if (sim.winner !== slot)
    throw Error(`replay differs from the scored match: ${JSON.stringify(m)}`);
  const r = out[ids[slot]];
  r.wins++;
  if (touch >= sim.time - 1) {
    r.pushed++;
    if (behind) r.backwards++;
  }
}
writeFileSync(path, JSON.stringify(out) + '\n');
noteMade('facing', Object.fromEntries(entrants.map((e: any) => [e.id, e.sha256])));
for (const [id, r] of Object.entries(out))
  console.log(
    `${id.padEnd(20)} ${r.wins} wins, ${r.pushed} by a push, ${((100 * r.backwards) / Math.max(1, r.pushed)).toFixed(1)}% of those backwards`,
  );
