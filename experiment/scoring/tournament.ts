// every pair in each league plays both sides on fixed seeds, plus everyone vs the practice bots
// usage: npx tsx experiment/scoring/tournament.ts [--fresh] (reads experiment/entrants.json)
// matches between networks that have not changed are taken from the last results; --fresh plays them all
import { existsSync, readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { homedir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Simulation, POLICIES, networkPolicy, type Policy } from '../../engine/simulation.ts';
import { installExactMath } from '../../src/replay/exact-math.ts';
import { madeWith, noteMade } from './reuse.ts';
installExactMath(); // so browser replays match these results
const here = dirname(fileURLToPath(import.meta.url)),
  root = join(here, '../..'),
  data = join(here, '../../public');
const cfg = JSON.parse(readFileSync(join(here, '../entrants.json'), 'utf8'));
const PRACTICE = ['Dummy', 'Charger', 'Circler', 'Guardian'];
const LEAGUES = ['open'];
mkdirSync(join(data, 'bots'), { recursive: true });
mkdirSync(join(data, 'results'), { recursive: true });
type Bot = { id: string; file: string; sha256: string; net: unknown };
const bots = new Map<string, Bot>(); // key: `${entrant}@${league}`
const index: any = {
  generated: new Date().toISOString(),
  arena:
    'engine/simulation.ts sha256 ' +
    createHash('sha256')
      .update(readFileSync(join(root, 'engine/simulation.ts')))
      .digest('hex'),
  seeds: cfg.seeds,
  leagues: {} as any,
};
for (const league of LEAGUES) {
  index.leagues[league] = [];
  for (const e of cfg.entrants) {
    const b = e.bots[league];
    if (!b) continue;
    const path = b.path.startsWith('~') ? join(homedir(), b.path.slice(1)) : join(root, b.path);
    const text = readFileSync(path, 'utf8'),
      net = JSON.parse(text),
      sha = createHash('sha256').update(text).digest('hex');
    networkPolicy(net); // validates
    const sizes = [net.layers[0].weights[0].length, ...net.layers.map((l: any) => l.biases.length)];
    const params = net.layers.reduce(
      (n: number, l: any) => n + l.weights.length * l.weights[0].length + l.biases.length,
      0,
    );
    const file = `bots/${e.id}-${sha.slice(0, 8)}.json`;
    writeFileSync(join(data, file), text);
    bots.set(`${e.id}@${league}`, { id: e.id, file, sha256: sha, net });
    index.leagues[league].push({
      id: e.id,
      name: e.name,
      builder: e.builder,
      kind: e.kind,
      color: e.color ?? '#9aa5b1',
      tagline: e.tagline ?? '',
      learned: e.learned ?? '',
      method: e.method ?? '',
      details: e.details ?? [],
      explain: e.explain ?? '',
      version: b.version,
      botFile: file,
      sha256: sha,
      shape: sizes.join('-'),
      parameters: params,
      usesMemory: !!net.memory,
      trainingMinutes: b.trainingMinutes,
      notes: b.notes,
    });
  }
}
// new policy each match, memory brains keep state
const cache = new Map<string, any>();
function match(a: Bot | string, b: Bot | string, seed: number, aSlot: number) {
  const ka = typeof a === 'string' ? a : a.sha256,
    kb = typeof b === 'string' ? b : b.sha256,
    key = `${ka}|${kb}|${seed}|${aSlot}`;
  const hit = cache.get(key);
  if (hit) return hit;
  const pa: Policy = typeof a === 'string' ? POLICIES[a] : networkPolicy(a.net),
    pb: Policy = typeof b === 'string' ? POLICIES[b] : networkPolicy(b.net);
  const sim = new Simulation(seed, 2);
  const p = aSlot === 0 ? [pa, pb] : [pb, pa];
  while (!sim.done) sim.step(p);
  const r = {
    seed,
    aSlot,
    winner: sim.winner === null ? null : sim.winner === aSlot ? 'a' : 'b',
    time: +sim.time.toFixed(3),
    reason: sim.reason,
  };
  cache.set(key, r);
  return r;
}
// last time's matches, by the hashes of the networks that played them
for (const league of LEAGUES) {
  const sha = madeWith(`tournament ${league}`);
  for (const kind of ['roundrobin', 'practice']) {
    const path = join(data, 'results', `${kind}-${league}.json`);
    if (!Object.keys(sha).length || !existsSync(path)) continue;
    const old = JSON.parse(readFileSync(path, 'utf8'));
    for (const { a, b, ...r } of old.matches ?? old.entrants.flatMap((e: any) => e.matches)) {
      const kb = kind === 'practice' ? b : sha[b];
      if (sha[a] && kb) cache.set(`${sha[a]}|${kb}|${r.seed}|${r.aSlot}`, r);
    }
  }
}
const reused = cache.size;
const range = ([lo, hi]: number[]) => Array.from({ length: hi - lo + 1 }, (_, i) => lo + i);
const rrSeeds = range(cfg.seeds.roundRobin),
  prSeeds = range(cfg.seeds.practice);
const t0 = Date.now();
const replays: any[] = [];
for (const league of LEAGUES) {
  const list = index.leagues[league] as any[];
  const matches: any[] = [];
  const table = new Map<string, any>(
    list.map((e) => [
      e.id,
      {
        id: e.id,
        name: e.name,
        points: 0,
        wins: 0,
        draws: 0,
        losses: 0,
        played: 0,
        winTime: 0,
        vs: {} as any,
      },
    ]),
  );
  for (let i = 0; i < list.length; i++)
    for (let j = i + 1; j < list.length; j++) {
      const A = bots.get(`${list[i].id}@${league}`)!,
        B = bots.get(`${list[j].id}@${league}`)!;
      const ra = table.get(A.id),
        rb = table.get(B.id);
      ra.vs[B.id] = [0, 0, 0];
      rb.vs[A.id] = [0, 0, 0];
      for (const seed of rrSeeds)
        for (const aSlot of [0, 1]) {
          const r = match(A, B, seed, aSlot);
          matches.push({ a: A.id, b: B.id, ...r });
          ra.played++;
          rb.played++;
          if (r.winner === 'a') {
            ra.wins++;
            ra.points++;
            ra.winTime += r.time;
            rb.losses++;
            ra.vs[B.id][0]++;
            rb.vs[A.id][2]++;
          } else if (r.winner === 'b') {
            rb.wins++;
            rb.points++;
            rb.winTime += r.time;
            ra.losses++;
            ra.vs[B.id][2]++;
            rb.vs[A.id][0]++;
          } else {
            ra.draws++;
            rb.draws++;
            ra.points += 0.5;
            rb.points += 0.5;
            ra.vs[B.id][1]++;
            rb.vs[A.id][1]++;
          }
        }
      console.log(
        `[${((Date.now() - t0) / 1000).toFixed(0)}s] ${league}: ${A.id} vs ${B.id}  ${ra.vs[B.id].join('-')}`,
      );
    }
  const standings = [...table.values()]
    .map((r) => ({
      ...r,
      avgWinTime: r.wins ? +(r.winTime / r.wins).toFixed(2) : null,
      pointsPct: +((100 * r.points) / r.played).toFixed(1),
      winTime: undefined,
    }))
    .sort((x, y) => y.points - x.points || y.wins - x.wins)
    .map((r, k) => ({ rank: k + 1, ...r }));
  writeFileSync(
    join(data, 'results', `roundrobin-${league}.json`),
    JSON.stringify({
      league,
      scoring: 'win 1, draw 0.5, loss 0',
      seeds: cfg.seeds.roundRobin,
      sides: 'each seed played twice with slots swapped',
      standings,
      matches,
    }),
  );
  // practice bots
  const practice = list.map((e) => {
    const A = bots.get(`${e.id}@${league}`)!;
    const vs: any = {};
    const ms: any[] = [];
    for (const opp of PRACTICE) {
      const rec = [0, 0, 0];
      let t = 0;
      for (const seed of prSeeds)
        for (const aSlot of [0, 1]) {
          const r = match(A, opp, seed, aSlot);
          ms.push({ a: A.id, b: opp, ...r });
          if (r.winner === 'a') {
            rec[0]++;
            t += r.time;
          } else if (r.winner === null) rec[1]++;
          else rec[2]++;
        }
      vs[opp] = {
        wins: rec[0],
        draws: rec[1],
        losses: rec[2],
        avgWinTime: rec[0] ? +(t / rec[0]).toFixed(2) : null,
      };
    }
    const tot = PRACTICE.reduce(
      (s, o) => [s[0] + vs[o].wins, s[1] + vs[o].draws, s[2] + vs[o].losses],
      [0, 0, 0],
    );
    return {
      id: e.id,
      name: e.name,
      total: { wins: tot[0], draws: tot[1], losses: tot[2] },
      vs,
      matches: ms,
    };
  });
  writeFileSync(
    join(data, 'results', `practice-${league}.json`),
    JSON.stringify({
      league,
      seeds: cfg.seeds.practice,
      sides: 'each seed played twice with slots swapped',
      entrants: practice,
    }),
  );
  // replay picks, captions get written by hand
  for (const e of list) {
    const mine = matches
      .filter((m) => m.a === e.id || m.b === e.id)
      .map((m) => ({ ...m, me: m.a === e.id ? 'a' : 'b', opp: m.a === e.id ? m.b : m.a }));
    const won = mine.filter((m) => m.winner === m.me).sort((x, y) => x.time - y.time),
      lost = mine.filter((m) => m.winner && m.winner !== m.me).sort((x, y) => x.time - y.time),
      drew = mine.filter((m) => !m.winner);
    const add = (tag: string, m: any) =>
      m &&
      replays.push({
        league,
        bot: e.id,
        tag,
        a: m.a,
        b: m.b,
        seed: m.seed,
        aSlot: m.aSlot,
        winner: m.winner,
        time: m.time,
        caption: '',
      });
    add('fastest-win', won[0]);
    add('longest-win', won[won.length - 1]);
    add('fastest-loss', lost[0]);
    add('longest-loss', lost[lost.length - 1]);
    add('draw', drew[0]);
    for (const o of list)
      if (o.id !== e.id) {
        const vs = mine.filter((m) => m.opp === o.id);
        add(`vs-${o.id}`, vs.find((m) => m.winner === m.me) ?? vs[0]);
      }
    const pm = practice.find((p) => p.id === e.id)!.matches;
    for (const opp of PRACTICE) {
      const m = pm.filter((x) => x.b === opp);
      add(`practice-${opp}`, m.find((x) => x.winner === 'a') ?? m[0]);
    }
  }
  console.log(`\n${league.toUpperCase()} standings`);
  for (const r of standings)
    console.log(
      `${String(r.rank).padStart(2)} ${r.name.padEnd(20)} ${String(r.points).padStart(7)} pts  ${r.wins}-${r.draws}-${r.losses}  ${r.pointsPct}%`,
    );
  console.log(`${league.toUpperCase()} vs practice bots`);
  for (const p of practice)
    console.log(
      `   ${p.name.padEnd(20)} ` +
        PRACTICE.map((o) => `${o} ${p.vs[o].wins}-${p.vs[o].draws}-${p.vs[o].losses}`).join('  '),
    );
  console.log('');
}
writeFileSync(join(data, 'index.json'), JSON.stringify(index, null, 1));
writeFileSync(join(data, 'replays.json'), JSON.stringify(replays, null, 1));
for (const league of LEAGUES)
  noteMade(
    `tournament ${league}`,
    Object.fromEntries(index.leagues[league].map((e: any) => [e.id, e.sha256])),
  );
console.log(
  `done in ${((Date.now() - t0) / 1000).toFixed(0)}s; ${cache.size - reused} matches played, ${reused} kept from before`,
);
