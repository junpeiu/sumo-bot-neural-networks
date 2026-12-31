// fills the numbers in the site's text from the results, so adding an entrant changes them all.
// {{agents}} in content.ts, main.ts or index.html becomes "twelve", {{share junpei}} becomes "62.2%".
// sentences about how the tournament went stay hand-written: showcase/claims.ts checks they still hold
import type { Plugin } from 'vite';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';

const SMALL =
  'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty'.split(
    ' ',
  );
const PLACES =
  'last first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth twentieth'.split(
    ' ',
  );
const word = (n: number) => SMALL[n] ?? String(n);
const big = (s: string) => s[0].toUpperCase() + s.slice(1);
const num = (n: number) => n.toLocaleString('en-US');
const list = (x: string[]) =>
  x.length > 1 ? `${x.slice(0, -1).join(', ')} and ${x.at(-1)}` : x[0];
const sum = (x: number[]) => x.reduce((a, b) => a + b, 0);

export function facts(data: string) {
  const read = (f: string) => JSON.parse(readFileSync(join(data, f), 'utf8'));
  const entrants = read('index.json').leagues.open as {
      id: string;
      name: string;
      builder: string;
      kind: string;
      learned: string;
      parameters: number;
      trainingMinutes: number;
    }[],
    { standings, matches } = read('results/roundrobin-open.json') as {
      standings: {
        id: string;
        rank: number;
        points: number;
        losses: number;
        played: number;
        pointsPct: number;
        vs: Record<string, [number, number, number]>;
      }[];
      matches: { a: string; b: string; winner: string | null; reason: string }[];
    },
    { tracks } = read('results/intervals-open.json') as {
      tracks: Record<
        'open' | 'sensors',
        Record<string, { share: number; lo: number; hi: number; aheadOfNext: number | null }>
      >;
    },
    baselines = read('results/baselines-open.json').baselines as {
      id: string;
      vs: Record<string, [number, number, number]>;
    }[],
    facing = read('results/facing-open.json') as Record<
      string,
      { wins: number; pushed: number; backwards: number }
    >;
  const agents = entrants.filter((e) => e.kind === 'agent'),
    of = (id: string) => {
      const s = standings.find((x) => x.id === id);
      if (!s) throw new Error(`words: there is no entrant called ${id}`);
      return s;
    },
    pct = (v: number) => `${v.toFixed(1)}%`,
    weights = entrants.map((e) => e.parameters);
  const makers = new Map<string, string[]>(); // "Anthropic Claude Haiku" is Anthropic's
  for (const e of agents) {
    const maker = e.builder.replace(e.name, '').trim();
    makers.set(maker, [...(makers.get(maker) ?? []), e.name]);
  }
  const endings = new Map<string, Set<string | null>>();
  for (const m of matches) {
    const pair = `${m.a}|${m.b}`;
    endings.set(pair, (endings.get(pair) ?? new Set()).add(m.winner));
  }
  const n = entrants.length,
    a = agents.length,
    agentsLead = Object.values(tracks.sensors)[0];
  const baseline = (id: string) => {
      const vs = Object.values(baselines.find((b) => b.id === id)!.vs);
      return (100 * sum(vs.map(([w, d]) => w + d / 2))) / sum(vs.flat());
    },
    bestPractice = baselines
      .map((b) => b.id)
      .filter((id) => id !== 'random')
      .sort((x, y) => baseline(y) - baseline(x))[0];
  const words: Record<string, (...ids: string[]) => string> = {
    agents: () => word(a),
    Agents: () => big(word(a)),
    'other agents': () => word(a - 1),
    everyone: () => word(n),
    entrants: () => String(n),
    makers: () => list([...makers.keys()]),
    roster: () => [...makers].map(([m, names]) => `${list(names)} (${m})`).join('; '),
    matches: () => num(matches.length),
    'agent matches': () => num(((a * (a - 1)) / 2) * 200),
    pairs: () => String(endings.size),
    'pairs that always ended the same': () =>
      String([...endings.values()].filter((e) => e.size === 1).length),
    each: () => num(standings[0].played), // matches per entrant, so also the points it could take
    bell: () =>
      `${Math.round((100 * matches.filter((m) => m.reason === 'Time limit').length) / matches.length)}%`,
    'fewest weights': () => num(Math.min(...weights)),
    'most weights': () => num(Math.max(...weights)),
    'lead among agents': () => pct(agentsLead.share),
    share: (id) => pct(of(id).pointsPct),
    place: (id) => PLACES[of(id).rank] ?? `number ${of(id).rank}`,
    losses: (id) => num(of(id).losses),
    wins: (id, over) => num(of(id).vs[over][0]),
    draws: (id, over) => num(of(id).vs[over][1]),
    ahead: (id) => `${Math.round(100 * (tracks.open[id].aheadOfNext ?? 0))}%`,
    baseline: (id) => pct(baseline(id)),
  };
  const fill = (text: string) =>
    text.replace(/\{\{([^{}]+)\}\}/g, (_, what: string) => {
      if (words[what]) return words[what]();
      const [name, ...ids] = what.split(' ');
      if (!words[name]) throw new Error(`words: nothing is called {{${what}}}`);
      return words[name](...ids);
    });
  return { entrants, agents, standings, tracks, facing, bestPractice, of, fill };
}

export function words(data: string): Plugin {
  let fill = (text: string) => text;
  return {
    name: 'words',
    enforce: 'pre',
    buildStart() {
      fill = facts(data).fill;
    },
    transform(code, id) {
      if (/\/src\/(content|main)\.ts$/.test(id.split('?')[0]))
        return { code: fill(code), map: null };
    },
    transformIndexHtml: { order: 'pre', handler: (html) => fill(html) },
  };
}
