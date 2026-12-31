// Loads the tournament data. Nothing here is hard-coded to a particular bot.
export type Entrant = {
  id: string;
  name: string;
  builder: string;
  kind: 'human' | 'hybrid' | 'agent';
  color: string;
  tagline: string;
  learned: string; // the kind of training, in a few words
  method: string;
  details: { label: string; value: string }[];
  explain: string;
  version: string;
  botFile: string;
  sha256: string;
  shape: string;
  parameters: number;
  usesMemory: boolean;
  trainingMinutes: number | null;
  notes: string;
};
export type MatchRec = {
  a: string;
  b: string;
  seed: number;
  aSlot: number;
  winner: 'a' | 'b' | null;
  time: number;
  reason: string;
};
export type Standing = {
  rank: number;
  id: string;
  name: string;
  points: number;
  wins: number;
  draws: number;
  losses: number;
  played: number;
  avgWinTime: number | null;
  pointsPct: number;
  vs: Record<string, [number, number, number]>;
};
export type PracticeRecord = {
  id: string;
  total: { wins: number; draws: number; losses: number };
  vs: Record<string, { wins: number; draws: number; losses: number; avgWinTime: number | null }>;
};
export type Practice = PracticeRecord & { matches: MatchRec[] };
export type Replay = {
  league: string;
  bot: string;
  tag: string;
  a: string;
  b: string;
  seed: number;
  aSlot: number;
  winner: 'a' | 'b' | null;
  time: number;
  caption: string;
};
export type Baseline = {
  id: string;
  name: string;
  note: string;
  botFile: string | null;
  vs: Record<string, [number, number, number]>;
};
export type Interval = {
  share: number;
  lo: number;
  hi: number;
  rankLo: number;
  rankHi: number;
  aheadOfNext: number | null;
};
export type Intervals = {
  resamples: number;
  starts: number;
  tracks: { open: Record<string, Interval> };
};
export type Data = {
  baselines: Baseline[];
  intervals: Intervals | null;
  entrants: Entrant[];
  byId: Map<string, Entrant>;
  standings: Standing[];
  practice: PracticeRecord[];
  replays: Replay[];
  seeds: { roundRobin: number[]; practice: number[] };
  generated: string;
  // wins, how many ended in a push, and how many of those pushes were in reverse
  facing: Record<string, { wins: number; pushed: number; backwards: number }>;
};
// what the Matches page and the studio get: the summary plus every match
export type FullData = Omit<Data, 'practice'> & { matches: MatchRec[]; practice: Practice[] };
export const PRACTICE_BOTS = ['Dummy', 'Charger', 'Circler', 'Guardian'];
export const PRACTICE_NOTES: Record<string, string> = {
  Dummy: 'Stands still.',
  Charger: 'Drives straight at you, always.',
  Circler: 'Orbits the ring, then charges late.',
  Guardian: 'Charges, but retreats from the edge.',
};
const LEAGUE = 'open';
// what the page asked for before this code had arrived (preload.ts). each answer can be read once
const early = (window as { early?: Record<string, Promise<Response>> }).early ?? {};
export const request = async (path: string) => {
  const asked = early[path];
  delete early[path];
  const again = () => fetch(`./${path}`);
  const r = await (asked ?? again()).catch(again); // a phone's connection can drop for a moment
  if (!r.ok) throw new Error(`Could not load ${path} (${r.status})`);
  return r;
};
const get = async (path: string) => (await request(path)).json();
let cached: Promise<Data> | null = null;
export function loadData(): Promise<Data> {
  if (cached) return cached;
  cached = (async () => {
    const [index, sum, replays, base, intervals, facing] = await Promise.all([
      get('index.json'),
      get(`results/summary-${LEAGUE}.json`),
      get('replays.json'),
      get(`results/baselines-${LEAGUE}.json`).catch(() => ({ baselines: [] })),
      get(`results/intervals-${LEAGUE}.json`).catch(() => null),
      get(`results/facing-${LEAGUE}.json`).catch(() => ({})),
    ]);
    const entrants: Entrant[] = index.leagues[LEAGUE];
    return {
      baselines: base.baselines,
      intervals,
      entrants,
      byId: new Map(entrants.map((e) => [e.id, e])),
      standings: sum.standings,
      practice: sum.practice,
      replays: (replays as Replay[]).filter((r) => r.league === LEAGUE),
      seeds: index.seeds,
      generated: index.generated,
      facing,
    };
  })();
  cached.catch(() => (cached = null)); // try again on the next visit
  return cached;
}
// every match, only for the pages that list or replay them (about 2 MB)
let all: Promise<{ matches: MatchRec[]; practice: Practice[] }> | null = null;
export function loadMatches() {
  all ??= Promise.all([
    get(`results/roundrobin-${LEAGUE}.json`),
    get(`results/practice-${LEAGUE}.json`),
  ]).then(([rr, pr]) => ({
    matches: rr.matches as MatchRec[],
    practice: pr.entrants as Practice[],
  }));
  all.catch(() => (all = null)); // try again on the next visit
  return all;
}
// where every robot stands in the group picture on the Bots page, in percent of the picture
export type LineupPicture = {
  width: number;
  height: number;
  spots: { id: string; x: number; y: number; w: number }[];
};
export const loadLineup = () =>
  get('lineup/lineup.json') as Promise<Record<'wide' | 'tall', LineupPicture>>;
// where the rival sits in the "Your turn" picture, in percent of the picture
export const loadTurn = () =>
  get('turn/turn.json') as Promise<
    Record<'wide' | 'tall', { rival: { x: number; y: number; w: number; h: number } }>
  >;
const bots = new Map<string, Promise<unknown>>();
export const loadBot = (e: Entrant) => {
  let p = bots.get(e.botFile);
  if (!p) {
    p = get(e.botFile);
    bots.set(e.botFile, p);
    p.catch(() => bots.delete(e.botFile)); // try again next time
  }
  return p;
};
// a match time in seconds. cut, not rounded: 44.98 s is still before the bell at 45
export const secs = (t: number) => (Math.floor(t * 10 + 1e-6) / 10).toFixed(1);
export const esc = (s: unknown) =>
  String(s ?? '').replace(
    /[&<>"']/g,
    (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]!,
  );
export const fmtMinutes = (e: Entrant) =>
  e.trainingMinutes == null
    ? e.kind === 'agent'
      ? 'not confirmed'
      : 'weeks, many rounds'
    : `${+e.trainingMinutes.toFixed(1)} min`;
// the company behind an agent, the first word of its builder
export const maker = (e: Entrant) => e.builder.split(' ')[0];
export const kindLabel = (e: Entrant) =>
  e.kind === 'human' ? 'My entry' : e.kind === 'hybrid' ? 'Human + AI' : 'AI agent';

// a baseline's record against all the entrants
export function baselineRecord(data: Data, b: Baseline) {
  let wins = 0,
    draws = 0,
    losses = 0;
  for (const e of data.entrants) {
    if (!b.vs[e.id]) continue;
    const [w, d, l] = b.vs[e.id];
    wins += w;
    draws += d;
    losses += l;
  }
  const played = wins + draws + losses;
  return {
    wins,
    draws,
    losses,
    played,
    pointsPct: +((100 * (wins + draws / 2)) / played).toFixed(1),
  };
}
