// Worker thread: evaluates ES candidates and registered networks against opponents.
import { parentPort } from 'node:worker_threads';
import { MLP, expand, gaussFill, playMatch, PRACTICE, type Pol } from './lib.ts';

export type MatchSpec = { opp: string; seed: number; side: 0 | 1; group: number; rand?: boolean };
type GenMsg = { type: 'gen'; gen: number; sizes: number[]; theta: Float64Array; sigma: number; matches: MatchSpec[]; groupWeights: number[] };

const nets = new Map<string, MLP>();
let sizes: number[] = [];
let gen: GenMsg | null = null;
let free = new Float64Array(0), noise = new Float64Array(0), full = new Float64Array(0);

// Score from the subject's perspective, with small tie-break shaping used only for training fitness.
export function shaped(r: { winner: number; tick: number; d0: number; d1: number }, side: number) {
  const T = 2700;
  if (r.winner === side) return 1 + 0.1 * (1 - r.tick / T);
  if (r.winner === 1 - side) return 0.1 * (r.tick / T);
  const me = side === 0 ? r.d0 : r.d1, op = side === 0 ? r.d1 : r.d0; // draw: prefer opponent nearer the edge
  return 0.5 + 0.1 * Math.max(-1, Math.min(1, (op - me) / 1.75));
}

function oppPolicy(name: string): Pol {
  if (name.startsWith('P:')) return PRACTICE[name.slice(2)];
  const n = nets.get(name.slice(2)); if (!n) throw Error('unknown net ' + name);
  return n.policy();
}

function runMatches(subject: MLP, matches: MatchSpec[], shapedScore: boolean) {
  const me = subject.policy(); const out: number[] = []; const raw: number[] = []; const ticks: number[] = [];
  for (const m of matches) {
    const opp = oppPolicy(m.opp);
    const r = m.side === 0 ? playMatch(m.seed, me, opp, !!m.rand) : playMatch(m.seed, opp, me, !!m.rand);
    const s = r.winner === m.side ? 1 : r.winner === -1 ? 0.5 : 0;
    raw.push(s); ticks.push(r.tick); out.push(shapedScore ? shaped(r, m.side) : s);
  }
  return { scores: out, raw, ticks };
}

parentPort!.on('message', (msg: any) => {
  if (msg.type === 'nets') { // register networks: [{id, sizes, params}]
    for (const n of msg.nets) nets.set(n.id, new MLP(n.sizes, new Float64Array(n.params)));
    for (const id of msg.remove ?? []) nets.delete(id);
    parentPort!.postMessage({ type: 'ack' });
  } else if (msg.type === 'gen') {
    gen = msg as GenMsg; sizes = gen.sizes;
    if (free.length !== gen.theta.length) { free = new Float64Array(gen.theta.length); noise = new Float64Array(gen.theta.length); }
    full = new Float64Array(MLP.count(sizes));
    nets.set('cur', new MLP(sizes, expand(sizes, gen.theta)));
    parentPort!.postMessage({ type: 'ack' });
  } else if (msg.type === 'cand') { // {cand, noiseSeed, sign}
    const g = gen!; gaussFill(msg.noiseSeed, noise);
    for (let i = 0; i < free.length; i++) free[i] = g.theta[i] + msg.sign * g.sigma * noise[i];
    const subject = new MLP(sizes, expand(sizes, free, full));
    const { scores, raw } = runMatches(subject, g.matches, true);
    const sums = g.groupWeights.map(() => 0), cnt = g.groupWeights.map(() => 0), rs = g.groupWeights.map(() => 0);
    g.matches.forEach((m, i) => { sums[m.group] += scores[i]; cnt[m.group]++; rs[m.group] += raw[i]; });
    let fit = 0; g.groupWeights.forEach((w, k) => { if (cnt[k]) fit += w * sums[k] / cnt[k]; });
    parentPort!.postMessage({ type: 'cand', cand: msg.cand, fitness: fit, groupRaw: rs.map((v, k) => (cnt[k] ? v / cnt[k] : 0)) });
  } else if (msg.type === 'eval') { // {job, subject: id, matches}
    const subject = nets.get(msg.subject)!;
    const { raw, ticks } = runMatches(subject, msg.matches, false);
    parentPort!.postMessage({ type: 'eval', job: msg.job, raw, ticks });
  }
});
