// Worker process: plays the matches it is given and returns [score, outcome] per match.
// Started by train.ts with `node --import tsx`.
import { POLICIES, type Policy } from '../../src/simulation.ts';
import { makePolicy, outcomeFor, playMatch, scoreFor } from './core.ts';

type Cand = { key: number; theta: number[] };
type Opp = { name: string } | { theta: number[] };
type Msg = { sizes: number[]; cands: Cand[]; opps: Opp[]; matches: number[][] };

process.on('message', (msg: Msg) => {
  const candPolicy = new Map<number, Policy>();
  for (const c of msg.cands) candPolicy.set(c.key, makePolicy(c.theta, msg.sizes));
  const opps: Policy[] = msg.opps.map((o) =>
    'name' in o ? POLICIES[o.name] : makePolicy(o.theta, msg.sizes),
  );
  const res: [number, number][] = msg.matches.map(([ck, oi, seed, seat]) => {
    const cp = candPolicy.get(ck)!;
    const op = opps[oi];
    const id = seat === 0 ? 0 : 1;
    const r = id === 0 ? playMatch(cp, op, seed) : playMatch(op, cp, seed);
    return [scoreFor(r, id), outcomeFor(r, id)];
  });
  process.send!({ res });
});
