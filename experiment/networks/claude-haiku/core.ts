// Shared pieces for the claude-haiku entrant.
// - A flat-parameter dense tanh network (same semantics as networkPolicy in src/simulation.ts).
// - Match play using the arena's own Simulation class and POLICIES.
// - Score helpers used by training and selection.
import { Simulation, RULES, type Policy } from '../../src/simulation.ts';

export type Sizes = number[];

/** Parameters in a flat vector: for each layer, weights [out][in] row-major, then biases [out]. */
export function paramCount(sizes: Sizes): number {
  let n = 0;
  for (let l = 0; l + 1 < sizes.length; l++) n += sizes[l] * sizes[l + 1] + sizes[l + 1];
  return n;
}

export function makePolicy(theta: ArrayLike<number>, sizes: Sizes): Policy {
  const th = Float64Array.from(theta);
  const bufs = sizes.map((n) => new Float64Array(n));
  return (obs) => {
    const input = bufs[0];
    for (let i = 0; i < sizes[0]; i++) input[i] = obs[i];
    let off = 0;
    for (let l = 0; l + 1 < sizes.length; l++) {
      const nin = sizes[l];
      const nout = sizes[l + 1];
      const x = bufs[l];
      const y = bufs[l + 1];
      const bOff = off + nin * nout;
      for (let o = 0; o < nout; o++) {
        let s = th[bOff + o];
        const base = off + o * nin;
        for (let i = 0; i < nin; i++) s += th[base + i] * x[i];
        y[o] = Math.tanh(s);
      }
      off = bOff + nout;
    }
    const out = bufs[sizes.length - 1];
    return [out[0], out[1]] as const;
  };
}

/** Plain bot.json body: {"layers":[{"weights":[[...]],"biases":[...]}]}. */
export function toBotJson(theta: ArrayLike<number>, sizes: Sizes): { layers: { weights: number[][]; biases: number[] }[] } {
  const layers: { weights: number[][]; biases: number[] }[] = [];
  let off = 0;
  for (let l = 0; l + 1 < sizes.length; l++) {
    const nin = sizes[l];
    const nout = sizes[l + 1];
    const weights: number[][] = [];
    for (let o = 0; o < nout; o++) {
      const row: number[] = [];
      for (let i = 0; i < nin; i++) row.push(theta[off + o * nin + i]);
      weights.push(row);
    }
    const biases: number[] = [];
    for (let o = 0; o < nout; o++) biases.push(theta[off + nin * nout + o]);
    layers.push({ weights, biases });
    off += nin * nout + nout;
  }
  return { layers };
}

/**
 * edge[i] is bot i's average distance from the centre over the match, divided by the ring radius
 * and capped at 1 (so 1 means it is at or past the edge, on average).
 */
export type MatchResult = { winner: number | null; alive: [number, number]; edge: [number, number] };

/** Bot 0 starts at angle pi, bot 1 at angle 0, exactly as the arena does for seed `seed`. */
export function playMatch(p0: Policy, p1: Policy, seed: number): MatchResult {
  const sim = new Simulation(seed, 2);
  const policies = [p0, p1];
  let ticks = 0;
  let sum0 = 0;
  let sum1 = 0;
  while (!sim.done) {
    sim.step(policies);
    ticks++;
    const [a, b] = sim.bots;
    const r = sim.radius;
    sum0 += Math.min(1, Math.hypot(a.x, a.y) / r);
    sum1 += Math.min(1, Math.hypot(b.x, b.y) / r);
  }
  return {
    winner: sim.winner,
    alive: [sim.bots[0].outAt ?? RULES.duration, sim.bots[1].outAt ?? RULES.duration],
    edge: [sum0 / Math.max(1, ticks), sum1 / Math.max(1, ticks)],
  };
}

/** 1 for a win, 0.5 for a draw, 0 for a loss, from the point of view of seat `id`. */
export function outcomeFor(res: MatchResult, id: 0 | 1): number {
  return res.winner === null ? 0.5 : res.winner === id ? 1 : 0;
}

/** Weight of the shaping term. It keeps a win (>=1) above a draw (<=0.5+SHAPING) and a draw above a loss (<=SHAPING). */
export const SHAPING = 0.3;

/**
 * Training score: outcome plus SHAPING * (1 + opponentEdge - ownEdge) / 2, which lies in [0, 1].
 * The shaping term rewards keeping yourself central while pushing the opponent outwards, which is
 * what wins need. It is used only to rank candidates during training, never for reported results.
 */
export function scoreFor(res: MatchResult, id: 0 | 1): number {
  const opp = 1 - id;
  return outcomeFor(res, id) + (SHAPING * (1 + res.edge[opp] - res.edge[id])) / 2;
}
