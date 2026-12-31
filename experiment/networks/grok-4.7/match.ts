import { Simulation, POLICIES, type Policy } from '../../src/simulation.ts';
import type { FastNet } from './fastnn.ts';

export type MatchResult = {
  winner: number | null;
  ticks: number;
  reason: string;
  myOut: boolean;
  oppOut: boolean;
};

export function netPolicy(net: FastNet): Policy {
  return obs => net.act(obs);
}

export function playMatch(a: Policy, b: Policy, seed: number): MatchResult {
  const sim = new Simulation(seed);
  while (!sim.done) sim.step([a, b]);
  return {
    winner: sim.winner,
    ticks: sim.tick,
    reason: sim.reason,
    myOut: !sim.bots[0].alive,
    oppOut: !sim.bots[1].alive,
  };
}

export function scoreFor(result: MatchResult, me: 0 | 1): number {
  if (result.winner === me) {
    const remain = 1 - result.ticks / (45 * 60);
    return 1 + 0.25 * remain;
  }
  if (result.winner === 1 - me) {
    const survived = result.ticks / (45 * 60);
    return -1 + 0.15 * survived;
  }
  return 0.05;
}

export function playBothSides(me: Policy, opp: Policy, seed: number): { score: number; wins: number; draws: number; losses: number } {
  const r0 = playMatch(me, opp, seed);
  const r1 = playMatch(opp, me, seed);
  let wins = 0, draws = 0, losses = 0, score = 0;
  const s0 = scoreFor(r0, 0);
  const s1 = scoreFor(r1, 1);
  score += s0 + s1;
  if (r0.winner === 0) wins++; else if (r0.winner === 1) losses++; else draws++;
  if (r1.winner === 1) wins++; else if (r1.winner === 0) losses++; else draws++;
  return { score, wins, draws, losses };
}

export const PRACTICE = ['Dummy', 'Charger', 'Circler', 'Guardian'] as const;

export function evalVsPractice(me: Policy, seeds: number[]): {
  score: number; wins: number; draws: number; losses: number; byBot: Record<string, { w: number; d: number; l: number }>;
} {
  let score = 0, wins = 0, draws = 0, losses = 0;
  const byBot: Record<string, { w: number; d: number; l: number }> = {};
  for (const name of PRACTICE) {
    byBot[name] = { w: 0, d: 0, l: 0 };
    const opp = POLICIES[name];
    for (const seed of seeds) {
      const r = playBothSides(me, opp, seed);
      score += r.score; wins += r.wins; draws += r.draws; losses += r.losses;
      byBot[name].w += r.wins; byBot[name].d += r.draws; byBot[name].l += r.losses;
    }
  }
  return { score, wins, draws, losses, byBot };
}
