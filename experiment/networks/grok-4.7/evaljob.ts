import { POLICIES, type Network, type Policy } from '../../src/simulation.ts';
import { FastNet } from './fastnn.ts';
import { playBothSides, netPolicy } from './match.ts';

export type HofEntry = { net: Network };

export type EvalJob = {
  net: Network;
  practiceSeeds: number[];
  hofSeeds: number[];
  hof: Network[];
  practiceWeight: number;
  hofWeight: number;
};

export type EvalResult = {
  fitness: number;
  wins: number;
  draws: number;
  losses: number;
  practice: Record<string, { w: number; d: number; l: number }>;
};

export function evaluateJob(job: EvalJob): EvalResult {
  const me = netPolicy(FastNet.fromJSON(job.net));
  let fitness = 0, wins = 0, draws = 0, losses = 0;
  const practice: Record<string, { w: number; d: number; l: number }> = {};
  for (const name of ['Dummy', 'Charger', 'Circler', 'Guardian'] as const) {
    practice[name] = { w: 0, d: 0, l: 0 };
    const opp = POLICIES[name];
    for (const seed of job.practiceSeeds) {
      const r = playBothSides(me, opp, seed);
      wins += r.wins; draws += r.draws; losses += r.losses;
      practice[name].w += r.wins; practice[name].d += r.draws; practice[name].l += r.losses;
      const nameWeight = name === 'Dummy' ? 2.6 : name === 'Circler' ? 1.7 : name === 'Guardian' ? 1.55 : 1.25;
      fitness += job.practiceWeight * nameWeight * (r.wins + 0.08 * r.draws - 1.45 * r.losses);
      fitness += 0.04 * r.score;
      if (name === 'Dummy' && r.losses > 0) fitness -= 40 * r.losses;
      if ((name === 'Circler' || name === 'Guardian') && r.draws > 0) fitness -= 0.12 * r.draws;
    }
  }
  for (const raw of job.hof) {
    const opp: Policy = netPolicy(FastNet.fromJSON(raw));
    for (const seed of job.hofSeeds) {
      const r = playBothSides(me, opp, seed);
      wins += r.wins; draws += r.draws; losses += r.losses;
      fitness += job.hofWeight * (r.wins + 0.12 * r.draws - 1.25 * r.losses);
      fitness += 0.03 * r.score;
    }
  }
  return { fitness, wins, draws, losses, practice };
}
