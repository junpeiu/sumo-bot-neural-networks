import { Simulation, POLICIES, type Policy } from '../../../src/simulation.ts';
import { assertNotForbidden } from './seeds.ts';

export interface MatchOutcome {
  score: number; // 1 = win, 0.5 = draw, 0 = loss
  won: boolean;
  draw: boolean;
  lost: boolean;
  ticks: number;
  reason: string;
}

export interface SeriesResult {
  opponent: string;
  games: number;
  wins: number;
  draws: number;
  losses: number;
  points: number;
  winRate: number;
  scoreRate: number;
  avgSeconds: number;
}

export function playSingleMatch(candidate: Policy, opponent: Policy, seed: number, candidateSide: 0 | 1): MatchOutcome {
  assertNotForbidden(seed);
  const sim = new Simulation(seed, 2);
  const policies: Policy[] = candidateSide === 0 ? [candidate, opponent] : [opponent, candidate];
  while (!sim.done) {
    sim.step(policies);
  }
  const won = sim.winner === candidateSide;
  const draw = sim.winner === null;
  const lost = !won && !draw;
  return {
    score: won ? 1.0 : draw ? 0.5 : 0.0,
    won,
    draw,
    lost,
    ticks: sim.tick,
    reason: sim.reason,
  };
}

export function evaluateSeriesBothSides(
  candidate: Policy,
  opponent: Policy,
  opponentName: string,
  seeds: readonly number[],
): SeriesResult {
  let wins = 0;
  let draws = 0;
  let losses = 0;
  let totalTicks = 0;
  for (const seed of seeds) {
    for (const side of [0, 1] as const) {
      const res = playSingleMatch(candidate, opponent, seed, side);
      if (res.won) wins++;
      else if (res.draw) draws++;
      else losses++;
      totalTicks += res.ticks;
    }
  }
  const games = seeds.length * 2;
  const points = wins + 0.5 * draws;
  return {
    opponent: opponentName,
    games,
    wins,
    draws,
    losses,
    points,
    winRate: wins / games,
    scoreRate: points / games,
    avgSeconds: totalTicks / games / 60,
  };
}

export function evaluateAgainstPracticePolicies(candidate: Policy, seeds: readonly number[]): {
  byOpponent: SeriesResult[];
  totalGames: number;
  totalPoints: number;
  overallScoreRate: number;
  totalWins: number;
  totalDraws: number;
  totalLosses: number;
} {
  const byOpponent: SeriesResult[] = [];
  for (const [name, oppPolicy] of Object.entries(POLICIES)) {
    byOpponent.push(evaluateSeriesBothSides(candidate, oppPolicy, name, seeds));
  }
  const totalGames = byOpponent.reduce((s, r) => s + r.games, 0);
  const totalPoints = byOpponent.reduce((s, r) => s + r.points, 0);
  const totalWins = byOpponent.reduce((s, r) => s + r.wins, 0);
  const totalDraws = byOpponent.reduce((s, r) => s + r.draws, 0);
  const totalLosses = byOpponent.reduce((s, r) => s + r.losses, 0);
  return {
    byOpponent,
    totalGames,
    totalPoints,
    overallScoreRate: totalPoints / totalGames,
    totalWins,
    totalDraws,
    totalLosses,
  };
}
