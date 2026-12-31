// Game-theoretic analysis utilities: Nash equilibrium via regret matching,
// Bradley-Terry Elo ratings, and worst-case/mean tournament scoring.

/**
 * Compute approximate symmetric Nash equilibrium of a zero-sum payoff matrix M
 * where M[i][j] is player i's expected score against player j (in [0, 1], M[i][j] + M[j][i] = 1).
 * Uses Hedge / regret matching over many iterations.
 */
export function solveNash(M: number[][], iters = 20000): number[] {
  const n = M.length;
  if (n === 0) return [];
  if (n === 1) return [1];
  const regSum = new Float64Array(n);
  const stratSum = new Float64Array(n);
  const strat = new Float64Array(n);

  for (let t = 0; t < iters; t++) {
    let posSum = 0;
    for (let i = 0; i < n; i++) {
      const r = regSum[i] > 0 ? regSum[i] : 0;
      strat[i] = r;
      posSum += r;
    }
    if (posSum > 0) {
      for (let i = 0; i < n; i++) strat[i] /= posSum;
    } else {
      for (let i = 0; i < n; i++) strat[i] = 1 / n;
    }

    // Linear weighting (CFR+) for faster convergence
    const w = t + 1;
    for (let i = 0; i < n; i++) stratSum[i] += w * strat[i];

    // Expected utility of each pure action against current strat
    let avgUtil = 0;
    const util = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      let u = 0;
      const row = M[i];
      for (let j = 0; j < n; j++) u += row[j] * strat[j];
      util[i] = u;
      avgUtil += strat[i] * u;
    }
    for (let i = 0; i < n; i++) {
      regSum[i] = Math.max(0, regSum[i] + (util[i] - avgUtil));
    }
  }

  let total = 0;
  for (let i = 0; i < n; i++) total += stratSum[i];
  const out = new Array<number>(n);
  for (let i = 0; i < n; i++) out[i] = total > 0 ? stratSum[i] / total : 1 / n;
  return out;
}

/**
 * Compute Bradley-Terry Elo ratings from score matrix M[i][j] in [0, 1]
 * (with uniform game count per pair). Anchored so index 0 has Elo anchorElo.
 */
export function computeElo(M: number[][], iters = 200, anchorIdx = 0, anchorElo = 1000): number[] {
  const n = M.length;
  if (n === 0) return [];
  const p = new Float64Array(n).fill(1.0);
  const eps = 1e-4; // tiny Laplace smoothing for 100% wins/losses
  for (let it = 0; it < iters; it++) {
    for (let i = 0; i < n; i++) {
      let wins = 0;
      let denom = 0;
      for (let j = 0; j < n; j++) {
        if (i === j) continue;
        wins += M[i][j] * (1 - 2 * eps) + eps;
        denom += 1 / (p[i] + p[j]);
      }
      p[i] = wins / denom;
    }
    const scale = p[anchorIdx] || 1;
    for (let i = 0; i < n; i++) p[i] /= scale;
  }
  const elo = new Array<number>(n);
  for (let i = 0; i < n; i++) elo[i] = anchorElo + 400 * Math.log10(Math.max(1e-9, p[i]));
  return elo;
}

/** Centered rank fitness transformation in [-0.5, 0.5] (Salimans et al. 2017). */
export function centeredRanks(values: Float64Array): Float64Array {
  const n = values.length;
  const idx = Array.from({ length: n }, (_, i) => i);
  idx.sort((a, b) => values[a] - values[b]);
  const out = new Float64Array(n);
  // Handle ties by average rank
  let i = 0;
  while (i < n) {
    let j = i;
    while (j + 1 < n && values[idx[j + 1]] === values[idx[i]]) j++;
    const avgRank = 0.5 * (i + j);
    const val = n > 1 ? avgRank / (n - 1) - 0.5 : 0;
    for (let k = i; k <= j; k++) out[idx[k]] = val;
    i = j + 1;
  }
  return out;
}
