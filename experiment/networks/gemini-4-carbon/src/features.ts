import { clamp } from '../../../src/simulation.ts';

export const CRITIC_DIM = 27;

/**
 * Archetype reward profiles for our co-evolving multi-agent league.
 * All agents are pure 15-sensor tanh MLPs trained from random weights.
 * - Apex (0): Main tournament generalist. Balanced knockout aggression, flank control, and ring safety.
 * - Brawler (1): Relentless high-momentum charger / T-bone striker.
 * - Matador (2): Evasive counter-puncher / stalemate breaker / flanker.
 * - Anchor (3): Center-dominant counter-shover & shrinking-ring specialist.
 */
export type ArchetypeId = 0 | 1 | 2 | 3;
export const ARCHETYPE_NAMES = ['Apex', 'Brawler', 'Matador', 'Anchor'] as const;

export interface StepGeometry {
  R: number;
  dSelf: number;
  dEnemy: number;
  selfNormR: number;
  enemyNormR: number;
  radialAdv: number;
  dist: number;
  vSelfOut: number;
  vEnemyOut: number;
  closingSpeed: number;
  ourFacingEnemy: number;
  enemyFacingUs: number;
  inContact: number;
}

export function extractStepGeometry(obs: ArrayLike<number>): StepGeometry {
  const R = Math.max(1.75, obs[13] * 5.0);
  const dSelf = Math.max(0, (obs[13] - obs[3]) * 5.0);
  const dist = Math.max(0, obs[6] * 10.0);

  const ex = -dSelf * obs[5] + dist * obs[8];
  const ey = -dSelf * obs[4] + dist * obs[7];
  const dEnemy = Math.hypot(ex, ey);

  const selfNormR = clamp(dSelf / R, 0, 1.2);
  const enemyNormR = clamp(dEnemy / R, 0, 1.2);
  const radialAdv = enemyNormR - selfNormR;

  const vxSelf = 5.0 * obs[0];
  const vySelf = 5.0 * obs[1];
  const vSelfOut = dSelf > 1e-6 ? -vxSelf * obs[5] - vySelf * obs[4] : 0;

  const vxEnemy = vxSelf + 10.0 * obs[9];
  const vyEnemy = vySelf + 10.0 * obs[10];
  const vEnemyOut = dEnemy > 1e-6 ? (vxEnemy * ex + vyEnemy * ey) / dEnemy : 0;

  const relVx = 10.0 * obs[9];
  const relVy = 10.0 * obs[10];
  const closingSpeed = -(relVx * obs[8] + relVy * obs[7]);

  const ourFacingEnemy = obs[8];
  const enemyFacingUs = -(obs[8] * obs[12] + obs[7] * obs[11]);
  const inContact = dist < 0.92 ? 1.0 : 0.0;

  return {
    R,
    dSelf,
    dEnemy,
    selfNormR,
    enemyNormR,
    radialAdv,
    dist,
    vSelfOut,
    vEnemyOut,
    closingSpeed,
    ourFacingEnemy,
    enemyFacingUs,
    inContact,
  };
}

function stoppingDistance(vOut: number): number {
  if (vOut <= 0) return 0;
  return (vOut - 5.0 * Math.log(1.0 + vOut / 5.0)) / 2.4;
}

export function buildCriticFeaturesInto(obs: ArrayLike<number>, dst: Float64Array, dstOffset: number): StepGeometry {
  for (let i = 0; i < 15; i++) dst[dstOffset + i] = obs[i];
  const g = extractStepGeometry(obs);

  const selfStop = stoppingDistance(g.vSelfOut);
  const enemyStop = stoppingDistance(g.vEnemyOut);
  const selfStopMargin = clamp((g.R - g.dSelf - selfStop) / 2.5, -1, 1);
  const enemyStopMargin = clamp((g.R - g.dEnemy - enemyStop) / 2.5, -1, 1);

  dst[dstOffset + 15] = clamp(g.selfNormR * 2 - 1, -1, 1);
  dst[dstOffset + 16] = clamp(g.enemyNormR * 2 - 1, -1, 1);
  dst[dstOffset + 17] = clamp(g.radialAdv, -1, 1);
  dst[dstOffset + 18] = clamp(g.vSelfOut / 5.0, -1, 1);
  dst[dstOffset + 19] = clamp(g.vEnemyOut / 5.0, -1, 1);
  dst[dstOffset + 20] = selfStopMargin;
  dst[dstOffset + 21] = enemyStopMargin;
  dst[dstOffset + 22] = g.inContact;
  dst[dstOffset + 23] = clamp(g.enemyFacingUs, -1, 1);
  dst[dstOffset + 24] = clamp((g.ourFacingEnemy - g.enemyFacingUs) * 0.5, -1, 1);
  dst[dstOffset + 25] = clamp(g.closingSpeed / 10.0, -1, 1);
  dst[dstOffset + 26] = obs[14] < 1.0 / 3.0 ? 1.0 : -1.0;

  return g;
}

export function mirrorCriticFeaturesInto(
  src: ArrayLike<number>,
  srcOffset: number,
  dst: Float64Array,
  dstOffset: number,
): void {
  for (let i = 0; i < CRITIC_DIM; i++) dst[dstOffset + i] = src[srcOffset + i];
  dst[dstOffset + 1] = -dst[dstOffset + 1];
  dst[dstOffset + 2] = -dst[dstOffset + 2];
  dst[dstOffset + 4] = -dst[dstOffset + 4];
  dst[dstOffset + 7] = -dst[dstOffset + 7];
  dst[dstOffset + 10] = -dst[dstOffset + 10];
  dst[dstOffset + 11] = -dst[dstOffset + 11];
}

/**
 * Policy-invariant potential Phi(s) with ZERO artificial center-gluing barrier:
 * - Self cliff danger only activates near the actual boundary (selfNormR > 0.62), allowing free hunting inside the ring.
 * - Engagement term (-dist) smoothly guides separated bots into contact.
 * - Enemy outward danger + flank orientation rewards maneuvering behind/beside the opponent and driving them out.
 */
export function computePotential(g: StepGeometry, archetype: ArchetypeId): number {
  const enemyDanger = g.enemyNormR * g.enemyNormR;
  const cliffExcess = Math.max(0, g.selfNormR - 0.62) / 0.38;
  const selfCliffDanger = cliffExcess * cliffExcess;
  const engage = -clamp((g.dist - 0.86) / 6.0, 0, 1.2);
  const proximityFactor = Math.exp(-Math.max(0, g.dist - 0.86) * 0.8);
  const flank = proximityFactor * (0.55 * g.ourFacingEnemy - 0.45 * g.enemyFacingUs);
  const outwardPush = proximityFactor * clamp(g.vEnemyOut / 4.0, -0.5, 1.0);

  switch (archetype) {
    case 0: // Apex
      return 0.50 * enemyDanger - 0.42 * selfCliffDanger + 0.18 * engage + 0.18 * flank + 0.15 * outwardPush;
    case 1: // Brawler
      return 0.60 * enemyDanger - 0.30 * selfCliffDanger + 0.28 * engage + 0.14 * flank + 0.22 * outwardPush;
    case 2: // Matador
      return 0.48 * enemyDanger - 0.45 * selfCliffDanger + 0.14 * engage + 0.30 * flank + 0.16 * outwardPush;
    case 3: // Anchor
      return (
        0.45 * enemyDanger -
        0.45 * selfCliffDanger -
        0.15 * g.selfNormR * g.selfNormR +
        0.12 * engage +
        0.20 * flank
      );
  }
}

export function computeStepAuxiliaryReward(g: StepGeometry, archetype: ArchetypeId): number {
  // Judo/Sumo "shido" passivity penalty ONLY when separated and neither closing nor engaged
  const passiveStall = g.dist > 1.15 && g.closingSpeed < 0.25 ? -0.0014 : 0.0;
  // Active outward shove reward in contact
  const contactShove = g.inContact > 0 && g.vEnemyOut > 0.2 ? 0.0012 * clamp(g.vEnemyOut / 3.0, 0, 1) : 0.0;

  switch (archetype) {
    case 0: // Apex: time urgency + anti-passivity + clean contact shove
      return -0.0005 + passiveStall + contactShove;
    case 1: // Brawler: high aggression
      return -0.0007 + 1.2 * passiveStall + 1.5 * contactShove;
    case 2: // Matador: penalize static nose-to-nose lock, reward flanking hits
      {
        const noseLock =
          g.inContact > 0 && g.ourFacingEnemy > 0.75 && g.enemyFacingUs > 0.75 && Math.abs(g.vEnemyOut) < 0.25;
        const flankHit = g.inContact > 0 && g.ourFacingEnemy > 0.6 && g.enemyFacingUs < 0.35;
        return -0.0005 + passiveStall + contactShove - (noseLock ? 0.0022 : 0) + (flankHit ? 0.0025 : 0);
      }
    case 3: // Anchor: inside radial advantage + anti-flank
      return -0.0004 + 0.8 * passiveStall + contactShove + 0.0005 * clamp(g.radialAdv, -0.5, 0.5);
  }
}

export function computeTerminalReward(
  won: boolean,
  lost: boolean,
  timeRemainingFrac: number,
  archetype: ArchetypeId,
): number {
  if (won) {
    const speedBonus = archetype === 1 ? 0.75 : archetype === 3 ? 0.45 : 0.60;
    return 1.0 + speedBonus * timeRemainingFrac;
  }
  if (lost) {
    return -1.0 - 0.15 * timeRemainingFrac;
  }
  // Draw is distinctly undesirable so bots push for clean knockouts
  return archetype === 1 ? -0.45 : -0.35;
}
