import { clamp, type Action, type Policy } from '../../src/simulation.ts';

export const PARAM_NAMES = [
  'edge', 'panic', 'pred', 'turnGain', 'orbitDist', 'orbitMix',
  'dodgeDist', 'dodgeEdge', 'pushInside', 'lateTime', 'centreLate',
  'contactPush', 'faceMin', 'throttle', 'spinContact',
] as const;

export type Params = number[];

export const DEFAULT_PARAMS: Params = [
  0.18, 0.10, 0.25, 1.35, 0.23, 0.0,
  0.20, 0.26, 0.12, 0.45, 0.35,
  0.85, 0.15, 1.0, 0.0,
];

function steer(sin: number, cos: number, gain: number, throttle: number, faceMin: number): Action {
  const turn = clamp(Math.atan2(sin, cos) * gain);
  const drive = throttle * Math.max(faceMin, cos);
  return [clamp(drive - turn), clamp(drive + turn)];
}

export function policyFromParams(p: Params): Policy {
  return (o) => {
    const edge = o[3], cSin = o[4], cCos = o[5];
    const dist = o[6], oSin = o[7], oCos = o[8];
    const relF = o[9], relS = o[10];
    const hSin = o[11], hCos = o[12];
    const ring = o[13], tRem = o[14];
    const time = (1 - tRem) * 45;
    const myR = Math.max(0, (ring - edge) * 5);
    const oppX = -myR * cCos + 10 * dist * oCos;
    const oppY = -myR * cSin + 10 * dist * oSin;
    const oppR = Math.hypot(oppX, oppY);
    const gain = p[3], faceMin = p[12], throttle = p[13];

    if (edge < p[1]) return steer(cSin, cCos, gain, 1, 0.05);
    if (edge < p[0]) {
      if (myR + p[8] < oppR && oCos > 0.7 && dist < 0.14) return [1, 1];
      return steer(cSin, cCos, gain, 1, 0.08);
    }

    const look = p[2];
    const px = 10 * dist * oCos + 10 * relF * look;
    const py = 10 * dist * oSin + 10 * relS * look;
    const pd = Math.hypot(px, py) || 1e-6;
    const pSin = py / pd, pCos = px / pd;

    const facingUs = hCos * (-oCos) + hSin * (-oSin);
    if (dist < p[6] && oCos > 0.5 && facingUs > 0.3 && edge > p[7] && time < 32) {
      const side = oSin >= 0 ? -1 : 1;
      return [clamp(side > 0 ? throttle : -0.2), clamp(side > 0 ? -0.2 : throttle)];
    }

    if (dist < 0.11) {
      if (myR + p[8] < oppR && oCos > 0.55) return [p[11], p[11]];
      if (p[14] !== 0 && myR > oppR + 0.05) {
        const side = oSin >= 0 ? 1 : -1;
        return [clamp(side * p[14]), clamp(-side * p[14])];
      }
    }

    if (tRem < p[9] && myR > 1.0) {
      const a = steer(pSin, pCos, gain, throttle, faceMin);
      const c = steer(cSin, cCos, gain, 1, 0.05);
      const m = p[10];
      return [clamp(a[0] * (1 - m) + c[0] * m), clamp(a[1] * (1 - m) + c[1] * m)];
    }

    if (p[5] > 0 && dist > p[4] && tRem > 0.5 && edge > p[0] + 0.05) {
      const orbitSin = cCos, orbitCos = -cSin; // tangent-ish using centre frame
      const orb = steer(orbitSin, orbitCos, gain, throttle * 0.8, faceMin);
      const ch = steer(pSin, pCos, gain, throttle, faceMin);
      const m = p[5];
      return [clamp(ch[0] * (1 - m) + orb[0] * m), clamp(ch[1] * (1 - m) + orb[1] * m)];
    }

    return steer(pSin, pCos, gain, throttle, faceMin);
  };
}

export const BOUNDS: [number, number][] = [
  [0.08, 0.32], // edge
  [0.04, 0.18], // panic
  [0.0, 0.6],   // pred
  [0.6, 2.2],   // turnGain
  [0.12, 0.40], // orbitDist
  [0.0, 0.9],   // orbitMix
  [0.10, 0.30], // dodgeDist
  [0.16, 0.40], // dodgeEdge
  [0.0, 0.40],  // pushInside
  [0.15, 0.70], // lateTime
  [0.0, 0.8],   // centreLate
  [0.4, 1.0],   // contactPush
  [0.0, 0.5],   // faceMin
  [0.5, 1.0],   // throttle
  [-1.0, 1.0],  // spinContact
];

export function clipParams(p: Params): Params {
  return p.map((v, i) => Math.max(BOUNDS[i][0], Math.min(BOUNDS[i][1], v)));
}
