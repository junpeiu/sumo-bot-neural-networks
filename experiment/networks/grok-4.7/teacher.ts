import { clamp, type Action } from '../../src/simulation.ts';

function steer(sin: number, cos: number, throttle = 1): Action {
  const turn = clamp(Math.atan2(sin, cos) * 1.45);
  const drive = throttle * Math.max(0.05, cos);
  return [clamp(drive - turn), clamp(drive + turn)];
}

function mix(a: Action, b: Action, t: number): Action {
  const u = clamp(t, 0, 1);
  return [clamp(a[0] * (1 - u) + b[0] * u), clamp(a[1] * (1 - u) + b[1] * u)];
}

function tank(left: number, right: number): Action {
  return [clamp(left), clamp(right)];
}

/** Instantaneous sumo teacher. Used only to generate imitation targets. */
export function teacherPolicy(o: readonly number[]): Action {
  const fwd = o[0], spin = o[2];
  const edge = o[3];
  const cSin = o[4], cCos = o[5];
  const dist = o[6];
  const oSin = o[7], oCos = o[8];
  const relF = o[9], relS = o[10];
  const hSin = o[11], hCos = o[12];
  const ring = o[13];
  const tRem = o[14];
  const time = (1 - tRem) * 45;
  const myR = Math.max(0, (ring - edge) * 5);

  const oppX = -myR * cCos + 10 * dist * oCos;
  const oppY = -myR * cSin + 10 * dist * oSin;
  const oppR = Math.hypot(oppX, oppY);

  const shrinking = time >= 30;
  const late = time >= 34;
  const contact = dist < 0.105;
  const panicEdge = shrinking ? 0.115 : 0.09;
  const cautionEdge = shrinking ? 0.20 : 0.155;

  const centreAct = steer(cSin, cCos, 1);
  const faceAct = steer(oSin, oCos, oCos > 0.2 ? 1 : 0.25);

  const look = contact ? 0.08 : 0.28;
  const px = 10 * dist * oCos + 10 * relF * look;
  const py = 10 * dist * oSin + 10 * relS * look;
  const pDist = Math.hypot(px, py) || 1e-6;
  const pSin = py / pDist, pCos = px / pDist;
  const chaseAct = steer(pSin, pCos, pCos > 0.1 ? 1 : 0.3);

  const facingUs = hCos * (-oCos) + hSin * (-oSin);
  const weInside = myR + 0.12 < oppR;
  const theyInside = oppR + 0.12 < myR;
  const aligned = oCos > 0.78 && Math.abs(oSin) < 0.42;
  const closing = relF < -0.02 || (fwd > 0.08 && oCos > 0.6);

  if (edge < panicEdge) {
    if (aligned && contact && weInside && oppR > myR + 0.25) return tank(1, 1);
    return centreAct;
  }

  if (edge < cautionEdge) {
    if (aligned && (contact || dist < 0.14) && weInside) {
      return mix(tank(1, 1), centreAct, 0.22);
    }
    if (theyInside && contact) {
      const side = oSin >= 0 ? 1 : -1;
      return mix(steer(clamp(cSin + side * 0.55), cCos, 0.9), centreAct, 0.45);
    }
    return mix(centreAct, chaseAct, edge < panicEdge + 0.04 ? 0.15 : 0.38);
  }

  if (!contact && dist < 0.24 && oCos > 0.55 && facingUs > 0.25 && closing && edge > 0.26 && !late) {
    const side = oSin >= 0.02 ? -1 : oSin <= -0.02 ? 1 : (cSin >= 0 ? 1 : -1);
    const dodge = tank(side > 0 ? 1 : -0.35, side > 0 ? -0.35 : 1);
    return mix(dodge, centreAct, myR > 3.3 ? 0.3 : 0.08);
  }

  if (contact) {
    if (weInside && aligned) return tank(1, 1);
    if (weInside) {
      const push = steer(oSin, oCos, 1);
      return mix(push, tank(1, 1), 0.55);
    }
    if (theyInside || myR > oppR) {
      const side = (Math.abs(oSin) > 0.05 ? Math.sign(oSin) : (spin >= 0 ? 1 : -1));
      const walk = tank(side > 0 ? 1 : -0.7, side > 0 ? -0.7 : 1);
      return mix(walk, centreAct, 0.25);
    }
    const grind = steer(oSin, Math.max(oCos, 0.35), 1);
    const twist = Math.abs(oSin) < 0.12 ? (cSin >= 0 ? 0.18 : -0.18) : 0;
    return tank(grind[0] - twist, grind[1] + twist);
  }

  if (late) {
    if (myR > 0.95 && !aligned) return mix(centreAct, chaseAct, 0.5);
    return chaseAct;
  }

  if (shrinking && myR > ring * 5 * 0.55 && !aligned) {
    return mix(centreAct, chaseAct, 0.42);
  }

  if (oCos < 0.35) return faceAct;
  return chaseAct;
}

export function mirrorObs(o: readonly number[]): number[] {
  const m = o.slice();
  m[1] = -m[1];
  m[2] = -m[2];
  m[4] = -m[4];
  m[7] = -m[7];
  m[10] = -m[10];
  m[11] = -m[11];
  return m;
}

export function mirrorAct(a: Action): Action {
  return [a[1], a[0]];
}
