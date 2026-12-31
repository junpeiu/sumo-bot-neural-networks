// Analysis only (not used in training): can simple scripted ideas beat the practice bots?
import { playMatch, PRACTICE, type Pol } from './lib.ts';
const clamp = (n: number) => Math.max(-1, Math.min(1, n));
const steer = (s: number, c: number, th = 1): [number, number] => { const t = clamp(Math.atan2(s, c) * 1.25); const d = th * Math.max(0, c); return [clamp(d - t), clamp(d + t)]; };
const ideas: Record<string, Pol> = {
  charger: o => steer(o[7], o[8]),
  // charge but aim slightly off-centre to hit the opponent's side
  offset20: o => { const b = Math.atan2(o[7], o[8]) + 0.35 * Math.sign(o[7] || 1); return steer(Math.sin(b), Math.cos(b)); },
  // matador: drift toward the edge, dodge sideways when the opponent is close and fast
  matador: o => { if (o[6] < 0.12 && o[9] < -0.2) return steer(o[8] > 0 ? 1 : -1, 0); if (o[3] > 0.15) return steer(-o[4], -o[5], 0.6); return steer(o[7], o[8], 0); },
  // push only when aligned, otherwise spin to face
  aligned: o => { const b = Math.atan2(o[7], o[8]); return Math.abs(b) < 0.2 ? [1, 1] : steer(o[7], o[8], 0); },
  // guard centre then charge
  centreCharge: o => (o[3] < 0.35 ? steer(o[4], o[5]) : steer(o[7], o[8])),
};
for (const [n, p] of Object.entries(ideas)) {
  const row: string[] = [];
  for (const opp of ['Dummy', 'Charger', 'Circler', 'Guardian']) {
    let w = 0, d = 0, l = 0;
    for (let k = 0; k < 100; k++) for (const side of [0, 1]) { const r = side === 0 ? playMatch(2410000000 + k, p, PRACTICE[opp]) : playMatch(2410000000 + k, PRACTICE[opp], p); if (r.winner === side) w++; else if (r.winner === -1) d++; else l++; }
    row.push(`${opp} ${w}/${d}/${l}`);
  }
  console.log(n.padEnd(12), row.join('  '));
}
