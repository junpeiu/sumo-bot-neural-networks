import { Rng, scale, width, type Genome } from './network.ts';
import { burstNetwork } from './bursts.ts';

// A lower-dimensional search space for opening manoeuvres. Its decoder
// expands parameter ties into the same two plain dense layers as the other
// networks. Both the optimiser and its initial sparring pool sample new
// random coefficients. The arena only receives the expanded network.
const sig = (z: number) => (1 + Math.tanh(z)) / 2;
export function randomTactic(rng: Rng): Genome {
  return { pairs: -1, genes: Array.from({length: 49}, () => rng.normal()) };
}
export function material(raw: Genome): Genome {
  if (raw.pairs === -2) return burstNetwork(raw);
  if (raw.pairs !== -1) return raw;
  const a = raw.genes, pairs = 8;
  const g = new Array(pairs * width + 2).fill(0);
  let dBias = 0, tBias = a[13] * 1.5;
  function unit(i: number, w: { [sensor: number]: number }, b: number, d: number, t: number, c: number) {
    const k = i * width;
    for (const [s, v] of Object.entries(w)) g[k + Number(s)] = v / scale[Number(s)];
    g[k + 15] = b; g[k + 16] = d; g[k + 17] = t; g[k + 18] = c;
  }
  const steering = 3 + 34 * sig(a[0]), damping = 0.02 + 0.26 * sig(a[1]);
  const carrier = 24;
  unit(0, { 0: a[2]*1.5/carrier, 1: a[3]*5/carrier, 2: 10*steering*damping/carrier,
    3: a[4]*2/carrier, 4: a[5]*3/carrier, 5: a[6]*2/carrier, 6: a[7]*3/carrier,
    7: -steering/carrier, 8: (2+a[8]*2)/carrier, 9: a[9]*2/carrier,
    10: a[10]*9/carrier, 11: a[11]*4/carrier, 12: a[12]/carrier },
    (2.4+a[14]*2.5)/carrier, carrier, carrier, 0);
  function gate(i: number, w: { [sensor: number]: number }, b: number, drive: number, steer: number) {
    unit(i, w, b, drive/2, 0, steer/2);
    dBias += drive/2; tBias += steer/2;
  }
  // Close, distant and opening-time gates can each reverse or offset the
  // initial charge. The two range thresholds evolve independently.
  const far = 20 + 40*sig(a[15]);
  gate(1, {6:far, 9:a[16]*2}, -far*(0.16+0.30*sig(a[17])), a[18]*4, a[19]*8);
  const near = 36 + 70*sig(a[20]);
  gate(2, {6:-near, 12:a[21]*1.5}, near*(0.095+0.13*sig(a[22])), a[23]*4, a[24]*6);
  const opening = 55 + 115*sig(a[25]);
  gate(3, {14:opening}, -opening*(1-(0.4+3.6*sig(a[26]))/45), a[27]*5, a[28]*7);
  // Learn different motor responses at the edge and with a target behind.
  const rim = 5 + 12*sig(a[29]);
  gate(4, {3:-rim, 5:-1.8+a[30], 0:a[31], 8:a[32]}, rim*(0.05+0.26*sig(a[33])),
    a[34]*4, a[35]*3);
  unit(5, {8: 2.5+a[36], 7: a[37]*4, 2:a[38]*3}, a[39], a[40]*2, a[41]*5, a[42]);
  // Structured lateral feedback is free to amplify or damp an offset ram.
  unit(6, {7: 3+a[43]*3, 11:a[44]*2, 10:a[45]*3}, 0, 0, a[46]*4, 0);
  unit(7, {4:3, 5:1.1, 3:-3}, 0.4, a[47]*2, a[48]*3, 0);
  g[pairs*width] = dBias; g[pairs*width+1] = tBias;
  return { pairs, genes: g };
}
