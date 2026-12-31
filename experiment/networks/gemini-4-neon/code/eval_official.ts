// Official verification & self-check evaluator using src/simulation.ts directly.
// Run with: ./node_modules/.bin/tsx competitors/gemini-4-neon/code/eval_official.ts --bot ... --split dev|final --count 500
import crypto from 'node:crypto';
import fs from 'node:fs';
import { POLICIES, Simulation, networkPolicy, type Network } from '../../../src/simulation';

const args = process.argv.slice(2);
const get = (k: string, def?: string) => {
  const i = args.indexOf(`--${k}`);
  return i >= 0 && i + 1 < args.length ? args[i + 1] : def;
};

const botPath = get('bot', 'competitors/gemini-4-neon/bot.json')!;
const split = get('split', 'dev')!;
const count = Number(get('count', '100'));
const offset = Number(get('offset', '0'));

if (split !== 'dev' && split !== 'development' && split !== 'final' && split !== 'training') {
  throw new Error(`Invalid split: ${split}`);
}
if (split === 'final' && args.indexOf('--confirm-frozen') < 0) {
  throw new Error('Refusing to touch final seeds without --confirm-frozen flag!');
}

const resv = JSON.parse(fs.readFileSync('reservation.json', 'utf8')) as Record<string, [number, number]>;
const key = split === 'dev' ? 'development' : split;
const [start, end] = resv[key];
const seedStart = start + offset;
const seedEnd = Math.min(end, seedStart + count - 1);
const nSeeds = seedEnd - seedStart + 1;

const raw = fs.readFileSync(botPath);
const sha256 = crypto.createHash('sha256').update(raw).digest('hex');
const json = JSON.parse(raw.toString('utf8')) as Network;

// Strictly verify plain dense network rules
if (json.memory !== undefined || json.recovery !== undefined || json.opening_selector !== undefined) {
  throw new Error('Bot must be a plain dense network without memory/recovery/opening_selector!');
}
const keys = Object.keys(json);
if (keys.length !== 1 || keys[0] !== 'layers') {
  throw new Error(`Unexpected top-level keys in bot.json: ${keys.join(', ')}`);
}
const arch = [json.layers[0].weights[0].length, ...json.layers.map((l) => l.biases.length)];
let totalWeights = 0;
let totalBiases = 0;
for (const l of json.layers) {
  for (const r of l.weights) totalWeights += r.length;
  totalBiases += l.biases.length;
}
const pol = networkPolicy(json);
console.log(`Bot: ${botPath}`);
console.log(`SHA-256: ${sha256}`);
console.log(`Arch: ${arch.join('-')} (${json.layers.length} layers, ${totalWeights} weights, ${totalBiases} biases)`);
console.log(`Split: ${key} seeds [${seedStart}..${seedEnd}] (${nSeeds} seeds x 2 sides = ${nSeeds * 2} games/opponent)`);
console.log('');

let totalPts = 0;
let totalGames = 0;
let totalW = 0, totalD = 0, totalL = 0;

for (const name of Object.keys(POLICIES)) {
  const opp = POLICIES[name];
  let w = 0, d = 0, l = 0, ticks = 0, s0W = 0, s1W = 0, simOut = 0, timeOut = 0;
  for (let s = seedStart; s <= seedEnd; s++) {
    // Side 0
    const sim0 = new Simulation(s, 2);
    while (!sim0.done) sim0.step([pol, opp]);
    ticks += sim0.tick;
    if (sim0.winner === 0) { w++; s0W++; }
    else if (sim0.winner === 1) l++;
    else { d++; if (sim0.reason === 'Simultaneous ring-out') simOut++; else timeOut++; }

    // Side 1
    const sim1 = new Simulation(s, 2);
    while (!sim1.done) sim1.step([opp, pol]);
    ticks += sim1.tick;
    if (sim1.winner === 1) { w++; s1W++; }
    else if (sim1.winner === 0) l++;
    else { d++; if (sim1.reason === 'Simultaneous ring-out') simOut++; else timeOut++; }
  }
  const g = nSeeds * 2;
  const pts = w + 0.5 * d;
  totalPts += pts; totalGames += g;
  totalW += w; totalD += d; totalL += l;
  console.log(
    `vs ${name.padEnd(10)}: ${w}W-${d}D-${l}L (${((pts / g) * 100).toFixed(2)}%, ${pts.toFixed(1)}/${g}) | side0=${s0W}W side1=${s1W}W | avgTicks=${Math.round(ticks / g)} | simOut=${simOut} timeOut=${timeOut}`,
  );
}
console.log('');
console.log(
  `OVERALL: ${totalW}W-${totalD}D-${totalL}L (${((totalPts / totalGames) * 100).toFixed(2)}%, ${totalPts.toFixed(1)}/${totalGames})`,
);
