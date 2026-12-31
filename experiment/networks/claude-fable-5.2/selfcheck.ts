// Plays a frozen bot against the four POLICIES bots with the OFFICIAL Simulation + networkPolicy.
//   node --import tsx competitors/claude-fable-5.2/selfcheck.ts --range final            (500 final seeds, both sides)
//   node --import tsx competitors/claude-fable-5.2/selfcheck.ts --range development --n 100 --bot trial_bot.json
// The final range must only be used after bot.json is frozen.
import * as fs from 'node:fs';
import * as path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createHash } from 'node:crypto';
import { Simulation, POLICIES, networkPolicy } from '../../src/simulation';

const arg = (name: string, def: string) => { const i = process.argv.indexOf('--' + name); return i >= 0 ? process.argv[i + 1] : def; };
const dir = path.dirname(fileURLToPath(import.meta.url));
const res = JSON.parse(fs.readFileSync(path.join(dir, '../../reservation.json'), 'utf8'));
const range = arg('range', 'development');
if (range !== 'final' && range !== 'development') throw Error('range must be final or development');
const [lo, hi] = res[range] as [number, number];
const n = Math.min(+arg('n', range === 'final' ? '500' : '100'), hi - lo + 1), offset = range === 'development' ? 5000 : 0;
const botFile = path.join(dir, arg('bot', 'bot.json'));
const text = fs.readFileSync(botFile, 'utf8');
const sha = createHash('sha256').update(text).digest('hex');
const bot = networkPolicy(JSON.parse(text));
console.log(`bot=${path.basename(botFile)} sha256=${sha} range=${range} seeds=${lo + offset}..${lo + offset + n - 1} (both sides)`);
const result: Record<string, { wins: number; draws: number; losses: number; points: number }> = {};
let tw = 0, td = 0, tl = 0;
for (const name of Object.keys(POLICIES)) {
  let w = 0, d = 0, l = 0;
  for (let s = 0; s < n; s++) for (const side of [0, 1]) {
    const sim = new Simulation(lo + offset + s, 2);
    const pol = side === 0 ? [bot, POLICIES[name]] : [POLICIES[name], bot];
    while (!sim.done) sim.step(pol);
    if (sim.winner === null) d++; else if (sim.winner === side) w++; else l++;
  }
  result[name] = { wins: w, draws: d, losses: l, points: w + d / 2 };
  tw += w; td += d; tl += l;
  console.log(`${name.padEnd(9)} W ${w}  D ${d}  L ${l}   points ${(w + d / 2)}/${2 * n}`);
}
console.log(`TOTAL     W ${tw}  D ${td}  L ${tl}   points ${tw + td / 2}/${8 * n}`);
const outName = arg('out', '');
if (outName) fs.writeFileSync(path.join(dir, outName), JSON.stringify({ bot: path.basename(botFile), sha256: sha, range, firstSeed: lo + offset, seeds: n, sides: 2, result, total: { wins: tw, draws: td, losses: tl } }, null, 1));
