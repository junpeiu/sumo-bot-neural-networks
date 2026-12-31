/** Plays bot.json in the official arena, both sides of each seed, against the four practice bots (one worker each).
 *  npx tsx selfcheck.ts --dev 50     development seeds, any time
 *  npx tsx selfcheck.ts --final      the 500 final seeds; refuses unless bot.json matches bot.sha256 */
import { Worker, isMainThread, workerData, parentPort } from 'node:worker_threads'; import { readFileSync, writeFileSync } from 'node:fs'; import { createHash } from 'node:crypto';
import { Simulation, POLICIES, networkPolicy } from '../../src/simulation.ts';
const dir = new URL('.', import.meta.url).pathname;
if (isMainThread) {
  const fin = process.argv.includes('--final'), di = process.argv.indexOf('--dev'), fi = process.argv.indexOf('--bot'), file = fi < 0 ? dir + 'bot.json' : process.argv[fi + 1], hash = createHash('sha256').update(readFileSync(file)).digest('hex');
  if (fin && (fi >= 0 || !readFileSync(dir + 'bot.sha256', 'utf8').startsWith(hash))) throw Error('bot.json is not frozen');
  if (!fin && di < 0) throw Error('use --dev N or --final');
  const [seed0, n] = fin ? [4191400000, 500] : [2549000000, +process.argv[di + 1]]; const res: any = { bot: hash, seeds: [seed0, seed0 + n - 1], games: {} };
  await Promise.all(Object.keys(POLICIES).map(name => new Promise<void>((ok, no) => new Worker(new URL(import.meta.url), { workerData: { name, file, seed0, n } }).on('message', m => { res.games[name] = m; ok(); }).on('error', no))));
  for (const k of Object.keys(POLICIES)) console.log(k.padEnd(9), JSON.stringify(res.games[k]));
  if (fin) writeFileSync(dir + 'selfcheck.json', JSON.stringify(res, null, 1)); console.log(hash);
} else {
  const { name, file, seed0, n } = workerData, bot = networkPolicy(JSON.parse(readFileSync(file, 'utf8'))), opp = POLICIES[name]; let wins = 0, losses = 0, draws = 0, time = 0;
  for (let i = 0; i < n; i++) for (const side of [0, 1]) { const s = new Simulation(seed0 + i), ps = side ? [opp, bot] : [bot, opp]; while (!s.done) s.step(ps); time += s.time; if (s.winner === null) draws++; else if (s.winner === side) wins++; else losses++; }
  parentPort!.postMessage({ wins, losses, draws, score: (wins + draws / 2) / (2 * n), meanSeconds: +(time / 2 / n).toFixed(2) });
}
