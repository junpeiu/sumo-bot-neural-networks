// plays every scored match again and compares it with the published result
// usage: npx tsx experiment/scoring/replay.ts [workers]
import { fork } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { availableParallelism } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Simulation, networkPolicy } from '../../engine/simulation.ts';
import { installExactMath } from '../../src/replay/exact-math.ts';
installExactMath(); // same maths as the tournament, so the matches come out the same

const data = join(dirname(fileURLToPath(import.meta.url)), '../../public');
const read = (p: string) => JSON.parse(readFileSync(join(data, p), 'utf8'));
type Match = {
  a: string;
  b: string;
  seed: number;
  aSlot: 0 | 1;
  winner: 'a' | 'b' | null;
  time: number;
  reason: string;
};
const matches: Match[] = read('results/roundrobin-open.json').matches;

if (process.send) {
  const [part, parts] = process.argv.slice(2).map(Number);
  const nets = new Map(read('index.json').leagues.open.map((e: any) => [e.id, read(e.botFile)]));
  let different = 0;
  for (let i = part; i < matches.length; i += parts) {
    const m = matches[i],
      a = networkPolicy(nets.get(m.a)),
      b = networkPolicy(nets.get(m.b)),
      sim = new Simulation(m.seed, 2),
      policies = m.aSlot === 0 ? [a, b] : [b, a];
    while (!sim.done) sim.step(policies);
    const winner = sim.winner === null ? null : sim.winner === m.aSlot ? 'a' : 'b';
    if (winner !== m.winner || +sim.time.toFixed(3) !== m.time || sim.reason !== m.reason)
      different++;
    if (i % 100 < parts) process.send({ done: 1 });
  }
  process.send({ different });
  process.disconnect();
} else {
  const parts = Number(process.argv[2]) || Math.max(1, availableParallelism() - 2),
    start = Date.now();
  let different = 0,
    done = 0,
    finished = 0,
    waiting = parts;
  for (let part = 0; part < parts; part++)
    fork(fileURLToPath(import.meta.url), [String(part), String(parts)])
      .on('message', (m: { done?: number; different?: number }) => {
        if (m.done && process.stdout.isTTY)
          process.stdout.write(
            `\r${Math.min(100, Math.round(((++done * 100) / matches.length) * 100))}%`,
          );
        if (m.different !== undefined) {
          different += m.different;
          finished++;
        }
      })
      .on('exit', () => {
        if (--waiting) return;
        const seconds = Math.round((Date.now() - start) / 1000);
        if (finished < parts) console.log(`\n${parts - finished} workers stopped early`);
        else
          console.log(
            `\r${matches.length} matches played in ${seconds} seconds, ${different} different from the published results`,
          );
        process.exit(finished < parts || different ? 1 : 0);
      });
}
