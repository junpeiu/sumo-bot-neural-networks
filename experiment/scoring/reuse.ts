// which networks and which engine a results file was made with, so that after adding an entrant only
// its own matches are played. everything is played again if the engine changed, or with --fresh
import { createHash } from 'node:crypto';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url)),
  file = join(here, 'made-with.json');
const engine = createHash('sha256');
for (const f of [
  '../../engine/simulation.ts',
  '../../engine/temporal.ts',
  '../../engine/recovery.ts',
  '../../engine/opening.ts',
  '../../src/replay/exact-math.ts',
])
  engine.update(readFileSync(join(here, f)));
const now = engine.digest('hex').slice(0, 16);

type Made = Record<string, { engine: string; bots: Record<string, string> }>; // entrant to file hash
const read = (): Made => (existsSync(file) ? JSON.parse(readFileSync(file, 'utf8')) : {}),
  before = read();
// the entrants a step can take from its last results
export const madeWith = (step: string): Record<string, string> =>
  before[step]?.engine === now && !process.argv.includes('--fresh') ? before[step].bots : {};
export function noteMade(step: string, bots: Record<string, string>) {
  writeFileSync(file, JSON.stringify({ ...read(), [step]: { engine: now, bots } }, null, 1) + '\n');
}
