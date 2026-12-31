// The small file every page loads: the standings and each entrant's record against the practice bots, without the match lists (those load only on the Matches page).
// usage: npx tsx experiment/scoring/summary.ts   (run after tournament.ts)
import { readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const data = join(dirname(fileURLToPath(import.meta.url)), '../../public');
const read = (p: string) => JSON.parse(readFileSync(join(data, p), 'utf8'));
const rr = read('results/roundrobin-open.json');
const pr = read('results/practice-open.json');

const summary = {
  standings: rr.standings,
  practice: pr.entrants.map(({ id, total, vs }: Record<string, unknown>) => ({ id, total, vs })),
};
writeFileSync(join(data, 'results/summary-open.json'), JSON.stringify(summary) + '\n');
console.log(`summary-open.json: ${summary.standings.length} entrants`);
