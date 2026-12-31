// sets up the folder an entrant worked in, so the commands in its report run as they are written
// usage: node experiment/open.mjs <network>   (a folder name in experiment/networks)
import {
  cpSync,
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  renameSync,
  symlinkSync,
  writeFileSync,
} from 'node:fs';
import { createHash } from 'node:crypto';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url)),
  id = process.argv[2],
  seeds = JSON.parse(readFileSync(join(here, 'seeds.json'), 'utf8'));
if (!seeds[id]) {
  console.error(`Give one of: ${Object.keys(seeds).join(', ')}`);
  process.exit(1);
}
const { folder, ...ranges } = seeds[id],
  work = join(here, 'work', folder);
if (existsSync(work)) {
  console.error(`experiment/work/${folder} is already there. Delete it to start again.`);
  process.exit(1);
}
const save = (f, data) => writeFileSync(join(work, f), JSON.stringify(data, null, 2) + '\n');
mkdirSync(work, { recursive: true });
cpSync(join(here, 'arena'), join(work, 'src'), { recursive: true });
cpSync(join(here, 'networks', id), join(work, 'competitors', folder), { recursive: true });
const scripts = join(work, 'competitors', folder, 'scripts');
if (existsSync(scripts)) renameSync(scripts, join(work, 'scripts'));
const rules = readFileSync(join(here, id === 'junpei' ? 'RULES-JUNPEI.md' : 'RULES.md'), 'utf8');
writeFileSync(join(work, 'COMPETITION.md'), rules.replaceAll('<name>', folder));
save('package.json', { name: 'sumo-entry', private: true, type: 'module' });
save('reservation.json', { entrant: folder, ...ranges });
save('arena-manifest.json', {
  sha256: Object.fromEntries(
    readdirSync(join(here, 'arena')).map((f) => [
      f,
      createHash('sha256')
        .update(readFileSync(join(here, 'arena', f)))
        .digest('hex'),
    ]),
  ),
});
symlinkSync(join(here, '../node_modules'), join(work, 'node_modules'), 'junction');
console.log(`Ready: cd experiment/work/${folder}`);
