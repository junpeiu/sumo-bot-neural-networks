// Fast multi-worker round-robin tournament between bot JSON files (plus optional builtins).
// Uses development seeds only.
import fs from 'node:fs';
import path from 'node:path';
import { BUILTIN_NAMES, DenseNet } from './sim.ts';
import { ESWorkerPool } from './es_pool.ts';
import { computeElo, solveNash } from './game_theory.ts';

async function main(): Promise<void> {
  const args = process.argv.slice(2);
  let count = 100;
  let offset = 1000;
  let workers = 10;
  let includeBuiltins = true;
  const files: string[] = [];

  for (let i = 0; i < args.length; i++) {
    if (args[i] === '--count') count = Number(args[++i]);
    else if (args[i] === '--offset') offset = Number(args[++i]);
    else if (args[i] === '--workers') workers = Number(args[++i]);
    else if (args[i] === '--no-builtins') includeBuiltins = false;
    else files.push(args[i]);
  }

  const resv = JSON.parse(fs.readFileSync('reservation.json', 'utf8')) as {
    development: [number, number];
  };
  const seeds = Array.from({ length: count }, (_, i) => resv.development[0] + offset + i);

  interface Entrant {
    name: string;
    isBuiltin: boolean;
    sizes?: number[];
    flat?: Float64Array;
  }
  const entrants: Entrant[] = [];
  if (includeBuiltins) {
    for (const bn of BUILTIN_NAMES) entrants.push({ name: bn, isBuiltin: true });
  }
  for (const f of files) {
    const net = DenseNet.fromJSON(JSON.parse(fs.readFileSync(f, 'utf8')));
    const label = path.relative(process.cwd(), f).replace(/^competitors\/gemini-4-neon\//, '');
    entrants.push({ name: label, isBuiltin: false, sizes: net.sizes, flat: net.toFlat() });
  }

  const n = entrants.length;
  const M: number[][] = Array.from({ length: n }, () => new Array(n).fill(0.5));
  const pool = new ESWorkerPool(workers, [15, 2], false, 42, 1024);

  const jobs: {
    jobId: number;
    i: number;
    j: number;
    netA: { sizes: number[]; flat: Float64Array };
    netB: { id?: string; sizes?: number[]; flat?: Float64Array };
    seeds: number[];
  }[] = [];

  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      if (entrants[i].isBuiltin && entrants[j].isBuiltin) continue;
      if (entrants[i].isBuiltin) {
        jobs.push({
          jobId: jobs.length,
          i: j,
          j: i,
          netA: { sizes: entrants[j].sizes!, flat: entrants[j].flat! },
          netB: { id: entrants[i].name },
          seeds,
        });
      } else {
        jobs.push({
          jobId: jobs.length,
          i,
          j,
          netA: { sizes: entrants[i].sizes!, flat: entrants[i].flat! },
          netB: entrants[j].isBuiltin
            ? { id: entrants[j].name }
            : { sizes: entrants[j].sizes!, flat: entrants[j].flat! },
          seeds,
        });
      }
    }
  }

  const results = await pool.evalNetJobs(jobs, 1);
  for (let k = 0; k < jobs.length; k++) {
    const { i, j } = jobs[k];
    const r = results[k];
    const sc = (r.wins + 0.5 * r.draws) / (r.wins + r.draws + r.losses);
    M[i][j] = sc;
    M[j][i] = 1 - sc;
  }

  const nash = solveNash(M, 30000);
  const elo = computeElo(M, 300, 0, 1000);

  const summary = entrants.map((e, i) => {
    let mean = 0;
    let minSc = 1;
    let worstOpp = '';
    for (let j = 0; j < n; j++) {
      if (i === j) continue;
      mean += M[i][j];
      if (M[i][j] < minSc) {
        minSc = M[i][j];
        worstOpp = entrants[j].name;
      }
    }
    mean /= Math.max(1, n - 1);
    let vsNash = 0;
    for (let j = 0; j < n; j++) vsNash += M[i][j] * nash[j];
    return { i, name: e.name, mean, minSc, worstOpp, nash: nash[i], vsNash, elo: elo[i] };
  });

  summary.sort((a, b) => b.vsNash - a.vsNash || b.mean - a.mean);
  console.log(`Round-robin (${count} dev seeds x 2 sides = ${count * 2} games/pair, offset=${offset}):\n`);
  console.log(
    `${'Entrant'.padEnd(36)} ${'Mean'.padStart(6)} ${'vsNash'.padStart(7)} ${'Nash%'.padStart(6)} ${'Min'.padStart(6)} ${'Elo'.padStart(6)}  Worst`,
  );
  for (const s of summary) {
    console.log(
      `${s.name.padEnd(36)} ${(s.mean * 100).toFixed(1).padStart(5)}% ${(s.vsNash * 100).toFixed(1).padStart(6)}% ${(s.nash * 100).toFixed(1).padStart(5)}% ${(s.minSc * 100).toFixed(1).padStart(5)}% ${s.elo.toFixed(0).padStart(6)}  ${s.worstOpp}`,
    );
  }
  await pool.close();
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
