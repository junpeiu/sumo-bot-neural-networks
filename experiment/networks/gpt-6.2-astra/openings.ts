import { POLICIES } from '../../src/simulation.ts';
import { Rng, randomSparring, type Genome } from './network.ts';
import { Pool, games, points, type Fixture, type Player } from './matches.ts';
import { material, randomTactic } from './tactics.ts';

export function sampleSeeds(rng: Rng, range: number[], count: number) {
  return Array.from({length: count}, () => range[0] + rng.int(range[1] - range[0] + 1));
}
export async function openings(pool: Pool, rng: Rng, trainRange: number[], count: number, rivals: Player[]) {
  const all: { raw: Genome; player: Player }[] = Array.from({length:count}, (_,i) => {
    const raw = i % 5 === 4 ? randomSparring(rng, i % 4) : randomTactic(rng);
    return { raw, player:{id:'opening-'+i, family:raw.pairs===0?'linear opening':'tactical opening', net:material(raw)} };
  });
  function fixtures(n: number): Fixture[] {
    return [...Object.keys(POLICIES), ...rivals].map((foe,i) =>
      ({foe, seeds:sampleSeeds(rng,trainRange,n), side:n > 1 ? 2 : i % 2 as 0|1}));
  }
  const first = await pool.score(all.map(p => p.player), fixtures(1));
  function value(rs: typeof first[number]) {
    const v = rs.map(r => points(r) + 0.025*r.shape/games(r));
    return 0.58*v.slice(4).reduce((a,b)=>a+b,0)/Math.max(1,v.length-4) +
      0.23*v[1] + 0.12*v[2] + 0.05*v[3] + 0.02*v[0];
  }
  const rank = all.map((p,i) => ({...p, score:value(first[i])})).sort((a,b) => b.score-a.score);
  // Keep linear and tactical shortlists so the broad initial search supplies
  // several genuinely different opponents for the subsequent league.
  const keep = [...rank.filter(p=>p.raw.pairs===-1).slice(0,32), ...rank.filter(p=>p.raw.pairs===0).slice(0,12)];
  const second = await pool.score(keep.map(p=>p.player), fixtures(4));
  return keep.map((p,i) => ({...p, score:value(second[i]), record:second[i].map(points)})).sort((a,b)=>b.score-a.score);
}
