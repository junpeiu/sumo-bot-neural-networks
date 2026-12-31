import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync, renameSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { POLICIES, Simulation, networkPolicy, type Network } from '../../src/simulation.ts';

const here=dirname(fileURLToPath(import.meta.url));
const read=(name:string)=>readFileSync(join(here,name),'utf8');
const sha=(bytes:Buffer)=>createHash('sha256').update(bytes).digest('hex');
const recorded=read('bot.sha256').trim().split(/\s+/)[0], stats=JSON.parse(read('official-run.json'));
const bytes=readFileSync(join(here,'bot.json'));
if (!stats.official || stats.hash!==recorded || sha(bytes)!==recorded) throw Error('Freeze record mismatch');
const last=JSON.parse(read('official.jsonl').trimEnd().split('\n').at(-1)!);
if (last.kind!=='freeze' || last.hash!==recorded) throw Error('Official training has not ended');
const model:Network=JSON.parse(bytes.toString());
if (Object.keys(model).join()!=='layers' ||
    model.layers.some(l=>Object.keys(l).sort().join()!=='biases,weights')) throw Error('Expected a plain dense network');
networkPolicy(model);
const bounds=JSON.parse(read('../../reservation.json')).final;
if (bounds[1]-bounds[0]+1!==500) throw Error('Unexpected final panel');
type Score={wins:number;draws:number;losses:number;points:number};
const fresh=():Score=>({wins:0,draws:0,losses:0,points:0});
const results:{[name:string]:{side0:Score;side1:Score;total:Score}}={};
const csv=['policy,seed,entry_side,result,ticks,reason'], total=fresh(), started=performance.now();
for (const [name,foe] of Object.entries(POLICIES)) {
  const group=results[name]={side0:fresh(),side1:fresh(),total:fresh()};
  for (let seed=bounds[0]; seed<=bounds[1]; seed++) for (const side of [0,1]) {
    const sim=new Simulation(seed), actor=networkPolicy(model);
    const policies=side===0?[actor,foe]:[foe,actor];
    while (!sim.done) sim.step(policies);
    const kind=sim.winner===null?'draws':sim.winner===side?'wins':'losses';
    for (const r of [side===0?group.side0:group.side1,group.total,total]) {
      r[kind]++; r.points+=kind==='wins'?1:kind==='draws'?0.5:0;
    }
    csv.push([name,seed,side,kind,sim.tick,sim.reason].join(','));
  }
}
if (total.wins+total.draws+total.losses!==4000 || sha(readFileSync(join(here,'bot.json')))!==recorded)
  throw Error('Incomplete self-check or changed frozen bot');
const panel={hash:recorded,range:bounds,opponents:results,total,games:4000,
  arena:'src/simulation.ts / Simulation and networkPolicy',seconds:(performance.now()-started)/1000};
for (const [name,data] of [['self-check.csv',csv.join('\n')+'\n'],['self-check.json',JSON.stringify(panel,null,2)+'\n']]) {
  writeFileSync(join(here,name+'.pending'),data); renameSync(join(here,name+'.pending'),join(here,name));
}
console.log(JSON.stringify(panel,null,2));
