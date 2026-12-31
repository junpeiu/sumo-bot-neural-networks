import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { POLICIES, networkPolicy } from '../../src/simulation.ts';
import { empty, play, points } from './matches.ts';

const dir=dirname(fileURLToPath(import.meta.url));
const tags=process.argv.slice(2);
if (!tags.length || tags.some(t=>!/^[A-Za-z0-9_-]+$/.test(t))) throw Error('Supply trial directory names');
const entries=tags.map(tag=>({tag,policy:networkPolicy(JSON.parse(readFileSync(join(dir,'trials',tag,'bot.json'),'utf8')))}));
const start=JSON.parse(readFileSync(join(dir,'../../reservation.json'),'utf8')).development[0]+310200;
for (const {tag,policy} of entries) {
  const opponents=[...Object.entries(POLICIES).map(([name,foe])=>({name,foe})),
    ...entries.filter(e=>e.tag!==tag).map(e=>({name:e.tag,foe:e.policy}))];
  const results=opponents.map(({name,foe})=>{
    const record=empty();
    for (let seed=start;seed<start+100;seed++)
      for (const side of [0,1]) play(policy,foe,seed,side,record);
    return {opponent:name,wins:record.wins,draws:record.draws,losses:record.losses,score:points(record)};
  });
  console.log(JSON.stringify({tag,developmentRange:[start,start+99],results}));
}
