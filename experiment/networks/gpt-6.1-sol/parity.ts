import {readFileSync,writeFileSync} from 'node:fs';
import {Simulation,networkPolicy,POLICIES} from '../../src/simulation.ts';
import {FastSim,policy} from './core.ts';
const dir=new URL('./',import.meta.url),c=JSON.parse(readFileSync(new URL(process.argv[2]??'trial-checkpoint.json',dir),'utf8')),results:any[]=[];
for(let k=0;k<8;k++){
 const p=c.islands[k].p,net=JSON.parse(JSON.stringify((await import('./core.ts')).model(p)));let maxError=0,mismatches=0;
 for(let seed=2462000000;seed<2462000006;seed++)for(const enemy of [POLICIES.Charger,POLICIES.Guardian,POLICIES.Circler]){
  const s=new Simulation(seed),f=new FastSim(seed),a=networkPolicy(net),b=policy(p);
  while(!s.done&&!f.done){s.step([a,enemy]);f.step([b,enemy]);for(let i=0;i<2;i++)maxError=Math.max(maxError,Math.abs(s.bots[i].x-f.x[i]),Math.abs(s.bots[i].y-f.y[i]));}
  if(s.winner!==f.winner||s.tick!==f.tick)mismatches++;
 }
 results.push({island:k,maxError,mismatches});
}
console.log(JSON.stringify(results,null,2));writeFileSync(new URL('parity.json',dir),JSON.stringify(results,null,2));if(results.some(r=>r.mismatches))process.exitCode=1;
