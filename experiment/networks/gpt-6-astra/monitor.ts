import {readFileSync,appendFileSync} from 'node:fs';
import {Simulation,networkPolicy,POLICIES} from '../../src/simulation.ts';
const dir='competitors/gpt-6-astra/',c=JSON.parse(readFileSync(dir+'checkpoint.json','utf8')),w=c.w,H=24;
const net={layers:[{weights:Array.from({length:H},(_,i)=>w.slice(i*16,i*16+15)),biases:Array.from({length:H},(_,i)=>w[i*16+15])},{weights:[w.slice(384,408),w.slice(409,433)],biases:[w[408],w[433]]}]};
const start=Date.now(),cpu=process.cpuUsage();const result:any={generation:c.generation,results:{}};
for(const [name,q] of Object.entries(POLICIES)){let wins=0,draws=0,losses=0;const p=networkPolicy(net);for(let seed=2440500000;seed<2440500050;seed++)for(let side=0;side<2;side++){const s=new Simulation(seed);while(!s.done)s.step(side?[q,p]:[p,q]);if(s.winner===side)wins++;else if(s.winner===null)draws++;else losses++;}result.results[name]={wins,draws,losses};}const used=process.cpuUsage(cpu);result.cpuSeconds=(used.user+used.system)/1e6;result.wallSeconds=(Date.now()-start)/1000;appendFileSync(dir+'development-monitor.jsonl',JSON.stringify(result)+'\n');console.log(JSON.stringify(result,null,2));
