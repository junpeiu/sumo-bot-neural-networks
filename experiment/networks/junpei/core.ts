/** Junpei's final brain: a small temporal actor, using only the arena's sensors. */
import {Simulation,POLICIES,random,ringRadius,type Network,type Policy} from '../../src/simulation.ts';
import {SensorMemory,MEMORY_VERSION} from '../../src/temporal.ts';
import {fastPolicy,pack,unpack} from '../../scripts/compact-core.ts';
export {pack};
export const SIZES=[36,32,32,2];
export const DIM=2306;
export const modelFrom=(theta:ArrayLike<number>):Network=>({...unpack(theta,SIZES),memory:MEMORY_VERSION});
export function embedCompact(model:Network):Network{
 if(model.memory||model.recovery||model.opening_selector||model.layers.length!==3)throw Error('Expected plain compact actor');
 const result=modelFrom(new Float64Array(DIM));
 model.layers.forEach((l,i)=>{
  if(l.biases.length>SIZES[i+1]||l.weights[0].length>SIZES[i])throw Error('Source does not fit');
  l.biases.forEach((b,j)=>{result.layers[i].biases[j]=b;l.weights[j].forEach((w,k)=>result.layers[i].weights[j][k]=w);});
 });return result;
}
export type Task={opponent:string;seed:number;slot:number;scenario:'normal'|'contact'|'edge'|'late';count:2|4|6};
export type Row=Task&{outcome:number;seconds:number;fitness:number;stalledSeconds:number;spinSeconds:number;reverseFraction:number};
export type Lesson={x:number[];y:number[]};
export type Result={row:Row;lessons?:Lesson[]};
export function arenaFor(task:Task){
 const sim=new Simulation(task.seed,task.count),rng=random(task.seed^0x523b91);
 if(task.count!==2||task.scenario==='normal')return sim;
 const angle=(rng()-.5)*Math.PI*2,c=Math.cos(angle),s=Math.sin(angle);
 const late=task.scenario==='late';
 if(late){sim.tick=1800+Math.floor(rng()*480);sim.radius=ringRadius(sim.time);}
 const radial=task.scenario==='edge'?3.5:late?.5:0;
 for(let i=0;i<2;i++){
  const b=sim.bots[i],x=radial+(i===0?-.45:.45),y=(rng()-.5)*.06;
  Object.assign(b,{x:x*c-y*s,y:x*s+y*c,angle:angle+(i?Math.PI:0)+(rng()-.5)*.3,vx:0,vy:0,omega:0});
 }
 return sim;
}
export function play(model:Network,enemy:Network|string,task:Task,collect=false):Result{
 const sim=arenaFor(task),start=sim.time,actor=fastPolicy(model),memory=collect?new SensorMemory():null;
 const lessons:Lesson[]=[];let decisions=0,reverse=0,stalled=0,spinning=0;
 const own:Policy=obs=>{
  const action=actor(obs),features=memory?.step(obs);
  if(features&&decisions%3===0)lessons.push({x:features,y:[...action]});
  decisions++;if((action[0]+action[1])/2<-.2)reverse++;
  const speed=Math.hypot(obs[0],obs[1])*5;
  if(obs[6]<.105&&speed<.2)stalled+=.05;
  if(Math.abs(obs[2])>.4&&speed<.5)spinning+=.05;
  return action;
 };
 const policies=sim.bots.map((_,id)=>id===task.slot?own:typeof enemy==='string'?POLICIES[enemy]:fastPolicy(enemy));
 if(policies.some(p=>!p))throw Error('Unknown opponent');
 while(!sim.done)sim.step(policies);
 const outcome=sim.winner===null?0:sim.winner===task.slot?1:-1;
 return {row:{...task,outcome,seconds:sim.time-start,fitness:outcome>0?1+.05*(1-sim.time/45):outcome<0?-1:-.25,
  stalledSeconds:stalled,spinSeconds:spinning,reverseFraction:reverse/Math.max(1,decisions)},lessons:collect&&outcome===1?lessons:undefined};
}
export function summarize(rows:Row[]){
 const opponents:Record<string,{wins:number;draws:number;losses:number;games:number;score:number}>={};
 for(const row of rows){const r=opponents[row.opponent]??={wins:0,draws:0,losses:0,games:0,score:0};r.games++;if(row.outcome>0)r.wins++;else if(row.outcome<0)r.losses++;else r.draws++;}
 for(const r of Object.values(opponents))r.score=(r.wins+.5*r.draws)/r.games;
 const totals=Object.values(opponents);
 return {games:rows.length,wins:totals.reduce((n,r)=>n+r.wins,0),draws:totals.reduce((n,r)=>n+r.draws,0),losses:totals.reduce((n,r)=>n+r.losses,0),
  score:totals.reduce((n,r)=>n+r.score,0)/Math.max(1,totals.length),worst:Math.min(...totals.map(r=>r.score)),opponents,
  stalledSeconds:rows.reduce((n,r)=>n+r.stalledSeconds,0)/Math.max(1,rows.length)};
}
export function tasks(names:string[],seed:number,pairs:number):Task[]{return names.flatMap(opponent=>Array.from({length:pairs},(_,i)=>[0,1].map(slot=>({opponent,seed:seed+i,slot,scenario:'normal' as const,count:2 as const}))).flat());}
