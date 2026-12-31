/** Small, fully evolvable policies; every match uses the authoritative arena. */
import {Simulation, POLICIES, networkPolicy, type Network, type Policy} from '../src/simulation.ts';
import {SensorMemory} from '../src/temporal.ts';
import {recoveryRunner} from '../src/recovery.ts';
import {openingRunner} from '../src/opening.ts';

export const SIZES=[15,24,16,2];
export const DIM=SIZES.slice(1).reduce((n,out,i)=>n+out*(SIZES[i]+1),0);
export function pack(model:Network):Float64Array {
 return Float64Array.from(model.layers.flatMap(l=>[...l.weights.flat(),...l.biases]));
}
export function unpack(theta:ArrayLike<number>,sizes=SIZES):Network {
 let at=0;const layers=[];
 for(let i=1;i<sizes.length;i++){
  const weights=Array.from({length:sizes[i]},()=>Array.from({length:sizes[i-1]},()=>theta[at++]));
  const biases=Array.from({length:sizes[i]},()=>theta[at++]);layers.push({weights,biases});
 }
 if(at!==theta.length)throw Error('Parameter length mismatch');
 return {layers};
}
export function fastPolicy(model:Network):Policy {
 networkPolicy(model); // The arena's validation remains authoritative.
 const layers=model.layers.map(l=>({w:Float64Array.from(l.weights.flat()),b:Float64Array.from(l.biases),
                                  width:l.weights[0].length,out:new Float64Array(l.biases.length)}));
 const memory=model.memory?new SensorMemory():null,recover=model.recovery?recoveryRunner(model.recovery):null;
 const opening=model.opening_selector?openingRunner(model.opening_selector,raw=>Array.from(fastAlternative!(raw))):null;
 const fastAlternative=model.opening_selector?fastPolicy(model.opening_selector.alternative):null;
 return observation=>{
  const features=memory?memory.step(observation):observation;let input:ArrayLike<number>=features;
  for(const layer of layers){
   for(let j=0;j<layer.b.length;j++){
    let v=layer.b[j];const start=j*layer.width;
    for(let k=0;k<layer.width;k++)v+=layer.w[start+k]*input[k];
    layer.out[j]=Math.tanh(v);
   }
   input=layer.out;
  }
  const action:[number,number]=[input[0],input[1]];
  const recovered=recover?recover(observation,Array.from(features),action):action;
  return (opening?opening(observation,Array.from(features),recovered):recovered) as [number,number];
 };
}
export type MatchTask={opponent:string;seed:number;slot:0|1};
export type MatchRow=MatchTask&{outcome:number;seconds:number;fitness:number};
export function match(model:Network,enemy:Network|string,task:MatchTask):MatchRow {
 const sim=new Simulation(task.seed,2),own=fastPolicy(model);
 const other=typeof enemy==='string'?POLICIES[enemy]:fastPolicy(enemy);
 if(!other)throw Error('Unknown opponent');
 const policies=task.slot===0?[own,other]:[other,own];
 while(!sim.done)sim.step(policies);
 const outcome=sim.winner===null?0:sim.winner===task.slot?1:-1;
 // Outcomes dominate. A small fast-win tie breaker gives successful attacks
 // credit; draws get no reward for staying still or holding the centre.
 const fitness=outcome===1?1+.1*(1-sim.time/45):outcome===-1?-1:0;
 return {...task,outcome,seconds:sim.time,fitness};
}
export function summary(rows:MatchRow[]) {
 const opponents:Record<string,{wins:number;draws:number;losses:number;games:number;score:number}>={};
 for(const row of rows){
  const r=opponents[row.opponent]??={wins:0,draws:0,losses:0,games:0,score:0};
  r.games++;if(row.outcome>0)r.wins++;else if(row.outcome<0)r.losses++;else r.draws++;
 }
 for(const r of Object.values(opponents))r.score=(r.wins+.5*r.draws)/r.games;
 const vals=Object.values(opponents);
 return {games:rows.length,wins:vals.reduce((a,r)=>a+r.wins,0),losses:vals.reduce((a,r)=>a+r.losses,0),
  draws:vals.reduce((a,r)=>a+r.draws,0),score:vals.reduce((a,r)=>a+r.score,0)/vals.length,opponents};
}
export function normal(rng:()=>number):number {
 return Math.sqrt(-2*Math.log(Math.max(1e-12,rng())))*Math.cos(2*Math.PI*rng());
}
export function centeredRanks(values:number[]):Float64Array {
 const order=values.map((value,index)=>({value,index})).sort((a,b)=>a.value-b.value);
 const result=new Float64Array(values.length);
 for(let i=0;i<order.length;){let j=i+1;while(j<order.length&&order[j].value===order[i].value)j++;
  const rank=values.length>1?((i+j-1)/2)/(values.length-1)-.5:0;
  for(let k=i;k<j;k++)result[order[k].index]=rank;i=j;
 }
 return result;
}
