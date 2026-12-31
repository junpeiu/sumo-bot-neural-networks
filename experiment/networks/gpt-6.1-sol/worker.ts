import {parentPort} from 'node:worker_threads';
import {policy,match,POLICIES} from './core.ts';
parentPort!.on('message',(job:any)=>{
 try{const opponents=job.opponents.map((o:any)=>typeof o==='string'?POLICIES[o]:policy(o));const values=job.candidates.map((p:number[])=>{const a=policy(p);let sum=0,points=0,games=0;const records:number[][]=[];for(let j=0;j<opponents.length;j++){let sw=0,sd=0,sl=0;for(const seed of job.seeds)for(let side=0;side<2;side++){const m=match(seed,a,opponents[j],side);sum+=m.score;points+=(m.outcome+1)/2;games++;if(m.outcome>0)sw++;else if(m.outcome<0)sl++;else sd++;}records.push([sw,sd,sl]);}return {score:sum/games,points:points/games,records,games};});parentPort!.postMessage({id:job.id,values});}catch(e){parentPort!.postMessage({id:job.id,error:String(e)});}
});
