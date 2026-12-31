import {Worker} from 'node:worker_threads';
import type {Network} from '../../src/simulation.ts';
import type {Task,Result} from './core.ts';
export type Job={model:Network;opponents:Record<string,Network|string>;tasks:Task[];collect?:boolean};
export class Pool{
 private workers:Worker[];
 constructor(count:number){if(!Number.isInteger(count)||count<1||count>10)throw Error('Use 1–10 workers');this.workers=Array.from({length:count},()=>new Worker(new URL('./worker.ts',import.meta.url)));}
 async run(jobs:Job[],stopping=()=>false):Promise<Result[][]>{
  const output:Result[][]=new Array(jobs.length);let cursor=0;
  await Promise.all(this.workers.map(async worker=>{
   while(cursor<jobs.length){if(stopping())throw Error('STOP');const id=cursor++;
    output[id]=await new Promise<Result[]>((resolve,reject)=>{
     const cleanup=()=>{worker.off('message',receive);worker.off('error',fail);worker.off('exit',exited);clearTimeout(timer);};
     const fail=(error:Error)=>{cleanup();reject(error);};
     const exited=(code:number)=>fail(Error(`Worker exited: ${code}`));
     const receive=(reply:any)=>{cleanup();reply.error?reject(Error(reply.error)):resolve(reply.results);};
     const timer=setTimeout(()=>fail(Error('Worker timeout')),180000);
     worker.once('message',receive);worker.once('error',fail);worker.once('exit',exited);
     const job=jobs[id],names=[...new Set(job.tasks.map(t=>t.opponent))];
     worker.postMessage({...job,opponents:Object.fromEntries(names.map(name=>[name,job.opponents[name]]))});
    });
   }
  }));return output;
 }
 async close(){await Promise.all(this.workers.map(w=>w.terminate()));}
}
