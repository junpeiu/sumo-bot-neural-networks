import {parentPort} from 'node:worker_threads';
import {play,type Task} from './core.ts';
import type {Network} from '../../src/simulation.ts';
parentPort!.on('message',(job:{model:Network;opponents:Record<string,Network|string>;tasks:Task[];collect?:boolean})=>{
 try{parentPort!.postMessage({results:job.tasks.map(t=>play(job.model,job.opponents[t.opponent],t,job.collect))});}
 catch(error){parentPort!.postMessage({error:String(error)});}
});
