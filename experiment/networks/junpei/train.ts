/** Two learning lines; all weights evolve. Deployment champion changes only after evaluation. */
import fs from 'node:fs';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {random,type Network} from '../../src/simulation.ts';
import {normal,centeredRanks} from '../../scripts/compact-core.ts';
import {DIM,modelFrom,pack,summarize,tasks,type Row,type Task} from './core.ts';
import {Pool,type Job} from './pool.ts';
// RETRAIN CHANGE 4 (files): everything is written into competitors/junpei/. SUMO_RUN_DIR
// only redirects short trials into a subfolder so they cannot touch the official run.
const folder=path.resolve(process.env.SUMO_RUN_DIR??import.meta.dirname);fs.mkdirSync(folder,{recursive:true});
const read=(name:string)=>JSON.parse(fs.readFileSync(path.join(folder,name),'utf8'));
const save=(name:string,value:unknown)=>{const dest=path.join(folder,name);fs.writeFileSync(dest+'.pending',JSON.stringify(value));fs.renameSync(dest+'.pending',dest);};
// RETRAIN CHANGE 3 (seeds): ranges come from reservation.json. The final and doNotUse ranges are never read here.
const reservation=JSON.parse(fs.readFileSync(path.resolve(import.meta.dirname,'../../reservation.json'),'utf8'));
const [trainingFirst,trainingLast]:[number,number]=reservation.training,[developmentFirst,developmentLast]:[number,number]=reservation.development;
// RETRAIN CHANGE 5 (time): wall-clock deadline. The clock is anchored to the first launch,
// so a restart cannot extend it. Work stops a little early so the save finishes inside the limit.
const clockFile=path.join(folder,'run-clock.json');
if(!fs.existsSync(clockFile))fs.writeFileSync(clockFile,JSON.stringify({started:Date.now(),startedIso:new Date().toISOString(),deadlineMinutes:Number(process.env.SUMO_DEADLINE_MINUTES??90)}));
const clock:{started:number;deadlineMinutes:number}=JSON.parse(fs.readFileSync(clockFile,'utf8'));
const deadline=clock.started+clock.deadlineMinutes*60000-Number(process.env.SUMO_STOP_MARGIN_SECONDS??30)*1000,expired=()=>Date.now()>=deadline;
let signal=false;process.on('SIGINT',()=>signal=true);process.on('SIGTERM',()=>signal=true);
const stopping=()=>signal||expired()||fs.existsSync(path.join(folder,'STOP'));
if(stopping())process.exit(0);
if(fs.existsSync(path.join(folder,'selection-lock.json')))throw Error('This version is frozen; create a new experiment for further training.');
const pidfile=path.join(folder,'trainer.pid');
if(fs.existsSync(pidfile)){
 const pid=Number(fs.readFileSync(pidfile,'utf8'));let alive=false;
 if(Number.isInteger(pid)&&pid>0)try{process.kill(pid,0);alive=true;}catch{}
 if(alive)throw Error('Final-brain trainer already running');
}
fs.writeFileSync(pidfile,String(process.pid));
const workerCount=Number(process.env.SUMO_WORKERS??6),directions=24,pool=new Pool(workerCount);
const scripts={Dummy:'Dummy',Charger:'Charger',Circler:'Circler',Guardian:'Guardian'};
// RETRAIN CHANGE 2 (opponents): the four teacher networks (Original, Recovery, Adaptive, Compact)
// and their manifest check are removed. The four arena scripts remain, plus Self and History in training.
const allOpponents={...scripts};
const sourceFiles=['core.ts','pool.ts','worker.ts','train.ts','../../scripts/compact-core.ts','../../src/simulation.ts','../../src/temporal.ts','../../src/recovery.ts','../../src/opening.ts'];
fs.appendFileSync(path.join(folder,'sessions.jsonl'),JSON.stringify({started:new Date().toISOString(),node:process.version,
 sources:Object.fromEntries(sourceFiles.map(file=>[file,createHash('sha256').update(fs.readFileSync(path.resolve(import.meta.dirname,file))).digest('hex')]))})+'\n');
type Line={name:string;theta:number[];m:number[];v:number[];steps:number};
// RETRAIN CHANGE 1 (random start): no teacher, initial or distilled brains. Each learning line starts
// from its own seeded small random weights (every weight and bias ~ normal × 0.1); the distillation step is dropped.
const initialScale=.1,initialSeeds=[20261116,20261117];
const line=(name:string,seed:number):Line=>{const rng=random(seed);return {name,theta:Array.from({length:DIM},()=>initialScale*normal(rng)),m:Array(DIM).fill(0),v:Array(DIM).fill(0),steps:0};};
let state=fs.existsSync(path.join(folder,'state.json'))?read('state.json'):{generation:0,trainingGames:0,developmentGames:0,promotions:0,
 validationIndex:0,lastPromotion:0,lines:[line('random start A',initialSeeds[0]),line('random start B',initialSeeds[1])],hardCases:[],initialized:false};
// The first champion is the first line's random start, as his first champion was the first line's starting brain.
let champion:Network=fs.existsSync(path.join(folder,'champion-brain.json'))?read('champion-brain.json'):modelFrom(state.lines[0].theta);
function status(phase:string,extra={}){save('status.json',{phase,pid:process.pid,updated:new Date().toISOString(),generation:state.generation,
 trainingGames:state.trainingGames,developmentGames:state.developmentGames,promotions:state.promotions,parameters:DIM,workers:workerCount,
 finalTest:'unopened',...extra});}
function checkpoint(){save('state.json',state);save('latest-brain.json',modelFrom(state.lines[Math.max(0,state.generation-1)%state.lines.length].theta));}
async function evaluate(models:Network[],opponents:Record<string,Network|string>,todo:Task[]):Promise<Row[][]>{
 const chunks:Task[][]=[];for(let i=0;i<todo.length;i+=4)chunks.push(todo.slice(i,i+4));
 const jobs:Job[]=models.flatMap(model=>chunks.map(tasks=>({model,opponents,tasks})));
 const results=await pool.run(jobs,stopping);
 state.developmentGames+=results.flat().length;
 return models.map((_,i)=>results.slice(i*chunks.length,(i+1)*chunks.length).flat().map(r=>r.row));
}
function compare(fresh:Row[],old:Row[]){
 const a=summarize(fresh),b=summarize(old),groups=new Map<number,number[]>();
 const before=new Map(old.map(r=>[`${r.opponent}/${r.seed}/${r.slot}/${r.scenario}/${r.count}`,r]));
 for(const row of fresh){const reference=before.get(`${row.opponent}/${row.seed}/${row.slot}/${row.scenario}/${row.count}`);if(!reference)throw Error('Unpaired evaluation');
  const arr=groups.get(row.seed)??[];arr.push((row.outcome-reference.outcome)/2);groups.set(row.seed,arr);}
 const differences=[...groups.values()].map(v=>v.reduce((a,b)=>a+b,0)/v.length),rng=random(58101),boot=[];
 for(let i=0;i<1000;i++){let sum=0;for(let j=0;j<differences.length;j++)sum+=differences[Math.floor(rng()*differences.length)];boot.push(sum/differences.length);}
 boot.sort((a,b)=>a-b);
 const regressions=Object.keys(b.opponents).filter(k=>a.opponents[k].score<b.opponents[k].score-.10);
 return {accepted:a.score>b.score+.005&&boot[50]>0&&a.losses/a.games<=b.losses/b.games+.03&&regressions.length===0,
 candidate:a,incumbent:b,scoreGain:a.score-b.score,pairedLower90:boot[50],regressions};
}
async function validate(){
 state.validationIndex++;const seed=developmentFirst+state.validationIndex*4096;
 if(seed+4095>developmentLast)throw Error('Development seeds exhausted');
 status('validating',{validationIndex:state.validationIndex});
 const entrants=state.lines.flatMap((l:Line & {discovery?:number[]})=>[
  {name:l.name,model:modelFrom(l.theta)},...(l.discovery?[{name:l.name+' / discovered mutation',model:modelFrom(l.discovery)}]:[])]);
 const candidates=entrants.map((e:any)=>e.model);
 const evaluatedModels=[...candidates,champion].map((model:Network,i:number)=>{
  const filename=`validation-model-${state.validationIndex%8}-${i}.json`;
  save(filename,model);return {filename,sha256:createHash('sha256').update(JSON.stringify(model)).digest('hex')};
 });
 const reports=await evaluate([...candidates,champion],allOpponents,tasks(Object.keys(allOpponents),seed,8));
 const gates=candidates.map((_:Network,i:number)=>compare(reports[i],reports.at(-1)!));
 const ranked=gates.map((g:any,i:number)=>({g,i})).sort((a:any,b:any)=>b.g.candidate.score-a.g.candidate.score);
 const chosen=ranked.find((r:any)=>r.g.accepted)??ranked[0];
 let confirmed:any=null,accepted=false;
 if(chosen.g.accepted){
  status('confirming',{candidate:entrants[chosen.i].name});
  const pair=await evaluate([candidates[chosen.i],champion],allOpponents,tasks(Object.keys(allOpponents),seed+1024,32));
  confirmed=compare(pair[0],pair[1]);accepted=confirmed.accepted;
  if(accepted){champion=candidates[chosen.i];state.promotions++;state.lastPromotion=state.generation;
   save('champion-brain.json',{...champion,name:'Junpei Final v1 — development champion'});
   save(`hall-${state.promotions%12}.json`,champion);
   // Continue one learning line from the proven discovery, including a good
   // individual mutation that the averaged gradient would otherwise lose.
   const learner:Line=state.lines[state.promotions%state.lines.length];
   learner.theta=Array.from(pack(champion));learner.m.fill(0);learner.v.fill(0);learner.steps=0;
  }
 }
 // A promising overall improvement may be a useful stepping stone even when
 // a per-opponent regression prevents deployment. Give the weaker learning line
 // that discovery to refine, while preserving the deployment champion.
 let steppingStone:string|null=null;
 const best=ranked[0];
 if(!accepted&&best.g.scoreGain>.01&&best.g.candidate.losses<=best.g.incumbent.losses+4){
  const means=state.lines.map((l:Line,i:number)=>({i,score:gates[entrants.findIndex((e:any)=>e.name===l.name)].candidate.score}));
  const weakest=means.sort((a:any,b:any)=>a.score-b.score)[0].i;
  const learner:Line=state.lines[weakest];learner.theta=Array.from(pack(candidates[best.i]));
  learner.m.fill(0);learner.v.fill(0);learner.steps=0;steppingStone=entrants[best.i].name;
 }
 // Keep standard-start failures for occasional practice. Never include final-test seeds.
 state.hardCases=reports.at(-1)!.filter(r=>r.outcome<=0).slice(0,96).map(({opponent,seed,slot,scenario,count})=>({opponent,seed,slot,scenario,count}));
 const stress:Task[]=[];
 for(const scenario of ['contact','edge','late'] as const)for(let slot=0;slot<2;slot++)stress.push({opponent:'Guardian',seed:seed+2048+slot,slot,scenario,count:2});
 // RETRAIN CHANGE 2: Self (the current champion) replaces Compact as the multi-bot stress opponent.
 for(const count of [4,6] as const)for(let slot=0;slot<count;slot++)stress.push({opponent:'Self',seed:seed+2100+slot,slot,scenario:'normal',count});
 const [robustness]=await evaluate([champion],{...allOpponents,Self:champion},stress);
 const report={generation:state.generation,seed,evaluatedModels,lines:gates.map((g:any,i:number)=>({line:entrants[i].name,...g})),confirmed,promoted:accepted,steppingStone,
 robustness:summarize(robustness),robustnessRows:robustness,finalTest:'unopened'};
 save('last-evaluation.json',report);fs.appendFileSync(path.join(folder,'validation.jsonl'),JSON.stringify(report)+'\n');
 console.log(JSON.stringify({generation:state.generation,promoted:accepted,lines:gates.map((g:any,i:number)=>({name:entrants[i].name,score:g.candidate.score,w:g.candidate.wins,d:g.candidate.draws,l:g.candidate.losses})),championScore:gates[0].incumbent.score}));
 state.initialized=true;checkpoint();status('validation complete',{report:'last-evaluation.json'});
}
const maxGenerations=Number(process.env.SUMO_MAX_GENERATIONS??0);
// RETRAIN CHANGE 5: record why and when the run stopped (logging only).
const finish=()=>{const stop={reason:expired()?'wall-clock deadline':signal?'signal':fs.existsSync(path.join(folder,'STOP'))?'STOP file':'generation limit',
 elapsedMinutes:(Date.now()-clock.started)/60000,deadlineMinutes:clock.deadlineMinutes};
 console.log(JSON.stringify({stopped:stop,generation:state.generation,promotions:state.promotions,validations:state.validationIndex,trainingGames:state.trainingGames,developmentGames:state.developmentGames}));return stop;};
try{
 if(!fs.existsSync(path.join(folder,'champion-brain.json')))save('champion-brain.json',{...champion,name:'Junpei Final v1 — initial baseline'});
 if(!state.initialized)await validate();
 while(!stopping()&&(!maxGenerations||state.generation<maxGenerations)){
  const generation=state.generation+1,index=state.generation%state.lines.length,learner:Line=state.lines[index],rng=random(81011+generation);
  const theta=Float64Array.from(learner.theta),sigma=[.025,.055,.10,.18][generation%4]*(generation-state.lastPromotion>200?1.5:1);
  const noise=Array.from({length:directions},()=>Float64Array.from(theta,()=>normal(rng)));
  const models=noise.flatMap(e=>[1,-1].map(sign=>modelFrom(Float64Array.from(theta,(v,j)=>v+sign*sigma*e[j]))));
  models.push(modelFrom(theta));
  const hallFiles=fs.readdirSync(folder).filter(f=>/^hall-\d+\.json$/.test(f));
  // RETRAIN CHANGE 2: before the first promotion History is the current champion (was Compact).
  const historic=hallFiles.length?read(hallFiles[Math.floor(rng()*hallFiles.length)]):champion;
  const opponents:Record<string,Network|string>={...allOpponents,Self:champion,History:historic};
  // RETRAIN CHANGES 2 and 3: training seeds from the reserved training range (same 10,000-seed
  // head-room as his 799,990,000 span); the four teacher names are gone from the opponent list.
  const seed=trainingFirst+Math.floor(rng()*(trainingLast-trainingFirst+1-10000)),names=['Dummy','Charger','Circler','Guardian','Self','History'];
  const todo=names.flatMap((opponent,i)=>[0,1].map(slot=>({opponent,seed:seed+i,slot,scenario:'normal' as const,count:2 as const})));
  const scenario=(['contact','edge','late'] as const)[generation%3];
  // RETRAIN CHANGE 2: Self replaces Compact as the sparring opponent in the practice scenarios.
  const practice:Task[]=[...todo,...[0,1].map(slot=>({opponent:generation%2?'Guardian':'Self',seed:seed+30,slot,scenario,count:2 as const}))];
  if(state.hardCases.length&&generation%3===0)practice.push(state.hardCases[Math.floor(rng()*state.hardCases.length)]);
  if(generation%6===0)practice.push({opponent:'History',seed:seed+40,slot:generation%4,scenario:'normal',count:4});
  status('evolving',{nextGeneration:generation,line:learner.name,sigma,population:models.length});
  const results=await pool.run(models.map(model=>({model,opponents,tasks:practice})),stopping);
  state.trainingGames+=results.reduce((n,r)=>n+r.length,0);
  const fitness=results.map(rows=>rows.reduce((sum,r)=>sum+r.row.fitness,0)/rows.length),ranks=centeredRanks(fitness.slice(0,-1));
  const best=fitness.indexOf(Math.max(...fitness.slice(0,-1)));
  if(fitness[best]>fitness.at(-1)!+.03)(learner as Line & {discovery?:number[]}).discovery=Array.from(pack(models[best]));
  learner.steps++;const step=learner.steps,rate=.012;
  for(let j=0;j<DIM;j++){
   let gradient=0;for(let i=0;i<directions;i++)gradient+=(ranks[2*i]-ranks[2*i+1])*noise[i][j];gradient/=directions*sigma;
   learner.m[j]=.9*learner.m[j]+.1*gradient;learner.v[j]=.999*learner.v[j]+.001*gradient*gradient;
   learner.theta[j]=Math.max(-12,Math.min(12,theta[j]+rate*(learner.m[j]/(1-.9**step))/(Math.sqrt(learner.v[j]/(1-.999**step))+1e-8)));
  }
  state.generation=generation;
  // Restart a learning line from a recent champion periodically; never discard the champion.
  if(generation%240===0&&generation-state.lastPromotion>=160){
   learner.theta=Array.from(pack(champion),(v:number)=>v+.04*normal(rng));learner.m.fill(0);learner.v.fill(0);learner.steps=0;
  }
  checkpoint();status('generation complete',{line:learner.name,trainingFitness:fitness.at(-1)});
  // Logging only: one line per generation for the run record.
  fs.appendFileSync(path.join(folder,'generations.jsonl'),JSON.stringify({generation,line:learner.name,sigma,games:practice.length*models.length,
   trainingFitness:fitness.at(-1),bestFitness:fitness[best],minutes:(Date.now()-clock.started)/60000})+'\n');
  if(generation%20===0)await validate();
 }
 status('stopped',finish());
}catch(error){checkpoint();if(String(error)==='Error: STOP')status('stopped',finish());else{status('error',{error:String(error)});throw error;}}
finally{await pool.close();fs.writeFileSync(pidfile,'0');}
