import {Worker} from 'node:worker_threads';
import {writeFileSync,readFileSync,existsSync,appendFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import os from 'node:os';
import {initial,random,gaussian,DIM,H,BLOCK,model} from './core.ts';
import {samples,imitate} from './learn.ts';
const root=new URL('./',import.meta.url),mode=process.argv[2]??'trial',official=mode==='official';
const minutes=Number(process.argv[3]??(official?89:2)),workers=8,start=Date.now(),deadline=start+minutes*60000;
if(!Number.isFinite(minutes)||minutes>90||minutes<1)throw Error('Run must last between one and ninety minutes');
if(official&&existsSync(new URL('official-start.json',root)))throw Error('The one official run has already started.');
const logFile=new URL(official?'official.jsonl':'evolution-trial.jsonl',root);
if(official){const pf=JSON.parse(readFileSync(new URL('preflight.json',root),'utf8'));if(!pf.pass||Date.now()-Date.parse(pf.checkedAt)>60000)throw Error('Require a fresh successful idle/AC preflight');}
const cpuStart=process.cpuUsage();writeFileSync(logFile,'');
function log(x:any){const event={elapsedSeconds:(Date.now()-start)/1000,...x};console.log(JSON.stringify(event));appendFileSync(logFile,JSON.stringify(event)+'\n');}
if(official)writeFileSync(new URL('official-start.json',root),JSON.stringify({start:new Date(start).toISOString(),deadline:new Date(deadline).toISOString(),minutes,workers,randomSeed:760008891,cpuCount:os.cpus().length},null,2));
const runSeed=official?760008891:Number(process.env.SUMO_SEED??760000202);
const rng=random(runSeed),normal=()=>gaussian(rng);
let gameCount=0,jobId=0;
const pool=Array.from({length:workers},()=>new Worker(new URL('./worker.ts',import.meta.url)));
const hardStop=setTimeout(()=>{log({event:'hard-stop',gameCount});for(const w of pool)void w.terminate();freeze(true);process.exit(0);},minutes*60000-1000);
let selected:Float64Array|undefined;
function freeze(final=false){if(!selected)return;const body=JSON.stringify(model(selected));const hash=createHash('sha256').update(body).digest('hex');writeFileSync(new URL(official?(final?'bot.json':'candidate.json'):'trial-bot.json',root),body);writeFileSync(new URL(official?(final?'bot.sha256':'candidate.sha256'):'trial-bot.sha256',root),hash+'  bot.json\n');if(official&&final)writeFileSync(new URL('freeze.json',root),JSON.stringify({sha256:hash,frozenAt:new Date().toISOString(),elapsedSeconds:(Date.now()-start)/1000,gameCount},null,2));}
function request(worker:Worker,candidates:Float64Array[],opponents:any[],seeds:number[]):Promise<any[]>{return new Promise((resolve,reject)=>{const id=jobId++;const handle=(r:any)=>{if(r.id!==id)return;worker.off('message',handle);if(r.error)reject(Error(r.error));else{for(const v of r.values)gameCount+=v.games;resolve(r.values);}};worker.on('message',handle);worker.postMessage({id,candidates:candidates.map(p=>[...p]),opponents,seeds});});}
async function evaluate(candidates:Float64Array[],opponents:any[],seeds:number[]){const chunks=pool.map((_,i)=>candidates.filter((_,j)=>j%workers===i));const res=await Promise.all(pool.map((w,i)=>request(w,chunks[i],opponents,seeds)));return candidates.map((_,j)=>res[j%workers][Math.floor(j/workers)]);}
function mutate(p:Float64Array,sigma:number){const q=p.slice(),kind=Math.floor(rng()*5),neuron=Math.floor(rng()*H);for(let h=0;h<H;h++){if(kind===1&&h%4!==neuron%4)continue;if(kind===2&&h!==neuron)continue;const b=h*BLOCK;if(kind!==3)for(let i=0;i<16;i++)q[b+i]+=normal()*sigma*(kind===2?3:1);for(let i=16;i<18;i++)q[b+i]+=normal()*sigma*.65;}q[DIM-1]+=normal()*sigma*2;return q;}
const islands:{p:Float64Array,sigma:number,stagnant:number}[]=[],archive:{p:number[],generation:number}[]=[];
log({event:'start',mode,minutes,workers,runSeed,architecture:'15-40-2',independentParameters:DIM});
for(let k=0;k<8;k++){
 const p=initial(rng);const data=samples(40000,760100000+k*50000,k%3);const loss=imitate(p,data,20000,760550000+k,.004);islands.push({p,sigma:.08,stagnant:0});archive.push({p:[...p],generation:0});log({event:'initialization',island:k,loss});
}
selected=islands[0].p.slice();freeze();
let generation=0,championScore=-Infinity;
// Fixed development selection opponents are frozen own networks, augmented by later champions.
const anchors=archive.map(x=>x.p);
async function select(nSeeds=32){
 const devSeeds=Array.from({length:nSeeds},(_,k)=>2460000000+(generation*1009+k*7919)%9000000);
 let candidates=[selected!,...islands.map(i=>i.p)];
 if(nSeeds>32)candidates.push(...archive.slice(8).map(a=>Float64Array.from(a.p)));
 else if(archive.length>8)candidates.push(Float64Array.from(archive[8+generation/30%(archive.length-8)|0].p));
 const opponents:any[]=['Charger','Guardian','Circler',anchors[0],anchors[3],...islands.map(i=>[...i.p])];
 if(archive.length>8){const stride=Math.max(1,Math.floor((archive.length-8)/8));for(let j=8;j<archive.length;j+=stride)opponents.push(archive[j].p);}
 if(nSeeds>32){const preliminary=await evaluate(candidates,opponents,devSeeds.slice(0,8));const order=candidates.map((_,i)=>i).sort((a,b)=>preliminary[b].points-preliminary[a].points);candidates=[selected!,...order.slice(0,8).map(i=>candidates[i])];}
 const values=await evaluate(candidates,opponents,devSeeds);
 const scores=values.map(v=>{const practice=v.records.slice(0,3).reduce((s:number,a:number[])=>s+(a[0]+a[1]*.5)/(2*nSeeds),0)/3;const self=v.records.slice(3).reduce((s:number,a:number[])=>s+(a[0]+a[1]*.5)/(2*nSeeds),0)/(v.records.length-3);return .25*practice+.75*self;});
 let best=0;for(let j=1;j<scores.length;j++)if(scores[j]>scores[best]+1e-6)best=j;
 selected=candidates[best].slice();championScore=scores[best];freeze();
 writeFileSync(new URL(official?'selection.json':'trial-selection.json',root),JSON.stringify({generation,scores,values,archiveSize:archive.length},null,2));
 log({event:'selection',generation,best,score:championScore,scores,records:values[best].records,gameCount});
}
await select();
while(Date.now()<deadline-60000){
 generation++;
 const seed=760700000+Math.floor(rng()*8000000);const seeds=Array.from({length:8},(_,k)=>seed+k);
 const opponents:any[]=[];
 if(generation<15)opponents.push('Charger','Guardian','Circler');else{opponents.push(['Charger','Guardian','Circler'][generation%3]);opponents.push([...selected!]);opponents.push(archive[Math.floor(rng()*archive.length)].p);opponents.push([...islands[(generation+3)%8].p]);}
 const populations=islands.map((island,i)=>{
  const arr=[island.p];for(let k=1;k<32;k++){const scale=k%8===0?3:k%4===0?.3:1;arr.push(mutate(island.p,island.sigma*scale));}return arr;
 });
 const results=await Promise.all(pool.map((w,i)=>request(w,populations[i],opponents,seeds)));
 const improvements:number[]=[];
 for(let i=0;i<8;i++){
  const values=results[i],island=islands[i];let best=0;for(let j=1;j<values.length;j++)if(values[j].score>values[best].score+1e-9)best=j;
  if(best){island.p=populations[i][best];island.stagnant=0;}else island.stagnant++;
  const successes=values.filter(v=>v.score>values[0].score+1e-9).length;island.sigma=Math.max(.008,Math.min(.3,island.sigma*(successes>7?1.04:successes<3?.96:1)));
  if(island.stagnant>25){island.sigma=.12;island.stagnant=0;}
  improvements.push(values[best].points);
 }
 if(generation%10===0){archive.push({p:[...islands[generation/10%8|0].p],generation});if(archive.length>40)archive.splice(8,1);log({event:'generation',generation,points:improvements,sigmas:islands.map(x=>x.sigma),gameCount});}
 if(generation%30===0&&Date.now()<deadline-90000){await select();archive.push({p:[...selected!],generation});writeFileSync(new URL(official?'checkpoint.json':'trial-checkpoint.json',root),JSON.stringify({generation,islands:islands.map(i=>({p:[...i.p],sigma:i.sigma})),archive,gameCount}));}
}
if(Date.now()<deadline-10000)await select(128);
log({event:'finished',generation,gameCount,score:championScore,wallSeconds:(Date.now()-start)/1000,cpuSeconds:process.cpuUsage(cpuStart)});freeze(true);clearTimeout(hardStop);await Promise.all(pool.map(w=>w.terminate()));
