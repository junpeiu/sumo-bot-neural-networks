import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync, appendFileSync, chmodSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { networkPolicy } from '../../src/simulation.ts';
import { Search } from './evolution.ts';
import { clinic } from './clinic.ts';
import { randomConditional } from './conditional.ts';
import { randomEndgame } from './endgame.ts';
import { randomBlend } from './composition.ts';
import { Rivals } from './rivals.ts';
import { evolve, finals, promote, type Lane, type League } from './league.ts';
import { Pool, type Player } from './matches.ts';
import { decode, randomSparring, Rng } from './network.ts';
import { openings } from './openings.ts';
import { randomTactic, material } from './tactics.ts';
import { warmup, styles } from './warmup.ts';

const started = Date.now(), clock = performance.now(), initialCpu = process.cpuUsage();
const here = dirname(fileURLToPath(import.meta.url));
const {values:cli} = parseArgs({options:{
  official:{type:'boolean'}, minutes:{type:'string'}, workers:{type:'string'}, tag:{type:'string'},
  offset:{type:'string'}, epochs:{type:'string'}, level:{type:'string'},
}});
const official = !!cli.official, tag = cli.tag ?? 'trial';
if (!/^[A-Za-z0-9_-]+$/.test(tag)) throw Error('Invalid trial tag');
if (official && process.env.SUMO_AC_IDLE_LAUNCH!=='1') throw Error('Launch the official run with launch.ts');
const dir=official?here:join(here,'trials',tag);
mkdirSync(dir,{recursive:true});
const logFile=join(dir,official?'official.jsonl':'trial.jsonl');
if (existsSync(join(dir,'bot.json')) || existsSync(logFile)) throw Error('This run already exists');
const minutes=official?89.4:Number(cli.minutes??3), workers=official?10:Number(cli.workers??8);
if (!(minutes>=0.5 && minutes<=89.4)) throw Error('Invalid run duration');
const epochLimit=cli.epochs===undefined?Infinity:Number(cli.epochs);
const duration=minutes*60000, deadline=clock+duration;
const reserve=official?220000:Math.max(9000,Math.min(40000,duration*0.18));
const trainUntil=deadline-reserve;
const ranges=JSON.parse(readFileSync(join(here,'../../reservation.json'),'utf8'));
const seed=ranges.training[0]+(official?630371:Number(cli.offset??173117));
const rng=new Rng(seed), devRng=new Rng(seed+200001), heldRng=new Rng(seed+300001);
const population=32, stepsPerEpoch=4;
writeFileSync(logFile,'',{flag:'wx'});
let pool:Pool|undefined, best:Player|undefined, league:League|undefined, finished=false, warmMatches=0;
let trainMatches=0, devMatches=0, warmCpuUs=0, finalResult:object|undefined;
const elapsed=()=>performance.now()-clock;
function log(kind:string,data:object) {
  appendFileSync(logFile,JSON.stringify({kind,elapsedSeconds:elapsed()/1000,...data})+'\n');
}
function save(p:Player) {
  best=p;
  const temp=join(dir,'checkpoint.pending');
  writeFileSync(temp,JSON.stringify(p));
  renameSync(temp,join(dir,'checkpoint.json'));
}
function freeze(reason:string) {
  if (finished) return;
  finished=true;
  clearTimeout(timer);
  pool?.close();
  if (!best) throw Error('Run ended before a candidate was available');
  const model=decode(best.net), test=networkPolicy(model)(Array(15).fill(0));
  if (!test.every(Number.isFinite) || Object.keys(model).join()!=='layers') throw Error('Invalid finalist');
  const bytes=JSON.stringify(model)+'\n', hash=createHash('sha256').update(bytes).digest('hex');
  writeFileSync(join(dir,'bot.json'),bytes,{flag:'wx'});
  writeFileSync(join(dir,'bot.sha256'),hash+'  bot.json\n',{flag:'wx'});
  chmodSync(join(dir,'bot.json'),0o444);
  const cpu=process.cpuUsage(initialCpu);
  const stats={official,reason,seed,workers,population,stepsPerEpoch,started:new Date(started).toISOString(),
    ended:new Date().toISOString(),seconds:elapsed()/1000,trainingBudgetMinutes:minutes,
    winner:best.id,family:best.family,network:[15,...model.layers.map(l=>l.biases.length)].join('-'),hash,
    epochs:league?.epoch??0,generations:league?.lines.reduce((s,l)=>s+l.gens,0)??0,
    warmMatches,trainMatches,devMatches,completedPoolMatches:pool?.matches??0,simulatedPoolTicks:pool?.ticks??0,
    workerMatchCpuSeconds:(pool?.cpuUs??0)/1e6,coordinatorCpuSeconds:(cpu.user+cpu.system)/1e6,
    workerProcessCpuSeconds:(pool?.slots.reduce((sum,s)=>sum+s.cpuUs,0)??0)/1e6,
    warmCpuSeconds:warmCpuUs/1e6,selection:finalResult};
  log('freeze',stats);
  writeFileSync(join(dir,official?'official-run.json':'trial-run.json'),JSON.stringify(stats,null,2)+'\n');
  console.log(JSON.stringify({event:'frozen',...stats}));
}
const timer=setTimeout(()=>freeze('wall-clock limit, latest completed selection'),Math.max(1,duration-elapsed()-1300));
async function run() {
  log('start',{official,seed,workers,node:process.version,minutes,population,stepsPerEpoch,
    trainRange:ranges.training,developmentRange:ranges.development,trainReserveSeconds:reserve/1000});
  pool=new Pool(workers);
  const paired=[4,6,5,7,5,2,7,0];
  const warm:Player[]=[], lines:Lane[]=[], held:Player[]=[];
  for (const [i,style] of styles.entries()) {
    const a=process.cpuUsage();
    const w=warmup(style,paired[i],rng,ranges.training);
    warmMatches+=w.matches;
    const p={id:'start-'+style,net:w.net,family:style};
    warm.push(p); if (!best) save(p);
    lines.push({name:style,raw:p.net,champion:p,search:new Search(p.net,i===7?0.95:0.65,rng),
      stale:0,gens:0,weak:[],contenders:[]});
    log('random-start-warmup',{id:p.id,pairs:paired[i],steps:w.steps,actionMse:w.wheelMse,matches:w.matches});
    const h=warmup(style,paired[i]===0?0:Math.max(2,paired[i]-1),heldRng,ranges.training);
    const b=process.cpuUsage(a); warmCpuUs+=b.user+b.system;
    warmMatches+=h.matches;
    held.push({id:'held-'+style,family:style,net:h.net});
  }
  const spar=Array.from({length:80},(_,i)=>({id:'random-'+i,family:'random',net:i%3?
    randomSparring(rng,i%4):material(randomTactic(rng))}));
  const holdRandom=Array.from({length:60},(_,i)=>({id:'held-random-'+i,family:'held random',net:i%3===0?
    randomConditional(heldRng):i%3===1?randomSparring(heldRng,i%4):material(randomTactic(heldRng))}));
  const size=official?2200:420;
  const initial=await openings(pool,rng,ranges.training,size,[...warm.filter((_,i)=>i%2===0),...spar.slice(0,3)]);
  trainMatches+=pool.matches;
  log('opening-search',{draws:size,matches:pool.matches,top:initial.slice(0,12).map(p=>
    ({id:p.player.id,score:p.score,record:p.record}))});
  const tactical=initial.filter(p=>p.raw.pairs===-1);
  for (const [i,name] of ['maneuver','counter'].entries()) {
    const c=tactical[i], p={...c.player,family:name};
    lines.push({name,raw:c.raw,champion:p,search:new Search(c.raw,0.6,rng),stale:0,gens:0,weak:[],contenders:[]});
  }
  const openingPool=initial.filter((_,i)=>i<18 || i%4===0).map(p=>p.player);
  const drillStart=pool.matches;
  const drill=await clinic(pool,rng,ranges.training,[warm[0],warm[5],initial[0].player,initial[2].player],
    initial.slice(0,16),official?4800:850,official?130:25,log);
  trainMatches+=pool.matches-drillStart;
  const specialists=[...new Map([...drill.lines.map(l=>l.player),...drill.archive].map(p=>[p.id,p])).values()];
  for (const [k,name] of ['breaker','wrestler','switch'].entries()) {
    const c=drill.lines[[1,2,4][k]],p={...c.player,family:name};
    lines.push({name,raw:c.raw,champion:p,search:new Search(c.raw,0.48,rng),stale:0,gens:0,weak:[],contenders:[]});
  }
  for (const [i,name] of ['endgame','late-counter'].entries()) {
    const raw=randomEndgame([initial[0].player,drill.lines[3].player][i].net,rng);
    const p={id:'start-'+name,family:name,net:raw};
    lines.push({name,raw,champion:p,search:new Search(raw,0.85,rng),stale:0,gens:0,weak:[],contenders:[]});
  }
  const mixed=randomBlend(initial[0].player.net,drill.lines[1].player.net,rng);
  lines.push({name:'combination',raw:mixed,champion:{id:'start-combination',family:'combination',net:mixed},
    search:new Search(mixed,.7,rng),stale:0,gens:0,weak:[],contenders:[]});
  const rivals=new Rivals(new Rng(seed+410003),ranges.training,held);
  const rivalStart=pool.matches;
  await rivals.init(pool,official?125:32,log);
  trainMatches+=pool.matches-rivalStart;
  league={lines,title:initial[0].player,hall:[],archive:[],warm,openings:openingPool,spar,specialists,epoch:0,serial:0};
  const initialGames=pool.matches;
  const startTitle=await promote(league,pool,devRng,ranges.development,2,log);
  devMatches+=pool.matches-initialGames; save(startTitle.winner);
  console.log(JSON.stringify({event:'initial-league',winner:best!.id,score:startTitle.score,games:pool.matches}));
  let lastPrint=elapsed();
  while (performance.now()<trainUntil && league.epoch<epochLimit) {
    league.epoch++;
    const independentStart=pool.matches;
    await rivals.update(pool,log);
    trainMatches+=pool.matches-independentStart;
    for (const l of rng.shuffle([...lines])) {
      for (let j=0; j<stepsPerEpoch && performance.now()<trainUntil; j++) {
        const before=pool.matches;
        await evolve(l,league,pool,rng,ranges.training,population,log);
        trainMatches+=pool.matches-before;
      }
    }
    const before=pool.matches;
    const result=await promote(league,pool,devRng,ranges.development,official?3:2,log);
    devMatches+=pool.matches-before;
    save(result.winner);
    if (elapsed()-lastPrint>45000 || league.epoch===1) {
      console.log(JSON.stringify({event:'league',epoch:league.epoch,seconds:elapsed()/1000,
        winner:result.winner.id,score:result.score,groups:result.groups,matches:pool.matches}));
      lastPrint=elapsed();
    }
  }
  const remaining=Math.max(0,deadline-performance.now());
  const rate=pool.matches/Math.max(1,elapsed());
  const level=cli.level?Number(cli.level):Math.min(3,Math.max(official?0.65:0.12,remaining*rate*0.47/150000));
  const before=pool.matches;
  log('selection-start',{epoch:league.epoch,remainingSeconds:remaining/1000,level});
  finalResult=await finals(league,pool,devRng,ranges.development,held,holdRandom,rivals.field(4),
    level,deadline,log,save);
  devMatches+=pool.matches-before;
  freeze('completed development tournament');
}
try { await run(); } catch (e) {
  if (!finished) {
    log('error',{message:String(e),stack:e instanceof Error?e.stack:undefined});
    console.error(e);
    if (best) freeze('interrupted, latest completed selection');
    else { pool?.close(); clearTimeout(timer); }
    process.exitCode=1;
  }
}
