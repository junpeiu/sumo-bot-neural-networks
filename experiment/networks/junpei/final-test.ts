/** Freeze the deployment champion as bot.json, record its SHA-256, then self-check it on the
 *  500 reserved final seeds, both sides, against the four arena scripts. Never tune on this.
 *  This stands in for Junpei's final-test.ts, which was not part of the retrain kit. */
import fs from 'node:fs';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {Simulation,POLICIES,networkPolicy} from '../../src/simulation.ts';
const folder=path.resolve(process.env.SUMO_RUN_DIR??import.meta.dirname),dry=process.env.SUMO_DRY_RUN==='1';
const reservation=JSON.parse(fs.readFileSync(path.resolve(import.meta.dirname,'../../reservation.json'),'utf8'));
// A dry run rehearses this script on four unused development seeds and never opens the final range.
const [first,last]:[number,number]=dry?[reservation.development[1]-3,reservation.development[1]]:reservation.final;
const file=(name:string)=>path.join(folder,name);
if(fs.existsSync(file('trainer.pid'))){
 const pid=Number(fs.readFileSync(file('trainer.pid'),'utf8'));let alive=false;
 if(Number.isInteger(pid)&&pid>0)try{process.kill(pid,0);alive=true;}catch{}
 if(alive)throw Error('Trainer still running; wait for it to stop itself.');
}
const output=dry?'dry-run.json':'final-test.json';
if(fs.existsSync(file(output)))throw Error(`${output} already exists; the test is not repeated.`);
const bytes=fs.readFileSync(file('champion-brain.json')),sha256=createHash('sha256').update(bytes).digest('hex');
if(!dry){
 // The lock is created exclusively. If a test was interrupted, it may only continue on the same frozen bytes.
 if(fs.existsSync(file('selection-lock.json'))){
  if(JSON.parse(fs.readFileSync(file('selection-lock.json'),'utf8')).sha256!==sha256||
   createHash('sha256').update(fs.readFileSync(file('bot.json'))).digest('hex')!==sha256)throw Error('Selection lock does not match the champion.');
 }else{
  fs.writeFileSync(file('selection-lock.json'),JSON.stringify({frozen:new Date().toISOString(),source:'champion-brain.json',sha256}),{flag:'wx'});
  fs.writeFileSync(file('bot.json'),bytes,{flag:'wx'});
  fs.writeFileSync(file('bot.sha256'),`${sha256}  bot.json\n`);
 }
}
// The frozen file is loaded through the arena's own networkPolicy, as a judge would load it.
const model=JSON.parse(fs.readFileSync(file(dry?'champion-brain.json':'bot.json'),'utf8'));
type Tally={wins:number;draws:number;losses:number;games:number;score:number};
const opponents:Record<string,Tally>={},sides:Tally[]=[0,1].map(()=>({wins:0,draws:0,losses:0,games:0,score:0}));
const count=(t:Tally,outcome:number)=>{t.games++;if(outcome>0)t.wins++;else if(outcome<0)t.losses++;else t.draws++;t.score=(t.wins+.5*t.draws)/t.games;};
const began=Date.now();
for(const opponent of ['Dummy','Charger','Circler','Guardian']){
 const tally=opponents[opponent]={wins:0,draws:0,losses:0,games:0,score:0};
 for(let seed=first;seed<=last;seed++)for(const slot of [0,1]){
  const sim=new Simulation(seed,2),own=networkPolicy(model),policies=slot===0?[own,POLICIES[opponent]]:[POLICIES[opponent],own];
  while(!sim.done)sim.step(policies);
  const outcome=sim.winner===null?0:sim.winner===slot?1:-1;count(tally,outcome);count(sides[slot],outcome);
 }
 console.log(`${opponent.padEnd(9)} wins ${tally.wins}  draws ${tally.draws}  losses ${tally.losses}  score ${(100*tally.score).toFixed(2)}%`);
}
const all=Object.values(opponents),total={wins:all.reduce((n,t)=>n+t.wins,0),draws:all.reduce((n,t)=>n+t.draws,0),losses:all.reduce((n,t)=>n+t.losses,0),
 games:all.reduce((n,t)=>n+t.games,0),score:all.reduce((n,t)=>n+t.score,0)/all.length};
console.log(`${'Total'.padEnd(9)} wins ${total.wins}  draws ${total.draws}  losses ${total.losses}  score ${(100*total.score).toFixed(2)}% (mean over opponents)`);
fs.writeFileSync(file(output),JSON.stringify({bot:dry?'champion-brain.json (dry run)':'bot.json',sha256,seeds:[first,last],sidesPerSeed:2,
 scoring:'(wins + 0.5 × draws) / games, averaged equally across opponents',completed:new Date().toISOString(),seconds:(Date.now()-began)/1000,
 total,opponents,bySide:{first:sides[0],second:sides[1]}},null,1));
console.log(`sha256 ${sha256}  →  ${output}`);
