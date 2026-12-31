import {readFileSync,writeFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {Simulation,networkPolicy,POLICIES} from '../../src/simulation.ts';
const dir=new URL('./',import.meta.url),body=readFileSync(new URL('bot.json',dir));
const hash=createHash('sha256').update(body).digest('hex');
const expected=readFileSync(new URL('bot.sha256',dir),'utf8').split(/\s/)[0];
const frozen=JSON.parse(readFileSync(new URL('freeze.json',dir),'utf8'));
if(hash!==expected||hash!==frozen.sha256)throw Error('Frozen hash mismatch');
const reservation=JSON.parse(readFileSync(new URL('../../reservation.json',dir),'utf8'));
const bot=JSON.parse(body.toString());
if(Object.keys(bot).join(',')!=='layers')throw Error('Only a plain dense network is permitted');
const start=Date.now(),results:any={sha256:hash,source:'src/simulation.ts and networkPolicy',seeds:reservation.final,sides:2,results:{}};
for(const [name,opponent]of Object.entries(POLICIES)){
 let wins=0,draws=0,losses=0,ticks=0;const games:any[]=[];
 for(let seed=reservation.final[0];seed<=reservation.final[1];seed++)for(let side=0;side<2;side++){
  const sim=new Simulation(seed),net=networkPolicy(bot);while(!sim.done)sim.step(side?[opponent,net]:[net,opponent]);
  const outcome=sim.winner===null?'D':sim.winner===side?'W':'L';if(outcome==='W')wins++;else if(outcome==='L')losses++;else draws++;ticks+=sim.tick;games.push({seed,side,outcome,ticks:sim.tick});
 }
 results.results[name]={wins,draws,losses,points:wins+.5*draws,winRate:wins/1000,scoreRate:(wins+.5*draws)/1000,meanSeconds:ticks/60000};
 writeFileSync(new URL(`final-${name}.json`,dir),JSON.stringify(games));console.log(name,results.results[name]);
}
results.wallSeconds=(Date.now()-start)/1000;
if(createHash('sha256').update(readFileSync(new URL('bot.json',dir))).digest('hex')!==hash)throw Error('Bot changed during self-check');
writeFileSync(new URL('selfcheck.json',dir),JSON.stringify(results,null,2));console.log(JSON.stringify(results,null,2));
