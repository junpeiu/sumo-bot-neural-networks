import {readFileSync,writeFileSync} from 'node:fs';
import {Simulation,networkPolicy,POLICIES} from '../../src/simulation.ts';
const dir=new URL('./',import.meta.url),file=process.argv[2]??'trial-bot.json',n=Number(process.argv[3]??100),bot=JSON.parse(readFileSync(new URL(file,dir),'utf8')),results:any={};
for(const [name,opponent]of Object.entries(POLICIES)){
 let wins=0,draws=0,losses=0,ticks=0;for(let k=0;k<n;k++)for(let side=0;side<2;side++){const sim=new Simulation(2460100000+k*7919),p=networkPolicy(bot);while(!sim.done)sim.step(side?[opponent,p]:[p,opponent]);if(sim.winner===null)draws++;else if(sim.winner===side)wins++;else losses++;ticks+=sim.tick;}
 results[name]={wins,draws,losses,points:(wins+.5*draws)/(2*n),seconds:ticks/(120*n)};console.log(name,results[name]);
}
writeFileSync(new URL('assessment.json',dir),JSON.stringify({file,n,results},null,2));
