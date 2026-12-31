import { readFileSync, writeFileSync } from 'node:fs';
import { Simulation, networkPolicy, POLICIES, random } from '../../src/simulation.ts';
const path=process.argv[2]??'competitors/gpt-6-astra/trial-bot.json';
const net=JSON.parse(readFileSync(path,'utf8'));if(Object.keys(net).join(',')!=='layers')throw Error('Not a plain network');const p=networkPolicy(net);const rng=random(2440090000);
let maxDifference=0;for(let k=0;k<1000;k++){const o=Array.from({length:15},()=>rng()*2-1);let a=o;for(const l of net.layers)a=l.weights.map((row:number[],i:number)=>{let z=l.biases[i];for(let j=0;j<row.length;j++)z+=row[j]*a[j];return Math.tanh(z);});const b=p(o);maxDifference=Math.max(maxDifference,Math.abs(a[0]-b[0]),Math.abs(a[1]-b[1]));}if(maxDifference>1e-12)throw Error('Runner mismatch');
const result:any={maxDifference,architecture:[15,...net.layers.map((x:any)=>x.biases.length)],results:{}};
for(const [name,q]of Object.entries(POLICIES)){let win=0,draw=0,loss=0;for(let seed=2440010000;seed<2440010100;seed++)for(let side=0;side<2;side++){const s=new Simulation(seed);while(!s.done)s.step(side?[q,p]:[p,q]);if(s.winner===side)win++;else if(s.winner===null)draw++;else loss++;}result.results[name]={win,draw,loss};}console.log(JSON.stringify(result,null,2));writeFileSync('competitors/gpt-6-astra/validation.json',JSON.stringify(result,null,2));
