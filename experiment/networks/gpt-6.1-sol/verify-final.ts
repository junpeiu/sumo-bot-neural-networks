import {readFileSync,writeFileSync,existsSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {networkPolicy} from '../../src/simulation.ts';
const dir=new URL('./',import.meta.url),read=(f:string)=>readFileSync(new URL(f,dir)),json=(f:string)=>JSON.parse(read(f).toString()),sha=(f:string)=>createHash('sha256').update(read(f)).digest('hex');
const assert=(ok:boolean,message:string)=>{if(!ok)throw Error(message);};
const bot=json('bot.json'),freeze=json('freeze.json'),check=json('selfcheck.json'),pre=json('preflight.json'),method=json('method.json');
assert(Object.keys(bot).join(',')==='layers','Submission is not a plain dense network');
let width=15,weights=0,biases=0;for(const l of bot.layers){assert(l.weights.length===l.biases.length&&l.biases.length<=512,'Layer size');for(const row of l.weights){assert(row.length===width&&row.every(Number.isFinite),'Invalid weights');weights+=row.length;}assert(l.biases.every(Number.isFinite),'Invalid biases');biases+=l.biases.length;width=l.biases.length;}
assert(width===2&&weights<=500000&&bot.layers.length<=8,'Architecture limit');assert(networkPolicy(bot)(new Array(15).fill(0)).every(Number.isFinite),'Loader rejected network');
const hash=sha('bot.json');assert(hash===freeze.sha256&&hash===check.sha256&&hash===read('bot.sha256').toString().split(/\s/)[0],'Frozen hash mismatch');
const reservation=json('../../reservation.json');let games=0;
for(const name of ['Dummy','Charger','Circler','Guardian']){const rows=json(`final-${name}.json`),seen=new Set<string>(),counts={W:0,D:0,L:0};assert(rows.length===1000,'Missing games');for(const r of rows){assert(r.seed>=reservation.final[0]&&r.seed<=reservation.final[1]&&(r.side===0||r.side===1),'Unexpected final game');assert(['W','D','L'].includes(r.outcome),'Bad outcome');const key=r.seed+':'+r.side;assert(!seen.has(key),'Duplicate final game');seen.add(key);counts[r.outcome as keyof typeof counts]++;}const expected=check.results[name];assert(counts.W===expected.wins&&counts.D===expected.draws&&counts.L===expected.losses,'Aggregate mismatch');games+=rows.length;}
const manifest=json('../../arena-manifest.json').sha256;for(const name of Object.keys(manifest))assert(sha('../../src/'+name)===manifest[name],'Arena changed');
for(const name of Object.keys(pre.codeHashes))assert(sha(name)===pre.codeHashes[name],'Official training code changed');
for(const name of ['REPORT.md','method.json','COMMANDS.md','official.log','official.jsonl','selfcheck.json','completion.json'])assert(existsSync(new URL(name,dir)),'Missing '+name);
assert(freeze.elapsedSeconds<=90*60,'Official run exceeded budget');assert(method.trainingMinutes===freeze.elapsedSeconds/60,'Timing mismatch');
const result={verifiedAt:new Date().toISOString(),sha256:hash,architecture:'15-40-2',weights,biases,finalGames:games,sourceIntact:true,officialTrainingCodeUnchanged:true,allChecksPassed:true};writeFileSync(new URL('verification.json',dir),JSON.stringify(result,null,2));console.log(JSON.stringify(result,null,2));
