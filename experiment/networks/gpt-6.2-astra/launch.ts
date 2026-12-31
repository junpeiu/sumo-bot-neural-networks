import { execFileSync, spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { cpus } from 'node:os';
import { dirname, join } from 'node:path';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { setTimeout as delay } from 'node:timers/promises';
import { fileURLToPath } from 'node:url';

const here=dirname(fileURLToPath(import.meta.url));
if (existsSync(join(here,'official.jsonl')) || existsSync(join(here,'bot.json')))
  throw Error('The official run has already been started in this entry directory');
const manifest=JSON.parse(readFileSync(join(here,'../../arena-manifest.json'),'utf8')).sha256;
for (const [name,expected] of Object.entries(manifest)) {
  if (!/^[a-z]+\.ts$/.test(name)) throw Error('Invalid arena manifest path');
  if (createHash('sha256').update(readFileSync(join(here,'../../src',name))).digest('hex')!==expected)
    throw Error('Arena hash differs for '+name);
}
function cpuTotals() {
  return cpus().reduce((s,c)=>{
    s.idle+=c.times.idle;
    s.total+=Object.values(c.times).reduce((a,b)=>a+b,0);
    return s;
  },{idle:0,total:0});
}
function power() { return execFileSync('pmset',['-g','batt'],{encoding:'utf8'}).trim(); }
async function sampleIdle() {
  const a=cpuTotals(); await delay(5000); const b=cpuTotals();
  return (b.idle-a.idle)/(b.total-a.total);
}
for (;;) {
  const startPower=power(), idle=[await sampleIdle(),await sampleIdle()], endPower=power();
  const ready=startPower.includes("'AC Power'") && endPower.includes("'AC Power'") && idle.every(v=>v>=0.90);
  const check={time:new Date().toISOString(),ready,startPower,endPower,idleFractions:idle,
    sampleSeconds:5,cpu:cpus()[0].model,logicalCpus:cpus().length,arenaMatchesManifest:true};
  console.log(JSON.stringify({event:ready?'ready':'ready-waiting-for-idle-ac',...check}));
  if (ready) {
    writeFileSync(join(here,'preflight.json'),JSON.stringify(check,null,2)+'\n');
    break;
  }
  await delay(30000);
}
mkdirSync(join(here,'tmp'),{recursive:true});
const args=['-is',process.execPath,'--import','tsx',join(here,'train.ts'),'--official'];
const child=spawn('caffeinate',args,{stdio:'inherit',env:{...process.env,
  TMPDIR:join(here,'tmp'),TSX_DISABLE_CACHE:'1',SUMO_AC_IDLE_LAUNCH:'1'}});
const code=await new Promise<number>((resolve,reject)=>{
  child.once('error',reject);
  child.once('exit',(status,signal)=>resolve(signal?1:(status??1)));
});
process.exitCode=code;
