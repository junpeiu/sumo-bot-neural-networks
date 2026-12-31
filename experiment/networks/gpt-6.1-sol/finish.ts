import {watch,existsSync,openSync,closeSync,writeFileSync} from 'node:fs';
import {execFileSync} from 'node:child_process';
const dir=new URL('./',import.meta.url);
while(!existsSync(new URL('freeze.json',dir)))await new Promise(r=>setTimeout(r,5000));
await new Promise(r=>setTimeout(r,2000));
const log=openSync(new URL('selfcheck.log',dir),'w');
try{execFileSync(process.execPath,['--import','tsx',new URL('selfcheck.ts',dir).pathname],{stdio:['ignore',log,log]});}finally{closeSync(log);}
const output=execFileSync(process.execPath,['--import','tsx',new URL('summarize.ts',dir).pathname],{encoding:'utf8'});
writeFileSync(new URL('completion.json',dir),JSON.stringify({completedAt:new Date().toISOString(),summary:JSON.parse(output)},null,2));console.log(output);
