import {readFileSync,existsSync} from 'node:fs';
const dir=new URL('./',import.meta.url),events=readFileSync(new URL('official.jsonl',dir),'utf8').trim().split('\n').map(s=>JSON.parse(s)),last=events.at(-1),sel=events.findLast(e=>e.event==='selection');
console.log(JSON.stringify({event:last.event,elapsedMinutes:last.elapsedSeconds/60,generation:last.generation??sel?.generation,matches:last.gameCount??sel?.gameCount,selectionScore:sel?.score,practiceRecords:sel?.records?.slice(0,3),frozen:existsSync(new URL('freeze.json',dir))}));
