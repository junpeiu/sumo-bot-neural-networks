import { createHash } from 'node:crypto';
import { existsSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { fileURLToPath } from 'node:url';
import { decode } from './network.ts';
import type { Network } from '../../src/simulation.ts';

// Post-run work only. The waiting process performs no simulations until
// the training process has closed its worker pool and recorded the freeze.
const dir=dirname(fileURLToPath(import.meta.url));
const read=(f:string)=>readFileSync(join(dir,f),'utf8');
const json=(f:string)=>JSON.parse(read(f));
const write=(f:string,data:string)=>{
  writeFileSync(join(dir,f+'.pending'),data);
  renameSync(join(dir,f+'.pending'),join(dir,f));
};
if (process.argv.includes('--wait'))
  while (!existsSync(join(dir,'official-run.json'))) await delay(5000);
const run=json('official-run.json'), hash=read('bot.sha256').trim().split(/\s+/)[0];
const digest=(data:string)=>createHash('sha256').update(data).digest('hex');
const checkpoint=json('checkpoint.json');
if (!run.official || run.hash!==hash || digest(read('bot.json'))!==hash ||
    digest(JSON.stringify(decode(checkpoint.net))+'\n')!==hash) throw Error('Frozen checkpoint mismatch');
if (!existsSync(join(dir,'self-check.json'))) await import('./self-check.ts');
const check=json('self-check.json'), model:Network=json('bot.json');
if (check.hash!==hash || check.games!==4000 || read('self-check.csv').trimEnd().split('\n').length!==4001)
  throw Error('Final evaluation is incomplete');
const log=read('official.jsonl').trimEnd().split('\n').map(line=>JSON.parse(line));
const bracket=log.filter(e=>e.kind==='final-selection').at(-1);
const pre=json('preflight.json'), seeds=json('../../reservation.json');
const minutes=Number((run.seconds/60).toFixed(3));
const count=(n:number)=>n.toLocaleString('en-US');
const pct=(p:number)=>(p*100).toFixed(1)+'%';
const utc=(s:string)=>new Date(s).toISOString().slice(11,19)+' UTC';
const weights=model.layers.reduce((n,l)=>n+l.weights.reduce((m,r)=>m+r.length,0),0);
const biases=model.layers.reduce((n,l)=>n+l.biases.length,0);
const selection=bracket?
  'Development matches screened the archive, then a broader opponent panel contributed 62% and a paired finalist round-robin contributed 38% of the selection score.':
  'The latest completed development selection supplied the frozen checkpoint at the stopping condition.';
const method={
  summary:'The population began with random networks, including some that learned steering from sensor examples. Evolution selected networks that earned points against practice bots, past champions and specialist challengers. The final tournament also tested candidates against a separately trained population.',
  details:[
    {label:'Algorithm',value:'Adam steering warm-up, structured random openings and rank-based covariance matrix adaptation in a population league.'},
    {label:'Candidates per generation',value:'32 in each main-league update and 24 in each independent or knockout-specialist update.'},
    {label:'Trained against',value:'Dummy, Charger, Circler, Guardian and networks created during this run.'},
    {label:'What it is rewarded for',value:'Wins and draws, with small training bonuses for ring position and decisive finishes. Knockout specialists receive less credit for draws.'},
    {label:'Self-play',value:'Sixteen main lineages face current leaders, past champions and opponents that trouble them. Five independent lineages train in a separate population.'},
    {label:'How the final network was picked',value:selection},
    {label:'Workers',value:String(run.workers)+' match workers and one coordinator.'},
  ],
  network:run.network,trainingMinutes:minutes,
};
write('method.json',JSON.stringify(method,null,2)+'\n');
type Score={wins:number;draws:number;losses:number;points:number};
const wdl=(s:Score)=>[s.wins,s.draws,s.losses].join(' / ');
const resultRows=Object.entries(check.opponents as {[name:string]:{side0:Score;side1:Score;total:Score}})
  .map(([name,s])=>'| '+[name,wdl(s.side0),wdl(s.side1),wdl(s.total),s.total.points+' / 1,000'].join(' | ')+' |');
const start=log[0], rivalRounds=log.filter(e=>e.kind==='independent-league').length;
const selectionText=bracket?
  'The last field had '+bracket.fieldOpponents.length+' opponent slots and '+bracket.fieldPairedSeeds+' development starts per slot from each side. The '+bracket.bracketOrder.length+' finalists played each pair on '+bracket.bracketPairedSeeds+' common starts from both sides. The selected network earned '+pct(run.selection.head)+' of available points against the other finalists and '+pct(run.selection.groups.independent)+' against the independent field.':
  'The trainer recorded its stopping condition as '+run.reason+'.';
const pilotRows:string[]=[];
if (existsSync(join(dir,'trials/knockout-pilot/pilot.json'))) {
  const drill=json('trials/knockout-pilot/pilot.json');
  pilotRows.push('| knockout-pilot | '+(drill.seconds/60).toFixed(2)+' | '+count(drill.matches)+' | Four specialists |');
}
for (const tag of ['league-pilot','mixed-league','full-pilot']) {
  const path='trials/'+tag+'/trial-run.json';
  if (existsSync(join(dir,path))) {
    const p=json(path);
    pilotRows.push('| '+[tag,(p.seconds/60).toFixed(2),count(p.completedPoolMatches),p.network].join(' | ')+' |');
  }
}
const commandBlock=[
  '```sh','entry=competitors/gpt-6.3-astra','export TMPDIR="$PWD/$entry/tmp"',
  'export TSX_DISABLE_CACHE=1','mkdir -p "$TMPDIR"','node --import tsx "$entry/launch.ts"',
  'node --import tsx "$entry/handin.ts"','```',
].join('\n');
const report=[
  '# Robot sumo entry',
  'The frozen network is **'+run.network+'**, with '+count(weights)+' weights and '+count(biases)+' biases. Its only inputs are the 15 arena sensors. Each dense layer applies tanh, and the two outputs are the wheel powers. The official league selected candidate `'+run.winner+'` from the '+run.family+' lineage.',
  '**SHA-256**  `'+hash+'`',
  '## Final self-check',
  'The frozen network earned **'+count(check.total.points)+' of 4,000 points** ('+pct(check.total.points/4000)+'). The check loaded the submission with the supplied `networkPolicy` and played all 500 reserved final seeds ('+seeds.final.join(' through ')+') from each side against every practice bot. The organizers determine the external ranking in their held-back round-robin.',
  ['| Opponent | Entry on side 0, W / D / L | Entry on side 1, W / D / L | Total W / D / L | Points |',
    '|---|---:|---:|---:|---:|',...resultRows,
    '| **Total** | | | **'+wdl(check.total)+'** | **'+count(check.total.points)+' / 4,000** |'].join('\n'),
  'The checker verified the frozen hash before and after the games. Each row of [self-check.csv](self-check.csv) records the seed, side, result, duration in ticks and end condition. [self-check.json](self-check.json) contains the totals.',
  '## Training and selection',
  'The official run initialized fresh random weights. Eight steering styles first learned action targets from synthetic sensor positions and observations from legal matches. Adam fitted the wheel logits. Separate searches sampled dense networks with different approach angles, braking, edge responses and timed changes in motor power. Every match used the supplied `Simulation`.',
  'Sixteen main lineages evolved in batches of 32. Some searched paired steering units, some searched independently gated motor responses, and others added late manoeuvres or learned to combine two earlier networks. A challenger trained against a fixed champion for several epochs. The other lineages faced current winners, past winners, specialists, random networks and the four practice bots. Five independent lineages evolved separately and entered the final development evaluation.',
  'Main training used wins and half-point draws, plus a small tiebreak for relative ring position and quick victories. Designated challengers received less credit for draws so they would explore ways to break a stationary push. Promotion used match outcomes. The development field score also gave weight to the weakest quarter of matchups against the main league and its archive.',
  selection+' '+selectionText,
  '## Short trials',
  'Direct-pursuit founders frequently drew against each other. A knockout-focused pilot scored 100% against Charger and 98.9% against Guardian across 90 development games per opponent, then earned 0.94% against the first league winner in 160 games. That result motivated preserving specialists as training opponents and selecting for head-to-head play. The mixed-league pilot later scored 67.5% against the first pilot winner over 200 games.',
  ['| Pilot | Wall minutes | Worker-evaluated matches | Selected network |','|---|---:|---:|---|',...pilotRows].join('\n'),
  'The build and short trials occupied about 35 minutes. The last pilot ended at 18:34:56 UTC. The official trainer used the reservation and its own random initializations. The fast training evaluator matched the reference wheel values exactly on 7,133 observation comparisons, including the conditional and composite network families.',
  '## Official compute',
  'The '+pre.cpu+' had '+pre.logicalCpus+' logical CPUs. The launcher measured '+pre.idleFractions.map(pct).join(' and ')+' CPU idle in consecutive five-second samples, confirmed AC power and verified the arena manifest. It launched the trainer under `caffeinate -is`.',
  ['| Measurement | Actual value |','|---|---:|',
    '| Official interval | '+utc(run.started)+' to '+utc(run.ended)+' |',
    '| Official wall time | '+minutes.toFixed(3)+' minutes |',
    '| Match workers | '+run.workers+' |',
    '| Worker CPU time through final replies | '+(run.workerProcessCpuSeconds/3600).toFixed(3)+' core-hours |',
    '| Coordinator CPU time | '+run.coordinatorCpuSeconds.toFixed(1)+' seconds |',
    '| Main league | '+count(run.generations)+' generation updates across '+run.epochs+' epochs |',
    '| Independent league | '+rivalRounds+' rounds |',
    '| Warm-up arena matches | '+count(run.warmMatches)+' |',
    '| Worker matches on training seeds | '+count(run.trainMatches)+' |',
    '| Worker matches on development seeds | '+count(run.devMatches)+' |',
    '| Total completed worker matches | '+count(run.completedPoolMatches)+' |',
    '| Physics ticks in worker matches | '+count(run.simulatedPoolTicks)+' |'].join('\n'),
  'The initialization seed was `'+run.seed+'`. Training sampled '+start.trainRange.join(' through ')+' and selection sampled '+start.developmentRange.join(' through ')+'. The self-check followed the freeze. [official.jsonl](official.jsonl) records the searches, promotions, finalist scores and freeze. [official-run.json](official-run.json) and [preflight.json](preflight.json) contain the compute and launch records.',
  '## Reproduce',
  'In a fresh copy of the competition kit, place the submitted TypeScript sources in the entry directory and run these commands from the kit root. The wall-clock budget and measured match throughput determine the number of completed generations and the final panel sizes.',
  commandBlock,
  'For the frozen submission, `self-check.ts` reruns the 4,000 games after validating the official hash. `diagnostics.ts --forward-only` checks the training forward pass against the arena loader. `handin.ts` also regenerates the network from [checkpoint.json](checkpoint.json) in memory and checks its digest against [bot.sha256](bot.sha256).',
].join('\n\n')+'\n';
write('REPORT.md',report);
console.log(JSON.stringify({event:'hand-in-complete',hash,network:run.network,minutes,points:check.total.points}));
