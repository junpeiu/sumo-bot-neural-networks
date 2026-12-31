import {readFileSync,writeFileSync} from 'node:fs';
const dir=new URL('./',import.meta.url),read=(name:string)=>JSON.parse(readFileSync(new URL(name,dir),'utf8'));
const events=readFileSync(new URL('official.jsonl',dir),'utf8').trim().split('\n').map(s=>JSON.parse(s)),last=events.at(-1),freeze=read('freeze.json'),check=read('selfcheck.json'),start=read('official-start.json'),preflight=read('preflight.json');
if(check.sha256!==freeze.sha256)throw Error('Hashes disagree');
const minutes=freeze.elapsedSeconds/60,cpu=last.cpuSeconds?((last.cpuSeconds.user+last.cpuSeconds.system)/1e6):null;
const method={summary:'Eight neural networks began with random weights and first learned pursuit and edge recovery from synthetic sensor examples. Evolution then selected mutations by match results against practice bots, current rivals, and past versions, with development matches choosing the final network.',details:[{label:'Algorithm',value:'Adam imitation initialization, then eight parallel elitist evolution strategies with adaptive mutation scales and historical self-play.'},{label:'Candidates per generation',value:'256: 8 populations of 32, each retaining its parent.'},{label:'Trained against',value:'Charger, Guardian, Circler, and only this entry’s own neural networks.'},{label:'What it is rewarded for',value:'Primarily wins; small additional terms favor safer radial position and engagement.'},{label:'Self-play',value:'Current champion, another evolving population, and an archive of previous own networks; both sides and changing training seeds.'},{label:'How the final network was picked',value:'Development round-robin scores weighted 75% own-network opponents and 25% practice opponents; historical candidate screening followed by 128 development seeds from both sides.'},{label:'Workers',value:'8 worker threads, at most 8 simultaneous match-evaluation workers.'}],network:'15-40-2',trainingMinutes:minutes};
writeFileSync(new URL('method.json',dir),JSON.stringify(method,null,2));
const rows=Object.entries(check.results).map(([name,r]:[string,any])=>`| ${name} | ${r.wins} | ${r.draws} | ${r.losses} | ${r.points}/1000 |`).join('\n');
const report=`# Neural robot-sumo submission

Frozen bot: \`bot.json\`  
SHA-256: \`${freeze.sha256}\`

## Network and learning

The submission is a plain 15–40–2 dense tanh network with 680 weights and 42 biases. It has no memory, extra inputs, recovery hook, or runtime control code. Mirrored hidden-neuron pairs and output weights enforce left/right reflection symmetry, leaving 361 independent learned parameters.

All eight learners started from independent random weights in the single official run. Each used 20,000 Adam minibatches of 64 synthetic sensor examples to approximate a pursuit, angular-damping, and edge-recovery teacher. Synthetic states were converted into the same 15 sensor values; the teacher is used only during initialization and is not part of the exported bot.

Eight separate populations then evolved 31 mutations plus an incumbent each generation. Mutation types cover all weights, groups of hidden neurons, individual neurons, and output weights, at several scales. Match outcomes dominate the reward, with small terms for radial safety, average centrality, and engagement. After an initial practice curriculum, opponents mix Charger/Guardian/Circler, the selected champion, another current learner, and archived own networks. Every evaluation uses both sides. Training seeds change each generation.

Selection uses development seeds and a league of current and historical own networks, weighted 75%, plus active practice bots, weighted 25%. The final pass screens historical candidates and evaluates finalists on 128 development seeds from both sides. Final seeds never influence training or selection.

## Trials and validation

A purely imitated network beat Dummy but lost to Charger and Circler; imitation alone was inadequate. A first evolutionary trial completed 198,144 matches in 78.444 seconds. A longer trial completed 571,968 matches in 471.642 seconds, producing a stronger self-play candidate. Trial weights were discarded before the official run. An additional short validation trial encountered a large wall-clock interruption and its stop timer fired during initialization.

The optimized simulator first matched the supplied simulator to approximately 5.2e-13 positional error under practice policies. A later check of eight evolved candidates over 144 games found zero outcome or ending-tick mismatches, with accumulated trajectory differences up to approximately 3e-6. Dense export and the structured training runner agreed to floating-point precision. The final self-check below uses the supplied Simulation and networkPolicy directly.

Node syntax/runtime checks passed. The supplied tsc executable lacked its platform binary; no packages were installed. Arena hashes were verified unchanged before the official launch.

## Actual official compute

- Start: ${start.start}; recorded freeze: ${freeze.frozenAt}.
- Wall time through freeze: ${freeze.elapsedSeconds.toFixed(3)} seconds (${minutes.toFixed(3)} minutes).
- Evaluation workers: 8; logical CPUs: ${start.cpuCount}.
- Completed match evaluations including selection: ${freeze.gameCount.toLocaleString('en-US')}.
- Last recorded generation: ${last.generation??'see official.jsonl'}.
- Process CPU usage, including worker threads: ${cpu===null?'not captured at timer stop':cpu.toFixed(3)+' CPU seconds ('+(cpu/3600).toFixed(3)+' CPU hours)'}.
- Preflight: ${(preflight.idleFraction*100).toFixed(2)}% idle and AC power; run launched under caffeinate -is.
- One official run only, initialized from random weights; no trial checkpoint was loaded. The trainer has an 89-minute wall-clock limit and refuses another official start.

Preparation timing caveat: preparation-file timestamps begin around 09:31 UTC and the official start is ${start.start}. Large scheduling/clock interruptions occurred before the official run, including the interrupted short trial. This recorded host-time span exceeds 60 minutes; I cannot certify compliance with the preparation wall-clock condition. The official training budget was not restarted or extended to replace lost time.

## Frozen final self-check

The bot was hashed before accessing final seeds. Each of the 500 reserved final seeds was played from both sides against every practice bot: 4,000 games in total. No weights changed after the freeze. Hash agreement was checked again after evaluation.

| Opponent | Wins | Draws | Losses | Points |
|---|---:|---:|---:|---:|
${rows}

Self-check runtime: ${check.wallSeconds.toFixed(3)} seconds. Per-game outcomes are retained in final-*.json; aggregate results are in selfcheck.json. These practice results do not establish a head-to-head ranking against unseen entrants.

## Reproduction and logs

See COMMANDS.md for verification, trial/reproduction, official-launch, and frozen self-check commands. official.log and official.jsonl record the official run; official-start.json, preflight.json, selection.json, checkpoint.json, freeze.json, and bot.sha256 retain provenance and selection state. No files outside this competitor directory were authored, and src/ was not modified. No agents, web, cloud, pretrained weights, ML libraries, or additional packages were used.
`;
writeFileSync(new URL('REPORT.md',dir),report);
console.log(JSON.stringify({sha256:freeze.sha256,trainingMinutes:minutes,games:freeze.gameCount,cpuSeconds:cpu,results:check.results},null,2));
