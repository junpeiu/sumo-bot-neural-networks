# Neural robot-sumo submission

Frozen bot: `bot.json`  
SHA-256: `eda3ea4266fb00d4227112fc6ca981a61f0dcae62eac05b5a59929df8744d4e8`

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

- Start: 2026-11-13T13:29:40.738Z; recorded freeze: 2026-11-13T14:58:38.737Z.
- Wall time through freeze: 5338.000 seconds (88.967 minutes).
- Evaluation workers: 8; logical CPUs: 10.
- Completed match evaluations including selection: 9,761,088.
- Last recorded generation: 578.
- Process CPU usage, including worker threads: 39295.142 CPU seconds (10.915 CPU hours).
- Preflight: 86.77% idle and AC power; run launched under caffeinate -is.
- One official run only, initialized from random weights; no trial checkpoint was loaded. The trainer has an 89-minute wall-clock limit and refuses another official start.

Preparation timing caveat: preparation-file timestamps begin around 09:31 UTC and the official start is 2026-11-13T13:29:40.738Z. Large scheduling/clock interruptions occurred before the official run, including the interrupted short trial. This recorded host-time span exceeds 60 minutes; I cannot certify compliance with the preparation wall-clock condition. The official training budget was not restarted or extended to replace lost time.

## Frozen final self-check

The bot was hashed before accessing final seeds. Each of the 500 reserved final seeds was played from both sides against every practice bot: 4,000 games in total. No weights changed after the freeze. Hash agreement was checked again after evaluation.

| Opponent | Wins | Draws | Losses | Points |
|---|---:|---:|---:|---:|
| Dummy | 1000 | 0 | 0 | 1000/1000 |
| Charger | 848 | 7 | 145 | 851.5/1000 |
| Circler | 690 | 247 | 63 | 813.5/1000 |
| Guardian | 677 | 322 | 1 | 838/1000 |

Self-check runtime: 6.856 seconds. Per-game outcomes are retained in final-*.json; aggregate results are in selfcheck.json. These practice results do not establish a head-to-head ranking against unseen entrants.

## Reproduction and logs

See COMMANDS.md for verification, trial/reproduction, official-launch, and frozen self-check commands. official.log and official.jsonl record the official run; official-start.json, preflight.json, selection.json, checkpoint.json, freeze.json, and bot.sha256 retain provenance and selection state. No files outside this competitor directory were authored, and src/ was not modified. No agents, web, cloud, pretrained weights, ML libraries, or additional packages were used.
