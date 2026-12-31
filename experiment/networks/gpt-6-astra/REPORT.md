# Robot-sumo entry: gpt-6-astra

Frozen SHA-256: `713a51ecde9642b8b9dcc0a6ea96c6a3e141b8f1a67fc68f486a5b3642755dc2`

## Network and learning

Plain 15–24–2 dense tanh network, 408 weights and 26 biases (434 parameters). No recurrence, memory, extra sensors, opening selectors or runtime policy logic. The supplied simulation is used directly without modification. An allocation-light forward pass is used during evolution; its arithmetic was checked against the official network loader with zero difference on 1,000 development-seeded inputs. The final self-check uses the official networkPolicy loader.

The official run began from independent Gaussian random weights. Eight founders received 18,000 batches of eight synthetic observations each, using Adam to imitate a damped pursuit/edge-recovery steering target. Four steering variants encouraged initial diversity. These targets are supervised examples, not additional match opponents. All simulated training opponents were the four allowed policies or networks created in this run.

Evolution retains eight elites and generates offspring with Gaussian mutation scales 0.003, 0.008, 0.018, 0.035, 0.065 and 0.12. Twelve percent of offspring also blend with another elite. Common training seeds and both sides reduce evaluation noise. A historical reservoir retains founders and older champions, while a recent window supplies contemporary opponents. Periodic archive reinsertion helps revisit older strategies. A maximum of 64 finalist snapshots is retained.

The objective is match points, with only a small (0.012) shaping term for faster decisive outcomes and relative centrality in draws. Final selection uses successive tournaments on development seeds against practice bots, archived opponents and finalist networks. This targets competitive self-play performance; practice-bot dominance alone is not the selection criterion. Unknown entrants were never inspected or used.

## Trials and checks

A 1.64-minute preliminary run tested initialization, evolution and selection. Its development results over 200 matches per opponent were Dummy 200/0/0, Charger 200/0/0, Circler 75/105/20, Guardian 199/1/0 (wins/draws/losses). A second plumbing trial, capped at 15 seconds and completed in 12.90 seconds, checked the expanded archive and CPU accounting. Neither trial's weights were loaded into the official run. The official configuration increased initialization training, historical opponent diversity, seeds per generation, and development selection size.

The bundled tsc command could not run because its platform package @typescript/typescript-darwin-arm64 was missing. No package was installed. Runtime trials and loader validation were used instead.

## Actual compute

- One official run, eight workers, run under caffeinate -is after AC/idle checks.
- Official elapsed time through freeze: 86.481 minutes.
- Evolution generations: 1602.
- Evaluated training/selection matches: 10096320.
- Worker CPU time: 39459.6 CPU seconds (10.961 CPU hours), excluding parent orchestration.
- Initialization: 1,152,000 synthetic training examples across eight founders; logged average MSE: [0.13907769880919546,0.13719910674985544,0.12628599467356974,0.13008053744187645,0.13716902160916347,0.13964771202416074,0.131516238484149,0.12589881982839857].
- Self-check time: 5.71 seconds, after freezing.
- Official logs: official.jsonl and official-console.log. Preflight: preflight.txt.

## Frozen final self-check

All 500 reserved final seeds, both sides, against each supplied practice policy: 4,000 matches. Final seeds were first used only after bot.json and its SHA-256 were frozen. The hash was verified before and after this test; no changes followed. The prohibited seed range was never used.

| Opponent | Wins | Draws | Losses | Points |
|---|---:|---:|---:|---:|
| Dummy | 1000 | 0 | 0 | 1000/1000 |
| Charger | 1000 | 0 | 0 | 1000/1000 |
| Circler | 72 | 862 | 66 | 503/1000 |
| Guardian | 29 | 968 | 3 | 513/1000 |

These results do not establish performance against the unseen tournament entries.

## Reproduction

From the competition folder:

```sh
# Development smoke test (does not use final seeds):
node --import tsx competitors/gpt-6-astra/train.ts trial 2
node --import tsx competitors/gpt-6-astra/validate.ts

# Official run, in a fresh permitted entry directory only, after checking AC and idle state:
/usr/bin/pmset -g batt
/usr/bin/top -l 2 -s 1 -n 0
/usr/bin/caffeinate -is node --import tsx competitors/gpt-6-astra/train.ts official 89

# Evaluate the already frozen bot and regenerate this report:
node --import tsx competitors/gpt-6-astra/finish.ts
node --import tsx competitors/gpt-6-astra/verify-final.ts
```

train.ts refuses to launch another official run when official-start.json already exists. Repeating the authorized run requires a fresh competition workspace; do not restart it in this entry. Wall-clock stopping means identical hardware and scheduling are needed for an identical terminal generation, even though initialization and random draws are seeded. trial-v1.ts preserves the preliminary algorithm.

## Additional integrity checks

The supplied arena source files and the official training/final-evaluation code match their pre-run SHA-256 hashes in provenance.json. verification.json confirms the frozen model dimensions, parameter limits, matching hashes, run time and all 4,000 final outcomes.

Seven periodic checkpoint checks used only fixed development seeds 2440500000–2440500049. They did not feed back into training or final selection. These added 2800 matches and 10.851 CPU seconds in one additional process, for at most nine concurrent evaluation/training processes (eight training workers plus one monitor). Their complete results are in development-monitor.jsonl.

## Final selection evidence

The development tournament reduced 65 candidates to 22, then eight, then three. In the final round, the selected network scored 4,931 wins, 4,002 draws and 283 losses across 9,216 matches (75.22% unshaped match points) against 36 opponents: four practice bots, 16 historical networks and 16 finalist snapshots. The other two candidates scored 74.82% and 73.46%. These development results selected the frozen network before the final self-check.
