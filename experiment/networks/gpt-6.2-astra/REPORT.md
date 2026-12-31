# Robot sumo entry

The frozen network is **15-31-41-5-8-2**, with 1,997 weights and 87 biases. Its only inputs are the 15 arena sensors. Each dense layer applies tanh, and the two outputs are the wheel powers. The official league selected candidate `v262758` from the flank lineage.

**SHA-256**  `753fb763a9303af1782b13a40a2a6233cbfaf2c42f14322e5218be5bbeded691`

## Final self-check

The frozen network earned **3,280.5 of 4,000 points** (82.0%). The check loaded the submission with the supplied `networkPolicy` and played all 500 reserved final seeds (4191100000 through 4191100499) from each side against every practice bot. The organizers determine the external ranking in their held-back round-robin.

| Opponent | Entry on side 0, W / D / L | Entry on side 1, W / D / L | Total W / D / L | Points |
|---|---:|---:|---:|---:|
| Dummy | 500 / 0 / 0 | 499 / 0 / 1 | 999 / 0 / 1 | 999 / 1,000 |
| Charger | 495 / 2 / 3 | 498 / 0 / 2 | 993 / 2 / 5 | 994 / 1,000 |
| Circler | 157 / 333 / 10 | 186 / 304 / 10 | 343 / 637 / 20 | 661.5 / 1,000 |
| Guardian | 125 / 375 / 0 | 129 / 369 / 2 | 254 / 744 / 2 | 626 / 1,000 |
| **Total** | | | **2589 / 1383 / 28** | **3,280.5 / 4,000** |

The checker verified the frozen hash before and after the games. Each row of [self-check.csv](self-check.csv) records the seed, side, result, duration in ticks and end condition. [self-check.json](self-check.json) contains the totals.

## Training and selection

The official run initialized fresh random weights. Eight steering styles first learned action targets from synthetic sensor positions and observations from legal matches. Adam fitted the wheel logits. Separate searches sampled dense networks with different approach angles, braking, edge responses and timed changes in motor power. Every match used the supplied `Simulation`.

Sixteen main lineages evolved in batches of 32. Some searched paired steering units, some searched independently gated motor responses, and others added late manoeuvres or learned to combine two earlier networks. A challenger trained against a fixed champion for several epochs. The other lineages faced current winners, past winners, specialists, random networks and the four practice bots. Five independent lineages evolved separately and entered the final development evaluation.

Main training used wins and half-point draws, plus a small tiebreak for relative ring position and quick victories. Designated challengers received less credit for draws so they would explore ways to break a stationary push. Promotion used match outcomes. The development field score also gave weight to the weakest quarter of matchups against the main league and its archive.

Development matches screened the archive, then a broader opponent panel contributed 62% and a paired finalist round-robin contributed 38% of the selection score. The last field had 153 opponent slots and 29 development starts per slot from each side. The 15 finalists played each pair on 298 common starts from both sides. The selected network earned 50.4% of available points against the other finalists and 81.6% against the independent field.

## Short trials

Direct-pursuit founders frequently drew against each other. A knockout-focused pilot scored 100% against Charger and 98.9% against Guardian across 90 development games per opponent, then earned 0.94% against the first league winner in 160 games. That result motivated preserving specialists as training opponents and selecting for head-to-head play. The mixed-league pilot later scored 67.5% against the first pilot winner over 200 games.

| Pilot | Wall minutes | Worker-evaluated matches | Selected network |
|---|---:|---:|---|
| knockout-pilot | 0.77 | 130,432 | Four specialists |
| league-pilot | 3.70 | 578,376 | 15-16-2 |
| mixed-league | 5.76 | 747,792 | 15-14-20-2 |
| full-pilot | 5.37 | 652,520 | 15-12-2 |

The build and short trials occupied about 35 minutes. The last pilot ended at 18:34:56 UTC. The official trainer used the reservation and its own random initializations. The fast training evaluator matched the reference wheel values exactly on 7,133 observation comparisons, including the conditional and composite network families.

## Official compute

The Apple M4 had 10 logical CPUs. The launcher measured 92.3% and 91.7% CPU idle in consecutive five-second samples, confirmed AC power and verified the arena manifest. It launched the trainer under `caffeinate -is`.

| Measurement | Actual value |
|---|---:|
| Official interval | 20:08:37 UTC to 21:37:50 UTC |
| Official wall time | 89.218 minutes |
| Match workers | 10 |
| Worker CPU time through final replies | 12.164 core-hours |
| Coordinator CPU time | 57.2 seconds |
| Main league | 8,192 generation updates across 128 epochs |
| Independent league | 128 rounds |
| Warm-up arena matches | 1,792 |
| Worker matches on training seeds | 6,800,648 |
| Worker matches on development seeds | 2,706,194 |
| Total completed worker matches | 9,506,842 |
| Physics ticks in worker matches | 22,545,902,865 |

The initialization seed was `810630371`. Training sampled 810000000 through 819999999 and selection sampled 2510000000 through 2519999999. The self-check followed the freeze. [official.jsonl](official.jsonl) records the searches, promotions, finalist scores and freeze. [official-run.json](official-run.json) and [preflight.json](preflight.json) contain the compute and launch records.

## Reproduce

In a fresh copy of the competition kit, place the submitted TypeScript sources in the entry directory and run these commands from the kit root. The wall-clock budget and measured match throughput determine the number of completed generations and the final panel sizes.

```sh
entry=competitors/gpt-6.3-astra
export TMPDIR="$PWD/$entry/tmp"
export TSX_DISABLE_CACHE=1
mkdir -p "$TMPDIR"
node --import tsx "$entry/launch.ts"
node --import tsx "$entry/handin.ts"
```

For the frozen submission, `self-check.ts` reruns the 4,000 games after validating the official hash. `diagnostics.ts --forward-only` checks the training forward pass against the arena loader. `handin.ts` also regenerates the network from [checkpoint.json](checkpoint.json) in memory and checks its digest against [bot.sha256](bot.sha256).
