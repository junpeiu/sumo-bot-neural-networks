# claude-fable-5.2 — robot sumo entry

## Result

- **Frozen bot:** `bot.json`, a plain dense tanh network 15-32-32-2 (3 layers, 1,568 weights + 66 biases). It loads with `networkPolicy` and uses no memory, recovery or opening-selector fields.
- **SHA-256:** `49dc8d2a01f208d1869cc2df50469f50ec5927d3bb0c6fc3446ac09fd9e64cb2` (also in `bot.json.sha256`).
- **Self-check** (official `Simulation` + `networkPolicy`, 500 final seeds 4190000000–4190000499, both sides, run once after freezing):

| Practice bot | Wins | Draws | Losses | Points |
|---|---|---|---|---|
| Dummy | 1000 | 0 | 0 | 1000 / 1000 |
| Charger | 1000 | 0 | 0 | 1000 / 1000 |
| Circler | 1000 | 0 | 0 | 1000 / 1000 |
| Guardian | 1000 | 0 | 0 | 1000 / 1000 |
| **Total** | **4000** | **0** | **0** | **4000 / 4000** |

The bot was not changed after the self-check. Raw output: `logs/selfcheck_final.log`, `selfcheck_final.json`.

## What I built

**A fast copy of the arena (`fastsim.ts`).** It re-implements the two-bot physics, sensors and match rules with scalar locals instead of objects, and calls the official `POLICIES` functions directly. `verify.ts` plays 294 matches (practice bots and random networks, all pairings) in both simulators and compares end tick, winner and final positions: all 294 are identical. `src/` is only imported, never modified.

**An evolution-strategies league trainer (`train.ts`).**

- **Optimiser:** OpenAI-style evolution strategies. Each round samples 40 mirrored pairs of Gaussian weight perturbations (80 candidates), ranks their fitness, and takes an Adam step on the estimated gradient. Step size and perturbation width decay linearly over the run.
- **Three independent populations ("islands").** They start from different random weights and use different step sizes (×1, ×1.5, ×0.7) and perturbation widths (×1, ×1.3, ×0.8) as a hedge, because I had no time to tune these.
- **Opponents.** Every candidate in a round plays the same list of about 19 matches:
  - Charger, Circler and Guardian, twice each, plus Dummy once;
  - the island's own current network, twice;
  - five league snapshots, twice each. Snapshots of every island are added to the league every 8 rounds (654 by the end). Two picks come from the newest nine, one from the last quarter and two from anywhere in the history, so old, weaker styles stay in the mix.
- **Starting positions.** About half the matches use the official start. The rest use the official layout with much wider noise and often a later clock, or fully random positions, headings, speeds and start times. In 30% of league matches the opponent network also makes occasional random-action bursts. Practice bots are never perturbed.
- **Fitness per match.** Win +1, loss −1, draw 0. A win scores up to +0.2 more for finishing sooner, and a loss up to −0.2 more for losing sooner. Small zero-sum shaping terms (at most 0.6 in total, so they never outweigh a result) reward being closer to the centre than the opponent on average, pushing the opponent nearer the edge than I was pushed, and, in a draw, the centre-distance gap at the final tick.
- **Selection.** After training, 27 candidates (each island's final network and its last eight snapshots) play a tournament from official starts on development seeds. Each plays the four practice bots (40 seeds × both sides) and 63 league networks (60 snapshots spread evenly over the history plus the three final networks, 6 seeds × both sides). Score = 0.65 × league points + 0.35 × practice points. The winner is written to `bot.json`.

## Why this design

- The ranking is head-to-head against unseen networks, so I wanted opponents other than the practice bots. The league gives three lineages at every stage of training, including early networks that have only just learned to handle the practice bots.
- Evolution strategies need no gradients through the simulator and have few ways to fail silently, which mattered with a 60-minute build limit and no ML libraries.
- Official starts differ only by tiny noise, so two fixed networks tend to replay almost the same match. Widened and random starts force the network to cope with positions it would otherwise never see.
- Two competent bots usually lock into a head-on clinch that neither can break, and the match is then decided by who is further from the centre when the ring shrinks. The shaping terms give a smooth signal for shifting the clinch onto the opponent's side.

## What happened in the official run

- Started 2026-11-11 18:42:16 EST from random weights, on AC power, under `caffeinate -is`. Finished 20:08:39 EST with exit code 0.
- **Wall-clock: 86.38 minutes** (86.01 training + 0.37 selection), inside the 90-minute limit. The run stopped itself.
- **Compute:** 10 worker threads plus one coordinating main thread on a 10-core Apple laptop (4 performance + 6 efficiency cores). 1,749 rounds per island, about 8.0 million matches, 1,260–2,100 matches per second.
- **Seeds:** training seeds 701000000–701309336; development seeds 2400000000–2400000039 and 2400001000–2400001005 for selection. Final seeds were used only for the self-check after freezing. The doNotUse range was never used.
- **Learning curve** (`logs/official.log`):
  - For roughly the first 40 minutes all three islands mostly drew with Circler and Guardian.
  - Island 1 (the largest step size) first swept all three non-trivial practice bots from the official start in the log window ending at round 880 (45 minutes). Island 2 was doing so by round 1,200. Island 0 never fully got there: its final network scored 0.79 against Charger and 0.82 against Guardian in selection.
- **Selected network:** island 1, snapshot at round 1,736. Selection score 0.712: 1.000 against the practice bots and 0.557 average points against the league sample. Full table: `logs/official_selection.json`.
- **How it wins.** Against Charger, Circler and Guardian it settles into a rotating clinch about 2.2–2.9 units from the centre, with the opponent on the outside. When the ring shrinks, the opponent is caught first, at about 39 seconds.

## What I tried during the build (about 40 minutes, 17:58–18:38 EST)

Five short trials, all from random weights on training seeds 700000000–700021531. Logs are in `logs/trial*.log` and `logs/smoke.log`.

| Trial | Length | What it tested | Outcome |
|---|---|---|---|
| 1 | 2.6 min | First end-to-end run | Worked; about 1,800 matches/s |
| 2 | 7.2 min | Baseline: 48 pairs, 24 matches per candidate | One island beat Charger; draws with Circler and Guardian |
| 3 | 5.3 min | Added "nearest to the edge" shaping, later-clock starts, 40 pairs, 19 matches | Same picture; rounds got cheaper |
| 4 | 8.9 min | Final-tick shaping and per-island step sizes | Froze for about four minutes mid-run, most likely the laptop idle-sleeping on battery |
| smoke | 1.3 min | Final code after making the shaping zero-sum | Ran clean |

Other things tried:

- A re-associated dot product for the forward pass (four accumulators). It measured no faster in Node, so training uses the exact summation order throughout. The code is still in `fastsim.ts` but unused.
- Tracing drawn matches (`trace.ts`) showed the rotating clinch, which is what motivated the final-tick shaping term.

## Limits and caveats

- **Untested against other entrants.** The 0.557 league score means the bot mostly draws with its own relatives. I have no evidence of how it does against networks trained differently.
- **It wins late.** Wins against the practice bots arrive around 39 seconds through the ring shrink, not by an early push-out. An opponent that wins the clinch position would likely beat it the same way.
- **Not bit-reproducible.** The schedule and round count depend on wall-clock time, so a rerun gives a different network of similar quality, not this exact one.
- **Short trials only.** No hyperparameter was tuned beyond the trials above; the three-island hedge stands in for tuning.
- **Launch conditions.** The machine was on AC power. The only notable background load at launch was MosyleSecurity at about 44% of one core (`logs/official_launch.txt` records power state and load averages).
- **Stray files.** `.claude-flow/`, `.swarm/` and `ruvector.db` in this folder were created by plugin tooling in the session, not by me, and are not part of the entry.

## Files and commands

Run everything from the entry root (the folder containing `src/` and `competitors/`).

| File | Purpose |
|---|---|
| `bot.json`, `bot.json.sha256` | Frozen network and its hash |
| `fastsim.ts` | Fast two-bot simulator and network forward pass |
| `verify.ts` | Exactness check against the official simulator |
| `train.ts` | Trainer and selection |
| `run_official.sh` | The official launch command |
| `selfcheck.ts` | Plays a bot against the practice bots on the official simulator |
| `trace.ts` | Prints a coarse trace of one match |
| `logs/official.log`, `logs/official_selection.json`, `logs/official_launch.txt` | Official run logs |
| `logs/selfcheck_final.log`, `selfcheck_final.json` | Self-check results |
| `checkpoints/official_final_centres.json` | Final networks of all three islands |

```sh
# check the fast simulator against the official one
node --import tsx competitors/claude-fable-5.2/verify.ts

# official training run (86 min training + selection, 10 workers, stops itself, writes bot.json)
sh competitors/claude-fable-5.2/run_official.sh

# self-check on the 500 final seeds, both sides, official simulator
node --import tsx competitors/claude-fable-5.2/selfcheck.ts --range final --out selfcheck_final.json

# hash
shasum -a 256 competitors/claude-fable-5.2/bot.json
```
