# Junpei: retrained from random weights

## Result

| | |
|---|---|
| Entry | `bot.json` (36 → 32 → 32 → 2 tanh, 2,306 parameters, `memory: sumo-temporal-v1`) |
| SHA-256 | `ed6d323c2efb6eec68de27b31f1f815b5260bf64d4e89b71721dab0fd2a74cf3` |
| Source | The deployment champion (`champion-brain.json`) when the run stopped, promoted at generation 5,920 |
| Self-check | 3,991 wins, 9 draws, 0 losses in 4,000 games (99.89%) |

The bot was frozen before the self-check ran, and it has not been changed since.

## The official run

| | |
|---|---|
| Started | 2026-11-16 02:42:55 EST (`run-clock.json`) |
| Stopped | 04:12:25 EST, by its own wall-clock deadline after 89.50 minutes, with exit code 0 |
| Sessions | 1. There were no restarts or resumes (`sessions.jsonl`) |
| Machine | 10 CPU cores (4 performance, 6 efficiency), Node v26.7.0, on AC power and idle at launch (`prelaunch.txt`), under `caffeinate -is` |
| Workers | 10 worker threads for the whole run |
| Generations | 6,604, about 0.8 seconds each |
| Training games | 4,651,423, about 704 per generation (49 networks × 14–16 tasks) |
| Development games | 118,256 (validation, confirmation and stress diagnostics) |
| Validations | 331, one every 20 generations plus the initial one |
| Confirmation attempts | 14 |
| Promotions | 7 |
| Stepping-stone hand-offs | 69 |
| Line restarts near the champion | 24, by his rule (every 240 generations, when 160 or more generations have passed since the last promotion) |

The compute used was 10 worker threads for 89.5 minutes of wall-clock time on one laptop. No GPU, cloud or other machine was used.

### Promotions

Each promotion passed his full gate on 32 fresh confirmation seeds × 2 sides × 4 scripts: a higher score, a positive paired-bootstrap lower bound, no per-opponent drop over 0.10, and no rise in losses over 0.03.

| Generation | Confirmation score (new vs old) | New W / D / L | Old W / D / L | Paired lower 90% |
|---:|---|---|---|---:|
| 20 | 0.637 vs 0.250 | 74 / 178 / 4 | 64 / 0 / 192 | 0.375 |
| 40 | 0.750 vs 0.629 | 128 / 128 / 0 | 70 / 182 / 4 | 0.109 |
| 780 | 0.830 vs 0.750 | 174 / 77 / 5 | 128 / 128 / 0 | 0.065 |
| 920 | 0.893 vs 0.787 | 207 / 43 / 6 | 162 / 79 / 15 | 0.078 |
| 1,000 | 0.955 vs 0.881 | 237 / 15 / 4 | 202 / 47 / 7 | 0.045 |
| 1,160 | 0.990 vs 0.965 | 251 / 5 / 0 | 239 / 16 / 1 | 0.012 |
| 5,920 | 1.000 vs 0.990 | 256 / 0 / 0 | 251 / 5 / 0 | 0.004 |

The champion's development score was 0.25 at the start, 0.75 at validation 10, 0.875 at validation 50 and 1.000 from validation 100 onwards. Over the last 50 validations it won 3,177, drew 23 and lost 0 games against the four scripts. Once the champion scores 100%, his gate (score above the incumbent's plus 0.005) cannot be passed again. So after generation 1,160, and again after 5,920, almost all later progress could only appear as stepping stones and restarts, not as promotions. This is how his design behaves, and it was left unchanged.

At the last validation the champion's stress diagnostics (not used for promotion) were 5 wins and 1 draw in the Guardian contact/edge/late scenarios. In the 4-bot and 6-bot free-for-alls against copies of itself it scored 6 wins and 4 losses.

## Self-check (500 final seeds, both sides)

Seeds 4,190,800,000–4,190,800,499 from `reservation.json`, with each seed played from both starting sides. The bot was loaded through the arena's own `networkPolicy`. These seeds were opened once, after freezing, and never used for training or selection. The doNotUse range was never touched.

| Opponent | Wins | Draws | Losses | Score |
|---|---:|---:|---:|---:|
| Dummy | 1,000 | 0 | 0 | 100.00% |
| Charger | 1,000 | 0 | 0 | 100.00% |
| Circler | 1,000 | 0 | 0 | 100.00% |
| Guardian | 991 | 9 | 0 | 99.55% |
| **Total** | **3,991** | **9** | **0** | **99.89%** |

By side: first slot 1,994 / 6 / 0, second slot 1,997 / 3 / 0. The full record is in `final-test.json` and `final-test.log`.

This only shows that the bot beats the arena's four scripted bots. It says nothing about how it will do against the other entrants' networks, which it never saw.

## Every change to his code

His files were copied from `final-brain/` into this folder and changed only as listed. `changes.diff` is the exact line-by-line diff. `src/` and `scripts/compact-core.ts` are untouched and imported as they are. The arena hashes match `arena-manifest.json`.

| # | Allowed change (COMPETITION.md) | What was done | Where |
|---|---|---|---|
| 1 | Start from random weights | The two learning lines start from seeded small random weights: every weight and bias is `0.1 × normal`, with seeds 20261116 and 20261117 and his own `random` and `normal` functions. No teacher, `initial-brain.json` or `distilled-brain.json` is read, and the distillation step (`prepare.ts`, `fit.py`) is not run. The first champion is line A's random start, matching his code, where the first champion was line 1's starting brain. The lines are renamed 'random start A' and 'random start B'. | `train.ts` |
| 2 | Opponents | The Original, Recovery, Adaptive and Compact teachers and their manifest hash check are removed. Training now faces Dummy, Charger, Circler, Guardian, Self and History, from both sides. Validation and confirmation use the four scripts, so the gate's 8 opponents are now 4. Before the first promotion, `History` is the current champion (his code used Compact there). In the practice scenarios, the sparring opponent alternates Guardian / `Self` (was Guardian / Compact). In the validation stress diagnostics, the 4-bot and 6-bot opponent is `Self` (was Compact). An outdated comment about the teachers was removed. | `train.ts` |
| 3 | Seeds | Training seeds are `training[0] + floor(rng × (span − 10,000))`. That keeps his 10,000-seed headroom, because tasks use up to `seed + 40`. Validation seeds are `development[0] + validationIndex × 4,096`, with confirmation at +1,024 and stress diagnostics at +2,048 and +2,100, as in his layout. His exhaustion check now uses the development range's end. The final and doNotUse ranges are never read by the trainer. | `train.ts` |
| 4 | Files | The output folder is `competitors/junpei/` (was `runs/final-brain-v1`). An optional `SUMO_RUN_DIR` was used only to send the short trials to `trials/`. Import paths change from `../` to `../../` because the files moved one folder deeper. | `train.ts`, `core.ts`, `pool.ts`, `worker.ts` |
| 5 | Time and workers | A 90-minute wall-clock deadline is added to his existing `stopping()` check, so the run saves and stops through his own stop path. The deadline is counted from the first launch, which is stored in `run-clock.json`, so a restart cannot extend it. Work stops 30 seconds early so the final save lands inside the limit. The pool limit was raised from 8 to 10, and the run used 10 workers. | `train.ts`, `pool.ts` |
| 6 | Interval | Not used. Generations took about 0.8 seconds, so his 20-generation interval gave 331 validations. | — |

Two additions record what happened but do not change the training: a line per generation in `generations.jsonl`, and a stop-reason line at the end of `trainer.log` and in `status.json`.

### Things that could not be run as he had them

- **His `final-test.ts` was not in the kit.** `final-test.ts` here is a new, small script that follows his README's description: it creates the selection lock exclusively, exports the frozen brain, and only then opens the 500 final seeds, from both sides. It plays the four `POLICIES` bots, because his own-model opponents no longer exist. It refuses to run twice, and its dry-run mode only ever touched 4 unused development seeds.
- **`manage.py` (start, stop, status) was not in the kit.** The run was started directly with `node --import tsx`, as shown in `README.md`.
- The trainer was checked against the arena loader: in 48 trial games, `fastPolicy` (training) and `networkPolicy` (arena) gave identical outcomes and match lengths.

## Trials before the official run

Preparation took about 10 of the 60 minutes allowed. All trials wrote to `trials/`, which was kept apart from the official run folder:

- `trials/t1`: 20 generations, to check that everything runs and to time it. It took 10 seconds and made one promotion.
- `trials/t2`: the deadline set to 1 minute, to check that the run stops and saves itself. It stopped by deadline after 48 generations, and a relaunch then exited immediately without training.
- A dry run of `final-test.ts` on `trials/t2` using 4 development seeds.

Nothing from the trials (weights, state or seeds) was carried into the official run. The official folder held only code when it launched.

## Notes

- **Power:** the laptop was on battery when preparation finished, so launch waited until it was on AC power (02:42), as the rules require.
- **`ruvector.db`:** this file in this folder was created at 02:43 by an editor plugin when the session's working directory moved here. The trainer did not write it, and it is not part of the entry.
- **`trainer.pid`** holds `0`, which is how his trainer marks a clean exit.

## Rerunning

See `README.md`. In short, from the kit root:

```sh
SUMO_WORKERS=10 caffeinate -is node --import tsx competitors/junpei/train.ts > competitors/junpei/trainer.log 2>&1
node --import tsx competitors/junpei/final-test.ts | tee competitors/junpei/final-test.log
```

To rerun into a clean folder, set `SUMO_RUN_DIR` to a new empty folder. Results will differ a little from run to run, because the speed of the worker threads decides how many generations fit into 90 minutes.
