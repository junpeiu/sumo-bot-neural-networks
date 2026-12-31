# claude-haiku: robot sumo entry report

## Result

- Frozen bot: `competitors/claude-haiku/bot.json`
- SHA-256: `a6e75e4b30643c8286de13cb1a6a8e63e026b996d422c4dc589f4de31772b140` (also in `bot.sha256`, verified with `shasum -a 256 -c`)
- Network: 15 → 32 → 32 → 2, tanh on every layer, 1,634 parameters
- Self-check on the 500 final seeds (4190300000–4190300499), both seats, against the four `POLICIES` bots (`selfcheck.json`):

| Opponent | W / D / L | Points |
|---|---|---|
| Dummy | 1000 / 0 / 0 | 1000 / 1000 |
| Charger | 1000 / 0 / 0 | 1000 / 1000 |
| Circler | 0 / 1000 / 0 | 500 / 1000 |
| Guardian | 0 / 1000 / 0 | 500 / 1000 |
| **Total** | | **3000 / 4000 (0.75)** |

The bot was frozen before this check and has not been changed since. The check was run with `evaluate.ts`, which refuses to read the final range unless `bot.sha256` matches `bot.json`.

What this result means: the bot beats the two bots that do not chase well (Dummy and Charger) every time, and draws every game against Circler and Guardian. It has not been measured against any other network, so its head-to-head rank is unknown. A draw-heavy bot like this should land in the middle of the table. It has not been tested against the other entrants or against any opponent outside `POLICIES` and its own past networks.

## Method

Evolution strategies on a fixed-topology tanh network. No memory, no recurrence, no extra inputs, and no hand-coded runtime logic: `bot.json` is a plain dense network that `networkPolicy` loads.

- **Algorithm.** Each generation draws 32 Gaussian noise vectors and evaluates each one mirrored (θ + σε and θ − σε), plus the unperturbed centre network. That is 65 candidates. Fitness is centred-rank shaped, and the gradient estimate is applied with Adam (learning rate 0.03, sigma 0.05, no weight decay).
- **Opponents.** Each generation every candidate plays Charger, Circler, Guardian and Dummy, plus two networks sampled from a hall of fame of the bot's own past centre networks. The hall of fame gets one new entry every 20 generations; it held 95 entries at the end. Every match uses 4 training-range seeds from both seats.
- **Reward.** A win scores 1, a draw 0.5, a loss 0. Training also adds a shaping term, 0.3 × (1 + opponent's average edge-distance − own average edge-distance) / 2, where edge-distance is distance from the centre divided by the ring radius, capped at 1, averaged over the match. The shaping term is only used to rank candidates. It keeps every win above every draw and every draw above every loss. It exists because, without it, the first trials settled into a stable orbit where every match was a draw.
- **Self-play.** None live. The hall of fame of past centre networks is the only self-play element.
- **Seeds.** Training seeds were sampled from the training range (730000000–739999999). Checkpoint scoring used 40 development seeds (sampled from 2430000000–2439999999). The final range was not read until the bot was frozen.
- **Selection.** Every 20 generations the centre network was scored on development seeds, both seats, against the four `POLICIES` bots and the two latest hall-of-fame networks (96 checkpoints in total). The six best were then played in a round-robin on the same development seeds. The pick maximised 0.5 × development score + 0.5 × round-robin score. The shaped score only breaks ties. The chosen checkpoint was generation 1600.

## Official run

- Launched 2026-11-12 at 02:11:57, under `caffeinate -is`, on AC power. The preflight check (`official-run/preflight.txt`) recorded AC power and a load average that was falling; CPU was about 82% idle at launch, with only VS Code and a security agent active.
- Stopped itself after 75.02 minutes of wall clock: 1,899 generations, 5,970,880 matches in total (training, development checkpoints and round-robin together). Selection then finished.
- Workers: 10 `worker.ts` child processes plus one coordinating process.
- Development score of the chosen checkpoint: 0.667 (vs `POLICIES` 0.750, with a 0.5 round-robin).

Two observations about the run, reported as they are:

- **The development score plateaued early.** From about generation 20 on, the development score stayed at 0.666–0.668, with the same per-opponent pattern at every checkpoint. The top six checkpoints tie on development score (0.667), and their round-robin scores are all about 0.50. The chosen generation 1600 won the tie-break by a margin of about 0.0006. The final checkpoint, generation 1899, is equally good. Selection among these checkpoints is effectively arbitrary.
- **Nothing beat Circler or Guardian.** Over 1,899 generations the centre network never learned to win against either. It also never lost to them in the self-check, so the draws held.

## Trials (before the official run)

Trials ran for about 30 minutes of 5-worker time, plus two runs that were interrupted. All trial logs are under `trials/`.

| Trial | Setup | Outcome |
|---|---|---|
| A-32, B-64 | Survival-bonus shaping (first version of the score) | Stopped after about 1.5 minutes, all draws against Charger, Circler and Guardian. Their folders were deleted. |
| C-32 | Edge shaping (opponent only), learning rate 0.02 | Development plateau at 0.582, all draws against the chasers. |
| D-64 | Same as C, 64-64 hidden | Stopped early at a plateau of 0.582. |
| E-lr01 | Relative shaping, learning rate 0.01 | Unstable: development 0.508 at its best, and it lost to Dummy at generation 20. |
| F-lr03 | Relative shaping, learning rate 0.03 | Development 0.667 at generation 20, the best trial. This became the official configuration. |
| G-s10 | Sigma 0.10, learning rate 0.03 | Interrupted: the machine was suspended for about 17 minutes, leaving only 6 generations. |
| H-64 | 64-64 hidden, learning rate 0.03 | Interrupted at generation 2 by the same suspension. No result. |

Caveat: C and D were run with an earlier version of the shaping term (opponent edge-distance only), which is no longer in `core.ts`. Their logs are kept for the record, not as evidence for the final method.

Trial and official runs both launched from random initialisation. Only the official run's bot is submitted.

## Compute used

- Official run: 75.02 minutes of wall clock, 10 workers, 5,970,880 matches.
- Trials: roughly 30 minutes of 5-worker time, plus the interrupted runs.
- Self-check: 4,000 matches in 477 seconds, single process.

## Verification

- `selftest.ts`: the fast forward pass in `core.ts` matches the arena's `networkPolicy` exactly (maximum absolute difference 0 over 2,000 random observations).
- Development check (`official-run/dev-check.json`): 200 consecutive development seeds from both seats, loaded through `networkPolicy`: Dummy 400/0/0, Charger 400/0/0, Circler 0/399/1, Guardian 0/400/0. This is a separate sample from the 40 seeds used in selection.
- Type checking: not run. The installed TypeScript's native binary (`@typescript/typescript-darwin-arm64`) is missing from `node_modules`, so `tsc` cannot start. The code runs through `tsx`, which strips types without checking them.

## Files

- `bot.json` — frozen bot
- `bot.sha256` — SHA-256 of `bot.json`
- `method.json` — method summary for the results table
- `selfcheck.json` — final-range self-check
- `core.ts` — dense-network forward pass, match play, and scoring
- `worker.ts` — worker process that plays matches
- `train.ts` — training driver: evolution strategies, hall of fame, checkpoints, and selection
- `evaluate.ts` — scores a `bot.json` against `POLICIES`; guards the final range
- `selftest.ts` — forward-pass equivalence and throughput check
- `diag.ts` — prints a single match trace for a checkpoint
- `official-run/` — logs of the official run: `train.log` (same content as `console.log`), `checkpoints/` (96 development checkpoints), `selection.json`, `run-summary.json`, `preflight.txt`, `dev-check.json`
- `trials/` — trial logs and checkpoints (not submitted)

## How to rerun

From the project root:

```
node --import tsx competitors/claude-haiku/selftest.ts
caffeinate -is node --import tsx competitors/claude-haiku/train.ts --minutes 75 --workers 10 --hidden 32,32 --sigma 0.05 --lr 0.03 --pop 64 --seed 1 --devEvery 20 --hofEvery 20 --out competitors/claude-haiku/official-run --bot competitors/claude-haiku/bot.json
node --import tsx competitors/claude-haiku/evaluate.ts --bot competitors/claude-haiku/bot.json --range development --count 200
node --import tsx competitors/claude-haiku/evaluate.ts --bot competitors/claude-haiku/bot.json --range final --count 500 --out competitors/claude-haiku/selfcheck.json
```

The final command needs `bot.sha256` to match `bot.json`. To reproduce the same 1,899 generations, use `--minutes 1000 --maxGens 1899`. I have not run that reproduction, so I can't confirm the output is identical.

## Notes

- The folders `.claude-flow/`, `.swarm/` and `ruvector.db` were already in the project folder before I started. A copy of `.claude-flow/` and `.swarm/` also appeared inside `official-run/` during the run. The training code does not write those, and I left them alone.
