# Robot sumo bot: claude-opus-5.6

## Result

`bot.json` is a 15-192-128-2 tanh network trained from random weights in one 87-minute run.

SHA-256: `dd0a40c9e49f409d379d0fe3f2b5bc37b0db318cd6d17bc21d61db97e46349a8` (also in `bot.sha256`)

Self-check after freezing: 500 final seeds, both sides, official `Simulation` and `networkPolicy`.

| Opponent | Wins | Draws | Losses | Score | Mean match |
|---|---|---|---|---|---|
| Dummy | 1000 | 0 | 0 | 100% | 3.1 s |
| Charger | 1000 | 0 | 0 | 100% | 2.8 s |
| Circler | 1000 | 0 | 0 | 100% | 6.7 s |
| Guardian | 988 | 12 | 0 | 99.4% | 7.5 s |

**The bot is not unbeatable.** It draws most matches against strong networks from the same run, and it loses to one of the run's early checkpoints (see "Known weaknesses").

## How it works

- **Fast arena.** `fastsim.ts` is a copy of the arena that allocates no memory while running. `kernels.ts` generates WebAssembly SIMD code for the network arithmetic from TypeScript. Ten workers share one block of memory. The official run averaged about 15 million decisions a minute.
- **Learning.** PPO, a policy-gradient method. A second network estimates who is winning. It is used only in training and is not part of the bot.
- **Mirror symmetry.** Mirroring the sensors left-to-right swaps the two wheel powers exactly, so nothing has to be learned twice.
- **Three learners.** The main bot and the rival play themselves, each other, past versions and the practice bots. The exploiter trains against the main bot, and is regularly saved to the pool of past versions and restarted.
- **Breaking the deadlock.** Two identical robots tend to push head-on until time runs out. Stalling therefore costs reward, training includes starts that are already locked together, and training matches end as a draw after 10 seconds without real movement. The stall cost fades from 0.9 to 0.3.
- **Final pick.** The last 4 minutes of the run played 14 candidates against 36 opponents on development seeds. The score was the average result plus half the average of the five worst results. `R-ema-0.985`, an averaged copy of the *rival* from 98.5% of the way through training, scored highest: 0.804, against 0.735 for the best version of the main bot.

## Known weaknesses

After freezing, I played the bot against checkpoints of the main bot from the same run, and against my best trial bot. Each row is 100 development starts from both sides. The full table is in `runs/post-freeze-arena.txt`. These results did not change the bot.

| Opponent | Score | Draws |
|---|---|---|
| Main bot at 8% of training | 70% | 22% |
| **Main bot at 17%** | **25%** | 20% |
| Main bot at 25% | 80% | 23% |
| Main bot at 33% | 46% | 31% |
| Main bot at 42% | 59% | 83% |
| Main bot at 50% | 49% | 99% |
| Main bot at 67% | 51% | 96% |
| Main bot at 83% | 50% | 100% |
| Main bot, final | 50% | 98% |
| Best trial bot (c2) | 61% | 77% |

- **It can be beaten.** The main bot at 17% of training beats it clearly, although that checkpoint is weak against most of the others.
- **The in-run selection missed this.** The panel had practice bots, exploiters, 16 past versions still in the pool, and the candidates. The main bot's early saved checkpoints were not on it. In this later test, the frozen bot averaged 54% against the ten opponents, while the main bot at 83% averaged 68% against its own ten. That test favours main-bot versions, since nine of the eleven networks are main-bot checkpoints, but it suggests the pick may not have been the best available. The rules do not allow changing the bot after freezing.
- **The rival was tested less.** The exploiter trained only against the main bot, so nothing was trained specifically to find the rival's weaknesses.
- **Strong opponents mostly mean draws.** By the end of training, over 90% of matches between the learners were draws, so the stall cost did not remove the deadlock. Expect many half points against strong entrants.

## What I tried

All trials were short and single-seed, and results varied a lot between runs, so treat them as hints.

| Tried | What happened |
|---|---|
| Reward for sitting at the centre | Bots became passive. Changed to reward closing in, facing and pushing outward |
| Penalty only on the final draw | Too far in the future to matter. Replaced with a steady stall cost |
| Ending stalled matches after 4 s | Training became unstable. 10 s was used |
| Shorter reward horizon and more exploration (c2) | Best trial bot: 93% against trial r3, 100% against b6 |
| 10 s stall cutoff (f1) or none (f2) | Guardian 73% with it, 66% without. c2 beat both 100-0 |

## Checks

- **Fast arena against the official one:** no match ended differently in the parity test, and state differences were about 1e-9.
- **Gradients:** backpropagation matches numerical gradients, with a worst relative error of about 1e-4.
- **Arena unchanged:** the hashes of `src/` match `arena-manifest.json`.
- **Not done:** the code was not type-checked, because `tsc` cannot run here (its macOS binary is missing). It runs through Node's type stripping and `tsx`.

## Compute used

- **Machine:** one Mac, 10 worker threads, CPU only. No GPU, cloud, web, other agents or pretrained weights.
- **Build and trials:** 60 minutes of wall-clock time (01:34 to 02:34). About 20 of those were lost because the laptop slept.
- **Official run:** 03:04:54 to 04:32:03 on 25 December 2026, 87 minutes: 83 of training and 4 of selection. That is about 14.5 worker-hours, 6,200 updates and 1.23 billion decisions. It ran once and stopped itself.
- **Machine state at launch:** on AC power and 87-88% idle in the last three checks. A macOS background process, `mediaanalysisd`, was using a little under one core.
- **Seeds:** training and development ranges for training, selection and the comparisons above. The final range was used once, after freezing. The doNotUse range was never used.

## Rerun

From `competitors/claude-opus-5.6/`:

```sh
npx tsx parity.ts               # fast arena against the official one
node gradcheck.ts               # gradient check
npx tsx selfcheck.ts --final    # self-check on the final seeds
npx tsx watch.ts bot.json Guardian
node arena.ts --seeds 100 bot.json runs/official/main-17.json
```

`run_official.sh` holds the exact training command. It refuses to run while `runs/official/bot.json` exists, so to train again run its `node train.ts ...` line with a different `--out`. Results will differ slightly, because the number of updates depends on machine speed.

## Files

- `bot.json`, `bot.sha256`, `selfcheck.json`, `method.json`: the bot and its results
- `train.ts`, `net.ts`, `fastsim.ts`, `kernels.ts`: training
- `selfcheck.ts`, `arena.ts`, `watch.ts`, `parity.ts`, `gradcheck.ts`: testing
- `run_official.sh`, `wait_and_launch.sh`: launch scripts
- `runs/official/`: log, settings, machine state, checkpoints and selection table of the official run
- `runs/`: trial runs
