# claude-opus-5.5: robot-sumo network

## Result

- **Frozen bot:** `bot.json`, sha256 **`0d972c5acb8ea60aae5a6dc28438792d424887e9320f1d1fc62d25e6d6177c3b`**. It is checkpoint L1c1200, lineage 1 at generation 1200 of the official run, and is identical to `runs/official/bot.json`.
- **Network:** plain dense tanh MLP **15-32-32-2**: 1,568 weights plus 66 biases, `layers` only. It uses no memory, recurrence, recovery or opening extensions, and it loads with `networkPolicy`.
- **Self-check:** official `src/simulation.ts` + `networkPolicy`; final seeds 4190100000–4190100499; both sides; 1,000 games per practice bot. Run once, after freezing (`selfcheck.json`, `selfcheck.log`).

| Practice bot | Wins | Draws | Losses | Score |
|---|---|---|---|---|
| Dummy | 1000 | 0 | 0 | 100.0% |
| Charger | 0 | 1000 | 0 | 50.0% |
| Circler | 1000 | 0 | 0 | 100.0% |
| Guardian | 175 | 825 | 0 | 58.8% |
| **Total** | **2175** | **1825** | **0** | **77.2%** |

## What I built

1. **A bit-exact fast simulator** (`lib.ts`, `FastSim`). It is a flat-array clone of `src/simulation.ts` for two bots, plus a flat MLP whose forward pass sums in the same order as `traceNetwork`. `verify.ts` replays 120 mixed matches (random networks and practice bots) in both simulators and gets an identical winner, tick, positions and spin in **120/120**. A full-length match costs about 0.7 ms of physics.
2. **A mirror-symmetric parameterisation.** The arena is left/right symmetric: mirroring the world flips the sign of 6 sensors (sideways speed, spin, centre sin, opponent sin, relative sideways speed, opponent heading sin) and swaps the wheels. Hidden units come in mirror-image pairs, and the right wheel is the mirror of the left. The exported file is an ordinary dense 15-32-32-2 net, but training searches only **817 free parameters**. The policy can't develop a fixed left/right bias, and evolution strategies converge faster.
3. **OpenAI-style evolution strategies** (`train.ts` master, `worker.ts`, 10 worker threads):
   - 64 antithetic pairs (128 candidates) per generation, with centred-rank fitness.
   - Adam optimiser with cosine learning rate 0.03 → 0.008, σ decaying linearly 0.06 → 0.025, decoupled weight decay 0.002.
   - Common random numbers: every candidate in a generation plays exactly the same 32 games.
4. **What each candidate plays per generation** (always both sides of each seed):
   - Practice bots (fitness weight 0.45): Charger, Circler and Guardian on 2 training seeds each, Dummy on 1.
   - Self-play hall of fame (weight 0.55): the current mean network, 3 of its own lineage's 6 latest snapshots, 3 from the newer half of the shared hall of fame, and 2 from anywhere in it. A snapshot is taken every 8 generations.
   - 25% of games start from a **randomized position**: random positions and headings inside the ring, derived from training seeds. This covers states that unknown opponents can force but the standard start never reaches.
5. **Reward:** win = 1 (+0.1 × how early), loss = 0 (+0.1 × how late), draw = 0.5 ± 0.1 depending on whose centre is nearer the edge at the end. These extras only break ties; the main term is the tournament score.
6. **Three lineages with culling.** Three independent ES lineages start from different random weights and share one hall of fame, so each also trains against the others. At 20 and 40 minutes, a dev-seed tournament drops the weakest lineage:
   - 240 practice games per lineage.
   - A round-robin between the lineages and 10 spread snapshots, 12 seeds × 2 sides per pair.
   - Score = 0.4 × practice + 0.6 × pool.
7. **Final selection on development seeds**, inside the 90 minutes. There were 22 candidates: the survivor's last 8 checkpoints, its 12 best-monitored checkpoints from the later 60% of the run, and the best checkpoint of each culled lineage. Each played:
   - 400 dev games against the practice bots;
   - a round-robin against all other candidates plus 12 snapshots spread over the run (8 seeds × 2 sides per pair).
   
   Score = 0.4 × practice + 0.6 × pool, and the top score became `bot.json`.

## Why

- The ranking is head-to-head against unseen networks, so self-play against a diverse hall of fame is the core of training, and the practice bots act as an anchor.
- Probing (`probe.ts`, analysis only) showed that two perfect chargers always draw, 200/200. A head-on push is a stalemate, so wins have to come from technique, such as angling or easing the push so the locked pair rotates the opponent toward the edge. Evolution strategies with common random numbers can find such rare improvements without gradients through the physics.
- Mirror tying halves the search space and removes a class of exploitable asymmetries.
- Randomized starts and the 3-lineage culling came straight out of the build-phase trials (next section).

## What I tried (build phase, all trials ≤ 8 min with 10 workers, development seeds only)

| trial | change | outcome |
|---|---|---|
| trial1 | 15-48-48-2, 2.5 min | pipeline works; ~3.5 s/gen was too slow, so I moved to 32-32 |
| trial2 | 15-32-32-2, standard starts, 7 min | practice 0.947 on dev (Charger 0.96, Circler 0.88, Guardian 0.94) |
| trial3 | + 25% randomized starts, snapshot sampling biased to the newer half | practice 0.945; **beat trial2's bot 151 W / 249 D / 0 L** (400 dev games) |
| trial4 | 50% randomized starts, different seed | **stuck in a passive local optimum**: practice flat at 0.75 (draws vs Charger and Guardian); lost 0/0/400 to trial3 and 9/0/391 to trial2 |
| trial5–7 | smoke tests of the 3-lineage version with culling and selection | trial5 stalled 15 min because the Mac went into deep idle sleep (not run under `caffeinate`); trial6 and trial7, under `caffeinate`, ran culling and selection end to end |

Trial4 showed that one unlucky random start can ruin a single run, which is why the official run uses 3 lineages with culling. Trial4 confounded seed and randomized-start fraction, so I kept the tested 25%.

## The official run

- **Command:** `competitors/claude-opus-5.5/run_official.sh`, which runs `caffeinate -is npx tsx competitors/claude-opus-5.5/train.ts --minutes 89 --select 4 --workers 10 --seed 1 --rand 0.25 --lineages 3 --cull 20,40 --out runs/official`.
- **Start state:** random weights.
- **Launched 14:56:44** (local time) and **exited by itself at 85.3 min** (≈16:22:04).
  - Training ran to 85.0 min; selection took 0.3 min.
- **Generations:**
  - L0: 141 (culled at 20 min, stuck at practice 0.625, the trial4-style passive optimum).
  - L2: 341 (culled at 40 min; practice 0.973 but pool 0.614 vs L1's 0.699).
  - **L1: 1,204** (survivor).
- 1,686 generations in total ≈ **6.9 million training games**, plus monitoring, culling and selection games.
- **Timeline of L1:**
  - Reached 1.000 against all four practice bots on the monitor around generation 240 (30 min).
  - From about generation 380 onward, self-play drifted to a style that draws Charger and Guardian, with the pool score oscillating between 0.6 and 0.9.
  - Late checkpoints won some Guardian games again (up to 0.88 on the monitor).
- **Selection:** L1c1200 scored 0.7224 (practice 0.766, pool 0.693). The very close runner-up was **L2c300**, at 0.7210 (practice 1.000, pool 0.535). `selection.json` has all 22 candidates.
- **Logs:** `runs/official/train.log`, `runs/official/generations.jsonl` (one line per generation), 85 checkpoint files `ckpt_L<lineage>_<gen>.json`, `selection.json` and `summary.json`; the console log is in `runs/official.out`.

### Machine state during the run

- At launch the machine was **on AC power and idle**: nothing else heavy running, verified with `ps`. The run started under `caffeinate -is`, and its assertion was confirmed active.
- **At about 15:07 (≈10 min in) the laptop was unplugged.** It ran on battery for the rest of the run (88% → 51%), with Low Power Mode off.
- There were **no sleep/wake events** in `pmset -g log` during the run. The longest single generation took 5.5 s, and generation times sum to 84.7 of the 85 training minutes, so no time was lost.

## Known weakness (found after freezing; the bot was not changed)

After the self-check I played informational head-to-heads on dev seeds (`h2h.ts`, official simulator, 200 seeds × 2 sides):

| frozen bot vs | W | D | L |
|---|---|---|---|
| runner-up L2c300 | 0 | 399 | 1 |
| trial3 bot | 0 | 399 | 1 |
| trial4 bot (the passive one) | 373 | 27 | 0 |
| **trial2 bot (7-min, charger-beater)** | **0** | **0** | **400** |
| trial2 checkpoint gen 140 | 0 | 0 | 400 |

The frozen bot is very hard to beat for its own lineage and for trial3, but it is **exploitable by the drifting-push style that trial2 learned**. That style eases to about 85% power with a slight wheel asymmetry, so the locked pair spirals outward with my bot on the outside (`inspect.ts` shows this). My bot keeps pushing at full power and is walked out in about 30 s.

The runner-up L2c300 would have beaten trial2's bot 102/298/0, so in hindsight it was the more robust pick. The selection pool was dominated by the survivor lineage's own checkpoints, and a 0.0014 margin decided it. Per rule 7, the frozen bot was **not** changed after this was found.

If other entrants converged on the trial2 style, this bot will lose those pairings. Against charger-like or passive networks it should draw or win, since it lost 0 of 4,000 games to the practice bots.

**Lesson for a rerun:** keep checkpoints from every lineage and stage, including early charger-beaters, in the selection pool, and weight "worst-case against a diverse set" rather than the average against one's own lineage.

## Compute actually used

- **Machine:** Apple M4, 10 cores, Node 26.7, TypeScript run through `tsx`. No ML libraries, no new packages.
- **Build phase** (14:04–14:57, about 52 min wall clock, within the 60-minute limit): trials 1–7 at 10 workers. Their active compute was roughly 32 min of the 10-worker pool (trials 1–4 ≈ 8 min each with selection; trials 5–7 ≈ 1–3 min, excluding trial5's 15-minute sleep stall). There were also a few single-core probes and benchmarks of a few seconds each.
- **Official run:** one run, 85.3 min wall clock, 10 worker threads plus the coordinating main thread.
- **After freezing:** the self-check (4,000 games, about 10 s) and the informational head-to-heads above (about 1 min).

## Files

- `bot.json`: frozen network. `selfcheck.json` and `selfcheck.log`: self-check results and hash. `method.json`: method summary.
- **Code:**
  - `lib.ts`: simulator clone, MLP and mirror tying.
  - `worker.ts`, `train.ts`, `run_official.sh`: training.
  - `selfcheck.ts`: official-code self-check.
  - `verify.ts`: equivalence test and benchmark.
  - `export.ts`: checkpoint → bot.
  - `h2h.ts`, `inspect.ts`, `probe.ts`: analysis.
- `runs/official/`: official-run logs, checkpoints and selection. `runs/trial*`: build-phase trials.
- Commands to rerun everything are in `README_COMMANDS.md`.
- Not mine: `ruvector.db`, `.swarm/` and `.claude-flow/` (here and in the entrant root) were created by the ruflo/claude-flow plugin hooks installed in the Claude Code environment, not by my code. They are not part of the method, and I left them untouched.
