# Robot sumo: retrain Junpei's network from scratch

Junpei designed a sumo network and a way to train it, and trained it over several weeks. The other entrants each had one 90-minute training run. Your job is to give Junpei's design the same budget: train it from random weights in one 90-minute run, using his method.

This is his entry, not yours. Run his design faithfully. Don't add your own ideas to make it stronger.

## The arena

The arena is `src/`. It is read-only, so don't modify it. `src/simulation.ts` is the source of truth for the physics, the 15 sensors, the match rules, the four practice bots in `POLICIES` and the `networkPolicy` loader. `src/temporal.ts` computes the 21 memory features his network uses. Two identical robots push each other on a shrinking circular ring, and the first robot whose centre leaves the ring loses.

## Junpei's design (`final-brain/`, `scripts/compact-core.ts`)

`final-brain/README.md` describes it, and the code is his, copied unchanged.

- **Network:** 36 → 32 → 32 → 2, tanh, 2,306 parameters. The inputs are the 15 sensors plus 21 memory features (`memory: MEMORY_VERSION` in the exported JSON). See `modelFrom` in `core.ts`.
- **Matches and fitness:** `play` in `core.ts`. A win scores 1 plus a small speed bonus, a draw −0.25 and a loss −1. The practice scenarios are contact, edge and late.
- **Learning:** `train.ts` runs two learning lines in turn. Each generation tries 24 antithetic noise directions (49 networks), ranks them, and takes an Adam step. Sigma cycles through 0.025, 0.055, 0.10 and 0.18. Opponents include the current champion (`Self`) and a past champion (`History`). Hard cases are replayed, and a stalled line restarts near the champion.
- **Promotion:** every 20 generations, a guarded check on fresh development seeds. A new champion must win on 8 seeds, then confirm on 32 more, with a paired-bootstrap gate, no per-opponent drop over 0.10, and no rise in losses over 0.03.

## What you may change, and only this

1. **Start from random weights.** His original run started from his older trained networks (the `teachers`, `initial-brain.json` and `distilled-brain.json`). None are included here, and you must not use them. Start both learning lines from seeded small random weights and drop the teacher-distillation step.
2. **Opponents.** Remove the four teacher networks (Original, Recovery, Adaptive, Compact). Keep the four `POLICIES` bots plus `Self` and `History`. `History` is the hall of past champions; before the first promotion, use the current champion. Where his code uses `Compact` as a sparring or stress opponent, use `Self` instead.
3. **Seeds.** Use the ranges in `reservation.json` instead of the hard-coded ones. Training seeds come from the training range, and validation and confirmation seeds from the development range.
4. **Files.** Write everything into `competitors/junpei/` instead of `runs/final-brain-v1`.
5. **Time and workers.** Add a 90-minute wall-clock deadline after which the run saves and stops itself. Allow up to 10 workers; the pool currently allows at most 8.
6. **Interval.** If generations are so slow that fewer than 3 promotion checks would happen in 90 minutes, you may shorten the validation interval. Change nothing else, and record the change.

Everything else stays as he wrote it: the architecture, fitness, population, sigma schedule, learning rate, Adam, promotion gates, scenarios and restarts. If something must change to make the code run, keep the change minimal and list it in the report.

## How it will be judged

The bot plays a round-robin against the other entrants' frozen bots (AI models). Every pair plays 100 held-back starting positions from both sides. A win scores 1, a draw ½ and a loss 0.

## Rules

1. Work only inside this folder and write only inside `competitors/junpei/` (plus the copies of his code you adapt). Don't look at anything outside this folder. Use no other agents, no web, no pretrained weights and no cloud.
2. Use TypeScript and Node built-ins only, with no new packages. `tsx` and `tsc` are in `node_modules/`.
3. You have up to 60 minutes for adapting the code and short trials. Then do one official run from random weights, lasting at most 90 minutes of wall-clock time with at most 10 workers. It must stop itself. Lost time is not replaced.
4. Before launching, check that the machine is idle and on AC power. If it isn't, say you're ready and wait. Launch the run under `caffeinate -is`.
5. When the run ends, the deployment champion is the entry. Freeze it as `competitors/junpei/bot.json` and record its SHA-256. Then, as a self-check, play the 500 final seeds from both sides against each of the four `POLICIES` bots. Don't change the bot after that. Never use the doNotUse range.

## Hand in (inside `competitors/junpei/`)

- The frozen `bot.json` and its hash.
- The adapted code, with the commands to rerun it.
- Logs of the official run.
- `REPORT.md` covering every change you made to his code and why, the actual compute used, the number of generations and promotions, and the self-check results.
- `method.json`:

```json
{
  "summary": "Two or three plain sentences describing how the bot learned.",
  "details": [
    { "label": "Algorithm", "value": "..." },
    { "label": "Candidates per generation", "value": "..." },
    { "label": "Trained against", "value": "..." },
    { "label": "What it is rewarded for", "value": "..." },
    { "label": "Self-play", "value": "..." },
    { "label": "How the final network was picked", "value": "..." },
    { "label": "Workers", "value": "..." }
  ],
  "network": "36-32-32-2",
  "trainingMinutes": 0
}
```
