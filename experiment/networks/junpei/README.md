# Junpei — retrain from random weights

Junpei's network and training method, rerun from random weights in one 90-minute run.
`REPORT.md` has the results and every change made to his code. `changes.diff` is the exact diff against his originals in `final-brain/`.

## Files

| File | What it is |
|---|---|
| `bot.json`, `bot.sha256` | The frozen entry and its SHA-256 |
| `train.ts`, `core.ts`, `pool.ts`, `worker.ts` | His code, adapted only as `COMPETITION.md` allows |
| `final-test.ts` | Freezes the champion as `bot.json`, then runs the self-check on the 500 final seeds |
| `changes.diff` | Every line changed from his originals |
| `trainer.log`, `generations.jsonl`, `validation.jsonl`, `sessions.jsonl`, `status.json`, `run-clock.json`, `prelaunch.txt` | Logs of the official run |
| `final-test.json`, `final-test.log` | Self-check results |
| `state.json`, `champion-brain.json`, `latest-brain.json`, `hall-*.json`, `validation-model-*.json`, `last-evaluation.json` | Run state written by his trainer |
| `trials/` | The short trials made before the official run |
| `REPORT.md`, `method.json` | Hand-in report and method summary |

## Commands

Run everything from the kit's root folder (the one that holds `COMPETITION.md`).

Type-check:

```sh
node_modules/.bin/tsc -p tsconfig.json
```

Short trial (writes only into `trials/`, never into the official run):

```sh
SUMO_RUN_DIR=competitors/junpei/trials/t1 SUMO_WORKERS=10 SUMO_MAX_GENERATIONS=20 \
  node --import tsx competitors/junpei/train.ts
```

Official run. It starts from random weights, uses 10 workers, and saves and stops itself before 90 minutes:

```sh
pmset -g batt   # must say 'AC Power'
SUMO_WORKERS=10 caffeinate -is node --import tsx competitors/junpei/train.ts \
  > competitors/junpei/trainer.log 2>&1
```

To rerun from scratch into a clean folder, point `SUMO_RUN_DIR` at a new empty folder. The trainer resumes whatever `state.json` it finds in its run folder, and the 90-minute clock in `run-clock.json` is fixed at the first launch, so a restart never extends it.

Freeze and self-check, once the trainer has stopped. This writes `bot.json`, `bot.sha256` and `selection-lock.json`, then plays the 500 final seeds from both sides against Dummy, Charger, Circler and Guardian. It refuses to run twice:

```sh
node --import tsx competitors/junpei/final-test.ts | tee competitors/junpei/final-test.log
shasum -a 256 competitors/junpei/bot.json
```

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `SUMO_WORKERS` | 6 (his default) | Worker threads, 1–10. The official run used 10 |
| `SUMO_DEADLINE_MINUTES` | 90 | Wall-clock limit, counted from the first launch |
| `SUMO_STOP_MARGIN_SECONDS` | 30 | How long before the limit work stops, so the save finishes inside it |
| `SUMO_RUN_DIR` | `competitors/junpei` | Output folder. Only the trials change it |
| `SUMO_MAX_GENERATIONS` | 0 (no limit) | His existing generation cap, used only in trials |
