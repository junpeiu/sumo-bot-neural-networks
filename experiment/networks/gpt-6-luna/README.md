# gpt-6.1-luna robot-sumo entry

## Reproduce the official run

From the repository root, first confirm the machine is idle and on AC power. Then run the one official fresh-start training run:

```sh
caffeinate -is node --import tsx competitors/gpt-6.1-luna/train.ts --official > competitors/gpt-6.1-luna/official.log 2>&1
```

`--official` fixes the budget at 84 minutes, starts from a newly sampled random genome, uses 10 workers, and writes its generation log, development champion, frozen `bot.json`, and SHA-256 under this directory. The script exits on its own at the deadline.

## Run the reserved self-check

Only after official training has finished and `bot.sha256` exists, run:

```sh
node --import tsx competitors/gpt-6.1-luna/selfcheck.ts --start 4190500000 --count 500
```

The script checks the frozen hash before and after running all 500 reserved seeds from both seats against each practice policy, then writes the detailed and summary results here.

## Short trial

For a short training trial on the permitted training seeds:

```sh
node --import tsx competitors/gpt-6.1-luna/train.ts --minutes 2 --workers 4 --directions 12 --train-seeds 4 --dev-seeds 16 --seed 6112027
```

Trial runs write `trial-best.json` and `trial-generations.jsonl`; they never write the official bot or read final seeds.
