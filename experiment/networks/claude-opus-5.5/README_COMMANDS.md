# Commands (run from the entrant root, `fair-v2/claude-opus-5.5/`)

```sh
# 1. Check that the fast simulator clone is bit-identical to src/simulation.ts + networkPolicy, and benchmark it
npx tsx competitors/claude-opus-5.5/verify.ts

# 2. Official training run (random init, stops itself inside 90 min, 10 worker threads, under caffeinate)
competitors/claude-opus-5.5/run_official.sh
#   = caffeinate -is npx tsx competitors/claude-opus-5.5/train.ts --minutes 89 --select 4 --workers 10 --seed 1 --rand 0.25 --lineages 3 --cull 20,40 --out runs/official
#   outputs: competitors/claude-opus-5.5/runs/official/{train.log,generations.jsonl,ckpt_*.json,selection.json,bot.json,summary.json}

# 3. Freeze: copy the selected network to bot.json and hash it
cp competitors/claude-opus-5.5/runs/official/bot.json competitors/claude-opus-5.5/bot.json
shasum -a 256 competitors/claude-opus-5.5/bot.json

# 4. Self-check with the official code on the 500 final seeds, both sides, vs the four practice bots
npx tsx competitors/claude-opus-5.5/selfcheck.ts competitors/claude-opus-5.5/bot.json

# Helpers
npx tsx competitors/claude-opus-5.5/export.ts <ckpt.json> <bot.json>      # checkpoint -> plain network
npx tsx competitors/claude-opus-5.5/h2h.ts a.json b.json 100               # head-to-head on dev seeds
npx tsx competitors/claude-opus-5.5/inspect.ts <ckpt.json> Charger <seed> 0 # print a trajectory
```

`tsc` cannot run on this machine (its native platform package is missing from node_modules), so code is executed with `tsx` only.
