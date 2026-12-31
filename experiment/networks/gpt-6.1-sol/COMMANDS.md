Run from the repository root. All authored code and artifacts are in this competitor directory.

```sh
# Simulator / dense-network equivalence and small benchmark
node --import tsx competitors/gpt-6.1-sol/learn.ts verify

# Short experimental training; writes trial artifacts only
node --import tsx competitors/gpt-6.1-sol/train.ts trial 8

# Official command, used once, after the machine becomes idle
node --import tsx competitors/gpt-6.1-sol/preflight.ts && caffeinate -is node --import tsx competitors/gpt-6.1-sol/train.ts official 89 > competitors/gpt-6.1-sol/official.log 2>&1

# Reproduce the training method with the official RNG seed,
# writing trial artifacts and preserving the frozen submission
SUMO_SEED=760008891 caffeinate -is node --import tsx competitors/gpt-6.1-sol/train.ts trial 89 > competitors/gpt-6.1-sol/reproduction.log 2>&1

# Development-only assessment using the supplied simulator
node --import tsx competitors/gpt-6.1-sol/assess.ts trial-bot.json 100

# Only after official training finishes and bot.json is frozen:
node --import tsx competitors/gpt-6.1-sol/selfcheck.ts > competitors/gpt-6.1-sol/selfcheck.log 2>&1
```

The official trainer refuses a second official start or a stale/failed idle/AC preflight. It starts all eight networks with random weights, trains them without loading trial weights, and stops itself within 89 minutes. A timer enforces the deadline even if evaluation is still running. Trial reproduction follows the same algorithm and RNG seed; a wall-clock stopping rule and worker scheduling can change the final generation count.

`tsx` is the preinstalled TypeScript loader. No installation or additional packages are required. The supplied `tsc` executable could not run because its platform binary is absent; syntax and behavior were checked using Node and the supplied loader instead.
