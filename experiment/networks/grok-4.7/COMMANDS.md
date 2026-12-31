# Commands

All commands are run from the workspace root.

## Short trial

```bash
npx tsx competitors/grok-4.7/train.ts --minutes 6 --workers 8 --seed 830000123
```

## Official training run

Starts from random weights, stops itself, and writes `competitors/grok-4.7/bot.json`.

```bash
caffeinate -is npx tsx competitors/grok-4.7/train.ts --official --minutes 90 --workers 8 --seed 830000042
```

## Self-check after freeze

Uses the 500 final seeds from both sides. Do not run this until `bot.json` is frozen.

```bash
npx tsx competitors/grok-4.7/selfcheck.ts
```
