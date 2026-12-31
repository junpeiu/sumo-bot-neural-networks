# grok-4.7 sumo bot

## What was built

The submitted bot is a plain dense network, `15-96-96-48-2`, with tanh on every layer. It has 15,360 weights and 15,602 parameters including biases. `bot.json` contains only `layers`. It loads with `networkPolicy`.

SHA-256 of the frozen `bot.json`:

```
7ec9b93ae7e7a8e3bd25f2abbe6b52914fab999defcbc7081ac6cca8e8c01c02
```

## Why this approach

The arena gives only the 15 instantaneous sensors, so the network has to infer edge danger, opponent angle, and contact from one frame. A random network mostly drives off the ring. A short search over a parametric teacher produced a policy that already beat or drew the practice bots. Cloning that teacher into a tanh net gave a safe starting point. Evolution then had to turn draws into wins, because the ranking rewards wins and a drawing bot sits in the middle.

Left-right mirror augmentation was used during imitation. Fitness paid for wins, paid little for draws, and punished Dummy losses heavily. Later generations also played a hall of fame of earlier champions so the bot would not overfit only to the four practice policies.

## What was tried

- Direct teachers that either stalled in contact or walked themselves off the ring.
- CEM search over a 15-parameter reactive policy. The kept teacher beat Dummy every time and won most matches against Charger, Circler, and Guardian on development seeds.
- Imitation into `15-80-80-40-2` and `15-128-96-48-2`. The larger net was slower; `15-96-96-48-2` was the compromise used for the official run.
- Short evolution trials. One 6-minute trial already swept the practice bots on a small development set. A later selection bug, comparing raw points from different seed counts, was found in the first official launch and that launch was stopped before it finished.

## Official training run

The official run started from random weights with seed `830000042`. It used training seeds from `reservation.json` and selected on development seeds. Final seeds were not used until after the freeze. The do-not-use range was never used.

- Command: `caffeinate -is npx tsx competitors/grok-4.7/train.ts --official --minutes 90 --workers 8 --seed 830000042`
- Workers: 8
- Wall clock: 90.40 minutes. The trainer stopped itself after 461 generations. The last fraction of a minute was the final development check and file write.
- Imitation: 8 DAgger rounds, about 4 minutes, best development score 105.5 / 128 points on 16 seeds.
- Evolution: mutation around the champion, 20 candidates per generation, hall of fame self-play.
- First perfect 16-seed development sweep: generation 252.
- Final 40-seed development check: 320 wins, 0 draws, 0 losses.

Logs are in `official/train.log` and `official/summary.json`. The aborted first launch log is in `official-aborted/train.log`.

## Self-check

After freezing `bot.json`, the bot played the 500 final seeds from both sides against each practice bot, 1000 matches per opponent.

| Opponent | Wins | Draws | Losses | Points |
| --- | ---: | ---: | ---: | ---: |
| Dummy | 1000 | 0 | 0 | 1000 |
| Charger | 998 | 1 | 1 | 998.5 |
| Circler | 1000 | 0 | 0 | 1000 |
| Guardian | 999 | 1 | 0 | 999.5 |
| Total | 3997 | 2 | 1 | 3998 |

The bot was not changed after the hash was recorded.

## How to rerun

See `COMMANDS.md`. The official command is:

```bash
caffeinate -is npx tsx competitors/grok-4.7/train.ts --official --minutes 90 --workers 8 --seed 830000042
```
