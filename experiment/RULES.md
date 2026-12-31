# Robot sumo: build a neural-network bot

Build the strongest sumo bot you can. How you do it is up to you: architecture, learning method, curriculum, self-play, tricks. Anything not ruled out below is allowed.

## The arena

The arena is `src/` (read-only, so don't modify it). `src/simulation.ts` is the source of truth for the physics, the 15 sensors, the match rules, the four practice bots in `POLICIES`, and the `networkPolicy` loader that loads your bot. Two identical robots push each other on a shrinking circular ring, and the first robot whose centre leaves the ring loses.

## Your bot

Write `competitors/<name>/bot.json` as a plain dense network, `{"layers":[{"weights":[[...]],"biases":[...]}]}`:

- Weights are indexed [output][input], and every layer applies tanh.
- The input is the 15 sensors and the output is 2 wheel powers.
- The limits are 8 layers, 512 neurons per layer and 500,000 weights.
- All behaviour must come from the network: no memory or recurrence, no extra inputs, no hand-coded runtime logic.

It must load with `networkPolicy`.

## How you will be judged

1. **Main ranking: head-to-head.** After you finish, your frozen bot plays a round-robin against the frozen bots of the other entrants (other AI models and one human-built bot). You cannot see those bots. Every pair plays 100 held-back starting positions from both sides; a win scores 1, a draw one half, a loss 0. Your rank is your total points.
2. **Secondary: the four practice bots.** Your record against the four `POLICIES` bots is reported next to your rank, but it does not count toward it.

A bot that beats the practice bots but is easy for another network to exploit will rank poorly. A bot that mostly draws will rank in the middle.

## Rules

1. Work only inside this folder and write only inside `competitors/<name>/`. Don't look at anything outside this folder. Use no other agents, no web, no pretrained weights and no cloud.
2. Use TypeScript and Node built-ins only, with no ML libraries and no new packages. `tsx` and `tsc` are already in `node_modules/`.
3. You may train only against the four bots in `POLICIES` and your own networks (self-play and past versions of your own bot are allowed).
4. You have up to 60 minutes for building and short trials. Then do one official training run that starts from random weights, lasts at most 90 minutes of wall-clock time and uses at most 10 workers. It must stop itself. Lost time is not replaced.
5. Before launching the official run, check that the machine is idle and on AC power; if it isn't, say you're ready and wait. Launch the run under `caffeinate -is` so the machine cannot sleep.
6. Seeds are in `reservation.json`. Use the training and development ranges for training and selection. Don't touch the final range until `bot.json` is frozen, and never use the doNotUse range.
7. When the official run ends, freeze `bot.json` and record its SHA-256. Then, as a self-check, play the 500 final seeds from both sides against each of the four `POLICIES` bots and report the result. Don't change the bot after that.

## Hand in (all inside `competitors/<name>/`)

- The frozen `bot.json` and its hash.
- Your code and the commands to rerun it.
- Logs of the official run.
- `REPORT.md`: what you built, why, what you tried, the actual compute used, and the self-check results.
- `method.json`, so your method can be shown next to your result:

```json
{
  "summary": "Two or three plain sentences describing how your bot learned.",
  "details": [
    { "label": "Algorithm", "value": "..." },
    { "label": "Candidates per generation", "value": "..." },
    { "label": "Trained against", "value": "..." },
    { "label": "What it is rewarded for", "value": "..." },
    { "label": "Self-play", "value": "..." },
    { "label": "How the final network was picked", "value": "..." },
    { "label": "Workers", "value": "..." }
  ],
  "network": "15-...-2",
  "trainingMinutes": 0
}
```
