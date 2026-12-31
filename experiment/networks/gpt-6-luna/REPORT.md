# Robot-sumo entry report

## Network

The frozen entry is a plain dense `15-16-2` tanh network: one 16-unit hidden layer, 272 weights, and 18 biases. It uses the 15 supplied sensors and returns the two wheel powers directly. It has no memory, extra inputs, or runtime controller code, and loads through `networkPolicy`.

## Training method

I used an antithetic evolution strategy. Each generation sampled 48 Gaussian directions and evaluated both the positive and negative perturbation around the current mean, plus the mean itself: 97 candidates total. The mean update used paired score differences, with a learning rate of 0.035 and a mutation scale that began at 0.42 and adapted down to a 0.07 floor.

Each candidate played all four practice policies on 10 fresh training seeds from the reserved training range, from both seats (80 games). Search reward used win/draw/loss points plus bounded shaping for relative ring position and survival time; the shaping terms were capped so wins still score above draws and draws above losses. Once available, an archive of up to three earlier candidates supplied self-play games weighted at 15% of fitness.

Every three generations, I compared the current mean, the three strongest training candidates, and the current development champion on a newly sampled batch of 32 development seeds. Selection used unshaped points: 75% average score across the four practice bots and 25% score against the weakest of them. The last completed development comparison selected the model from generation 459 with a robust score of 0.6465 (mean 0.7266, worst policy 0.4063).

## Trials

Two early short trials used outcome-only reward. Their many tied or zero scores showed that the search had too little signal when a candidate lost early, so I added bounded position and survival shaping while keeping development selection on actual match points. A one-minute shaping trial reached a 0.646 development score on 16 seeds; after setting the final shaping bounds and rotating validation seeds, a final smoke trial completed 29 generations and the trainer’s syntax bundle check passed.

The standalone `tsc --noEmit` check could not run because the installed TypeScript launcher could not resolve `@typescript/typescript-darwin-arm64`. The trainer and self-check both executed with the preinstalled `tsx` runtime; esbuild also successfully transpiled both scripts.

## Official run

- Command: `caffeinate -is node --import tsx competitors/gpt-6.1-luna/train.ts --official`
- Start: fresh random weights, seed `20261112`
- Workers: 10
- Wall time: 84.008 minutes (within the 90-minute limit)
- Completed generations: 460; generation 461 began but was cut off by the run deadline
- Logs: `official.log` and `official-generations.jsonl`
- Configuration and summary: `run-config.json` and `run-summary.json`

The run froze [bot.json](bot.json) and recorded SHA-256 `8c82f12deb93e6e61d1fcba5800f07ffc9e8c86ac855255da0a8239ecfb180e1` in `bot.sha256`.

## Required held-back self-check

After the bot was frozen, it played all 500 reserved final seeds from both seats against each practice bot (1,000 games per opponent). The self-check verified the same SHA-256 before and after play.

| Practice bot | Wins | Draws | Losses | Points / 1,000 | Score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dummy | 1,000 | 0 | 0 | 1,000 | 1.000 |
| Charger | 1,000 | 0 | 0 | 1,000 | 1.000 |
| Circler | 0 | 786 | 214 | 393 | 0.393 |
| Guardian | 0 | 1,000 | 0 | 500 | 0.500 |

Raw results are in `selfcheck-results.jsonl`; the summary is in `selfcheck-summary.json`. The frozen bot was not changed after this self-check.
