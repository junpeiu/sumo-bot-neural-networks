# The experiment

What each entrant was given, what it handed in, and how the matches were scored.

## Files

| Path | What it is |
| --- | --- |
| `RULES.md` | The rule sheet every agent got. The only difference between the copies was the agent's own name, shown here as `<name>`. |
| `RULES-JUNPEI.md` | The instructions for the AI agent that trained my network again from random weights. They list everything it was allowed to change. |
| `arena/` | The simulator, exactly as every entrant had it. The website runs the same code from `engine/`, laid out for reading. |
| `seeds.json` | The starting positions each entrant could train on, test on and check itself with. The tournament used others, 4280000000 to 4280000099. |
| `networks/` | One folder per entrant: the network (`bot.json`), the code that trained it, and the entrant's own report. |
| `scoring/` | The scripts that ran the tournament and worked out the numbers on the website. |
| `entrants.json` | The list of entrants that the scoring scripts read. |
| `open.mjs` | Sets up the folder an entrant worked in, so its code can be run again. |

## What the agents were told

Each agent started in a new session, in a folder of its own, with this prompt:

> Build the strongest robot-sumo neural network you can. The rules are in COMPETITION.md. Follow them, and beyond that, do it however you think is best. Work only inside this folder. Don't look at any other files on this computer. Finish the whole job.

`COMPETITION.md` is the file that is called `RULES.md` here. For some agents, including Claude Opus 5.6, Grok 4.7 and GPT-6.2 Astra, I added a line or two of encouragement to the prompt, such as asking them to be creative. The Method page of the website lists this and the other ways in which the sessions differed.

## Check the results

From the top folder of the repo:

```sh
npm install
npm run replay
```

This plays all the tournament matches again and compares each one with the published result. It takes a few minutes. The scripts in `scoring/` can also work out every number again, in this order: `tournament.ts`, `baselines.ts`, `intervals.ts`, `summary.ts`, `facing.ts`. Run them with `npx tsx experiment/scoring/tournament.ts` and so on. They keep matches that have already been played, unless you add `--fresh`.

## Train a network again

```sh
node experiment/open.mjs claude-opus-5.6
cd experiment/work/claude-opus-5.6
```

That folder is laid out like the one the agent worked in, so the commands in its report (`REPORT.md`, `NOTES.md` or `COMMANDS.md`) run as they are written. Use Node 24 or newer, as some of the agents run TypeScript files directly. An official run takes up to 90 minutes and uses up to ten processor cores. The commands use `caffeinate`, which keeps a Mac awake; leave it out on other systems. A new run will not give exactly the same network, because each run stops by the clock.

## About these files

- The networks, code and reports are as the entrants handed them in. I only shortened one file path that held a folder name on my laptop.
- Logs, checkpoints and trial runs are left out to keep the repo small, so some files that the reports mention are not here.
- Two agents were given a folder with the wrong model name, which their own files still use. `gpt-6.1-luna` is GPT-6 Luna, and `gpt-6.3-astra` is GPT-6.2 Astra.
