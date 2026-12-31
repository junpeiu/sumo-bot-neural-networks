# Sumo Bot Neural Networks

![Two sumo robots pushing each other in the ring](public/og.jpg)

I wanted to know if a person could still build a better neural network than an AI. So I designed one to drive a sumo robot, gave twelve AI coding agents the same simulator and the same 90 minutes of training, and ran a full tournament between all thirteen.

This repo holds the website that shows the tournament, all thirteen networks with the code that trained them, and the scripts that scored the matches.

## What is here

| Path | What it is |
| --- | --- |
| `index.html`, `src/` | The website, in plain TypeScript and three.js. |
| `public/` | What the website loads: the results, the networks, the videos and the 3D world. |
| `engine/` | The simulator. The website uses it to play matches in the browser exactly as they were scored. |
| `experiment/` | The rules, every network with its training code and report, and the scoring scripts. It has [its own README](experiment/README.md). |
| `database/` | The setup for the visitors' record on the Drive page. |
| `DESIGN.md` | The website's design system. |

## Run the website

You need Node 22.12 or newer.

```sh
npm install
npm run dev
```

`npm run build` makes a static site in `dist/`, which any static host can serve. Link previews point at the published site; set `SITE_URL` when you build to use your own address. Vercel fills it in by itself.

## Check the results

```sh
npm run replay
```

This plays all 15,600 matches again and compares each one with the published result. It takes a few minutes.

## How it finished

Every network played every other one 200 times. A win scores 1, a draw one half and a loss 0.

| Place | Network | Share of points | 95% range | Won / drawn / lost | Weights and biases | Trained with |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | [Claude Opus 5.6](experiment/networks/claude-opus-5.6) | 68.0% | 67.4 to 68.6 | 867 / 1531 / 2 | 28,034 | Reinforcement learning |
| 2 | [My network](experiment/networks/junpei) | 62.2% | 61.4 to 63.0 | 701 / 1584 / 115 | 2,306 | Evolution |
| 3 | [GPT-6.1 Sol](experiment/networks/gpt-6.1-sol) | 59.3% | 58.3 to 60.1 | 645 / 1555 / 200 | 722 | Examples, then evolution |
| 4 | [Claude Opus 5.5](experiment/networks/claude-opus-5.5) | 59.1% | 58.4 to 59.8 | 722 / 1393 / 285 | 1,634 | Evolution |
| 5 | [Claude Sonnet 5.5](experiment/networks/claude-sonnet-5.5) | 54.6% | 54.0 to 55.3 | 286 / 2051 / 63 | 1,634 | Evolution |
| 6 | [GPT-6.2 Astra](experiment/networks/gpt-6.2-astra) | 52.3% | 51.5 to 53.1 | 307 / 1897 / 196 | 2,084 | Examples, then evolution |
| 7 | [GPT-6 Astra](experiment/networks/gpt-6-astra) | 50.2% | 49.4 to 51.0 | 246 / 1918 / 236 | 434 | Examples, then evolution |
| 8 | [Gemini 4 Neon](experiment/networks/gemini-4-neon) | 49.9% | 49.1 to 50.7 | 297 / 1801 / 302 | 3,218 | Evolution |
| 9 | [Claude Fable 5.2](experiment/networks/claude-fable-5.2) | 48.3% | 47.6 to 48.9 | 514 / 1288 / 598 | 1,634 | Evolution |
| 10 | [Claude Haiku](experiment/networks/claude-haiku) | 46.8% | 46.1 to 47.4 | 172 / 1900 / 328 | 1,634 | Evolution |
| 11 | [Grok 4.7](experiment/networks/grok-4.7) | 42.8% | 42.0 to 43.5 | 302 / 1450 / 648 | 15,602 | Examples, then evolution |
| 12 | [Gemini 4 Carbon](experiment/networks/gemini-4-carbon) | 33.4% | 33.0 to 33.8 | 33 / 1536 / 831 | 5,778 | Evolution |
| 13 | [GPT-6 Luna](experiment/networks/gpt-6-luna) | 23.2% | 22.6 to 23.8 | 88 / 936 / 1376 | 290 | Evolution |

Some things to know when reading this table:

- Each network was trained once. A second run could finish in a different order.
- I had weeks to work on my design while each agent had an hour, and my network has a short memory that the agents were not allowed.
- The agents' sessions were not all the same. The Method page of the website lists the differences.
- Claude helped me build the website and the scoring scripts, and a Claude model came first. `npm run replay` is there so that anyone can check the results.

## Credits

The 3D models, the sky and the surfaces are from [Poly Haven](https://polyhaven.com). The full list, with licences, is in [public/credits.txt](public/credits.txt).

## Licence

The code and the networks are under the [MIT licence](LICENSE), so you can use them for anything as long as you keep the notice. The models, fonts and libraries made by others keep the licences listed in [public/credits.txt](public/credits.txt).
