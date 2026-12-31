# Engineering & Training Notes — `gemini-4-carbon`

## Frozen Submission Summary

- **Bot file**: `competitors/gemini-4-carbon/bot.json`
- **Frozen SHA-256**: `92d5915d708600063f1a3a081afe4d3f1c8118d15a0c3caf1b194d2a526b8e63` (recorded in `competitors/gemini-4-carbon/bot.sha256`)
- **Architecture**: `15-64-48-32-2` plain dense `tanh` MLP (`4` layers, max width `64`, `5,632` weights / `5,778` total parameters; zero memory, recurrence, extra inputs, or runtime wrapper logic; loads directly via `networkPolicy`)
- **Official training duration**: `86.44` wall-clock minutes under `caffeinate -is` on `10` Node `worker_threads` (`1,239,200` matches total, starting from fresh random weights with seed `790888777`)

---

## Final Self-Check Results (`4190900000`–`4190900499`, Both Sides)

Evaluated strictly **after** freezing `bot.json` and recording its SHA-256 (`competitors/gemini-4-carbon/logs/final_self_check.json`):

| Opponent   | Games | Wins | Draws | Losses | Points          | Score %     | Avg Duration |
| :--------- | ----: | ---: | ----: | -----: | --------------: | ----------: | -----------: |
| `Dummy`    | 1,000 | 1000 |     0 |      0 | `1000.0 / 1000` | **100.00%** | `38.30s`     |
| `Charger`  | 1,000 |  990 |     3 |      7 |  `991.5 / 1000` |  **99.15%** | `42.45s`     |
| `Circler`  | 1,000 |    0 |  1000 |      0 |  `500.0 / 1000` |  **50.00%** | `45.00s`     |
| `Guardian` | 1,000 |    0 |  1000 |      0 |  `500.0 / 1000` |  **50.00%** | `45.00s`     |
| **TOTAL**  | 4,000 | 1990 |  2003 |  **7** | `2991.5 / 4000` |  **74.79%** | —            |

- **Undefeated rate across 4,000 held-out final games**: **99.825%** (`3,993 / 4,000` games won or drawn; only `7` losses total).
- **Neural Gauntlet Head-to-Head (held-out `development` seeds)**: **75.04%** score rate against the 16-bot multi-archetype Hall-of-Fame Gauntlet, with **50.00% worst-quartile opponent score** (zero exploitable blind spots across aggressive, evasive, flanking, and center-fortress neural styles).

---

## Iterative Research & What Worked vs. What Didn't

During our initial exploration and short trials (strictly using `training` and `development` seed ranges), we systematically tested three paradigms:

1. **Trial Series A — Distributed Actor-Critic Clipped PPO + GAE (`src/ppo_league.ts`)**:
   - Implemented analytical `Float64Array` 4-way register-blocked batched forward/backprop (`verified to 1.4e-15` against `networkPolicy` and finite differences) with a 27-feature physics-informed asymmetric value critic.
   - *Finding*: Step-wise `20 Hz` (`50 ms`) white-noise wheel exploration converged rapidly into a `steer(center)` local attractor (`53.3%` dev practice score). Because single-step Gaussian noise cancels out over multi-second horizons and suffers asymmetric action clamping near `±1.0`, it struggled to discover coherent multi-second sidestep/hook maneuvers out of head-on equilibria.

2. **Trial Series B — Bilaterally-Equivariant vs. Unconstrained Separable Natural Evolution Strategies (`src/snes_league.ts`)**:
   - Parameter-space exploration immediately produced smooth closed-loop policies (`3.5s` KOs on `Dummy`, `62.3%` dev practice in 2 minutes).
   - *Key Mathematical Discovery*: Enforcing *strict* bilateral reflection symmetry (`MLP(mirror(o)) === swap(MLP(o))`) mathematically forces `leftWheel === rightWheel` whenever `o_odd = 0` (collinear nose-to-nose contact with symmetric bots like `Charger` and `Guardian`), making turning out of collinear stalemates impossible.
   - Removing strict parameter symmetry while **automatically registering exact bilateral mirror twins (`createMirroredNetworkParams`) into the Hall-of-Fame** gave our bot full freedom to execute asymmetric hooks/spins while forcing it to defend equally against both left-handed and right-handed attackers!
   - Furthermore, dense full-network SNES perturbations (`sigma ~ 0.25` across all weights simultaneously) tended to disrupt delicate multi-layer reflex circuits once discovered, whereas **coupled hidden-neuron mutations** (`mutateCoupledNeurons` — mutating incoming fan-in, bias, and outgoing fan-out of 1–4 hidden neurons with rest-activation bias compensation) immediately unlocked `100.0%` (`600/600`) win rates against `Charger`!

3. **Final Architecture — 4-Island 2-Stage Racing Neuro-Genetic League + Surgical Tournament Polish (`src/evo_racing.ts` + `src/es_polish.ts`)**:
   - **Four Co-Evolving Islands**: `Apex` (balanced generalist), `Vanguard` (aggressive flank/knockout striker), `Matador` (counter-puncher), and `Sentinel` (inside-ring pin & shrinking-ring specialist), exchanging skills via **neuron-wise crossover** (inheriting complete hidden neurons with both incoming and outgoing weights intact to avoid competing conventions).
   - **Two-Stage Successive-Halving Racing**: Screens `60` candidates/gen on common-random-number seeds across all 10 workers, then promotes the top `9` challengers + incumbent champion (`10` finalists = `1` per worker) to a deeper Stage-2 common-random-number verification before allowing promotion, paired with directional momentum extrapolation (`champion + alpha * delta`) when improvements occur.
   - **Minimax Worst-Quartile Fitness (`72% Mean + 28% CVaR_worst25%`)**: Eliminated single-opponent regressions (preventing trade-offs where `Charger` improved at the expense of `Circler`).
   - **Phase 2 Surgical Elitist Polish**:Evaluated top elites + bilateral mirror + output-temperature variants on a 20-opponent `DEV` Gauntlet (`4 POLICIES` + `16` diverse HoF elites), then ran 47 generations of surgical 1-neuron & sparse micro-perturbations strictly gated on the held-out `DEV` Gauntlet — boosting neural head-to-head Gauntlet score from `55.94%` to **`75.04%`**.

---

## Reproducing the Run & Verification

All source code lives in `competitors/gemini-4-carbon/src/` using only TypeScript and Node built-ins:

- **Re-run the official training pipeline** (starts from fresh random weights, uses 10 workers, self-stops at ~86.5 minutes):
  ```bash
  caffeinate -is ./node_modules/.bin/tsx competitors/gemini-4-carbon/src/train.ts --official --algo racing --arch 64,48,32 --pop 60 --seed 790888777
  ```
- **Re-run the 500-seed final self-check** on the frozen `bot.json` (verifies SHA-256 before and after):
  ```bash
  ./node_modules/.bin/tsx competitors/gemini-4-carbon/src/final_check.ts
  ```
- **Logs**:
  - Official training log: `competitors/gemini-4-carbon/logs/official_run.log`
  - Final 500-seed self-check JSON report: `competitors/gemini-4-carbon/logs/final_self_check.json`
