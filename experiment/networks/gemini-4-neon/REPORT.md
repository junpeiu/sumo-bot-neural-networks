# gemini-4-neon — Robot Sumo Entry Report

## Frozen Bot

- **File:** `competitors/gemini-4-neon/bot.json` (plain dense `{"layers":[{"weights":...,"biases":...}]}`, no `memory`, `recovery`, or `opening_selector`)
- **SHA-256:** `e8d1a059a996e0a7ce48ddfc2bb315a000604658126d99b5b8a862c448741902` (also saved in `bot.sha256`)
- **Architecture:** `15-48-48-2` (3 dense `tanh` layers, **3,120 weights**, **98 biases**; **1,609 free parameters** before expanding paired-unit Z₂ mirror equivariance)
- **Selected checkpoint:** `polishB_end`
- **Verified with `src/simulation.ts` `networkPolicy`:** Yes, and all four read-only `src/*.ts` files match `arena-manifest.json`.

---

## What We Built & Why

### 1. Exact Zero-Allocation Simulator (`code/sim.ts`)
We re-implemented the exact 2-bot physics loop, sensor observations, `mulberry32` RNG, and four `POLICIES` bots from `src/simulation.ts` without per-tick array/object allocations, using `Float64Array` and 4× unrolled matrix-vector multiplies. Verified via `code/verify.ts` across 40 seeds (108,000 ticks) and all 16 pairwise `POLICIES` matchups with **0 outcome/tick mismatches** and `maxDiff = 2.049e-9` (1–2 ULP floating-point accumulation amplified over 2,700 ticks). All final verification runs directly on the unmodified `src/simulation.ts` + `networkPolicy`.

### 2. Exact Z₂ Mirror Equivariance
The 15 sensors split cleanly into 9 even and 6 odd channels under left–right reflection (indices `1, 2, 4, 7, 10, 11` negate), while the 2 wheel powers `[L, R]` swap to `[R, L]`. Because `tanh` is odd, pairing hidden units `(u, v)` with mirrored/swapped weight blocks encodes exact Z₂ equivariance inside a standard plain dense `tanh` network (`maxSymErr = 4.163e-16` in `verify.ts`). This halves the free parameter count from 3,218 to **1,609**, doubles effective sample efficiency, and eliminates any exploitable left/right bias.

### 3. 4-Phase PSRO / League OpenAI-ES (`code/train_official.ts`)
Because `bot.json` runs deterministically with `tanh` outputs and head-to-head ranking rewards **unexploitability** (not just beating fixed practice bots), we used **OpenAI Evolution Strategies** (antithetic paired sampling from a shared 12M-float Gaussian `SharedArrayBuffer` noise table, Common Random Numbers across `(θ + σε, θ − σε)` on paired `(side 0, side 1)` matches, centered-rank fitness shaping, and Adam) with dynamic task chunking across **10 Node.js `worker_threads`** (to balance Apple Silicon's 4 performance + 6 efficiency cores):

1. **Phase 1 — Multi-Seed Lineage Discovery (20%, 17.7 min):** Three independent fresh random lineages (`LinA_Aggro`, `LinB_Bal`, `LinC_Edge`, 128 candidates/gen, 10 matches/cand) with distinct shaping profiles and exploration schedules. Best lineage (`LinC_Edge`, 69% Nash share) was promoted to `Main`; all snapshots seeded the Hall of Fame (`HoF`).
2. **Phase 2 — PSRO Main ↔ Exploiter Cycles (54%, 47.8 min, 6 cycles × ~8 min):** Each cycle trains a dedicated exploiter (112 candidates/gen, 8 matches/cand) against the current frozen `Main` (80% weight) + `POLICIES` (20% weight), alternating **forked+jittered** (odd cycles) and **fresh random** (even cycles) initializations. The exploiter is then frozen and added to `HoF`, and `Main` (144 candidates/gen, 14 matches/cand) hardens via **Prioritized Fictitious Self-Play (PFSP)** weighting `(1.04 - winRate)^2.4 + 0.04` over `HoF` (capped at 44 entries preserving the 12 hardest, 3 oldest, and 10 newest), plus `POLICIES` (with a guaranteed `Dummy` slot whenever `Dummy < 98%`) and `self_latest`.
3. **Phase 3 — Pure-Sparse Nash & Worst-Matchup Polish (18%, 14.6 min):** Computes an approximate Nash equilibrium (via CFR+ regret matching in `code/game_theory.ts`) over the 18 hardest `HoF` members + 4 `POLICIES`. `Polish_A` (160 candidates/gen, 20 matches/cand, `σ: 0.045→0.012`) polishes against the Nash mixture + PFSP using pure-sparse scoring (`1 / 0.5 / 0` + tiny `0.008–0.01` tiebreakers). `Polish_B` (160 candidates/gen, 24 matches/cand, `σ: 0.025→0.008`) polishes specifically against the 8 worst matchups + `POLICIES`.
4. **Phase 4 — Disjoint Development-Seed Selection (3.1 min):** Screens 30 saved candidates down to 26 + 4 `POLICIES`, runs a full 30-entrant round-robin on **100 disjoint dev seeds × 2 sides** (`[2520100000..2520100099]`, 200 games/pair), ranks by `0.45*vsNash + 0.30*vsTop10 + 0.15*meanAll + 0.10*minAll`, and confirms the top 5 on **200 additional disjoint dev seeds × 2 sides** (`[2520200000..2520200199]`, 400 games/pair).

### 4. Key Reward Shaping Insight
In early trials, pure `(oppR - myR) / R` radial-margin shaping on draws caused the network to **squat at the dead center** (`r ≈ 0.2`) and pin opponents at `r ≈ 1.03` (1 robot diameter `0.86` away), which maximizes `oppR - myR` without ever pushing the opponent past `finalRadius = 1.75`. Switching early-phase draw shaping to emphasize **opponent outward radius** (`oppR / R`) and **peak outward radius after tick 180** (`max(oppR / R)`), strictly bounded below win (`1.0`) and above loss (`0.0`), gave a smooth uphill gradient toward the ring edge before annealing to pure-sparse outcome in Phase 3.

---

## What We Tried (Pre-Official Trials)

All trials used only `training` and `development` seeds and ran before the official run (which started strictly from fresh random weights):

| Trial | Method | Arch | Result / Finding |
|---|---|---|---|
| `es_32_sym` (1 min) | OpenAI-ES, `σ: 0.08→0.02`, small margin | `15-32-32-2` sym | Hit `62.5%` (`Du:100%`, `50%` draws) at 3.77M ticks/s; `σ` decayed too fast to break deadlocks. |
| `ppo_48_sym` (1.5 min) | Data-parallel PPO, asymmetric critic (`30-64-64-1`), `γ=0.995` | `15-48-48-2` sym | Reached **`83%` vs `Charger`** (`70.75%` overall) via an inside-spiral during shrink, then regressed; `γ=0.995` discounted terminal rewards over 900 steps to `0.011`. |
| `ppo_p2` (2 min) | PPO with `γ=0.999`, `λ=0.97`, `μ` cap `2.2→4.0`, `std=0.85` | `15-48-48-2` sym | Fast (`78k` updated steps/s) but stayed at `62.5%` draws because high i.i.d. 20 Hz Gaussian noise washes out sustained multi-second maneuvers. |
| `es_e2` (3 min) | OpenAI-ES, `σ: 0.12→0.04`, heavy `margin` (`0.22`) | `15-32-32-2` sym | Pushed `Circler` to `r₁=1.15` (`r₀=0.29`) and `Guardian` to `r₁=1.03` (`r₀=0.18`), revealing the center-squatting reward bug. |
| `smoke` (19 s) | 4-phase PSRO ES with `oppOut + maxOppOut` fix | `15-48-48-2` sym | `LinB_Bal` hit `85%` vs `Charger` in 3 seconds; verified full 4-phase pipeline end-to-end. |

*Note on trial wall-clock:* Active build/trial work took ~25 minutes total (17:23–17:42 EST, plus brief fixes/smoke test at 22:48–22:51 EST); the laptop entered sleep on battery between sessions while waiting for AC power. All trial outputs were removed after the official run; the official run itself ran continuously on AC power under `caffeinate -is`.

---

## Official Run Summary (`official_run.log`)

- **Started:** `2026-12-18T05:31:18.251Z` (00:31:18 EST, AC power, idle load `1.20 1.67 1.89`)
- **Finished:** `2026-12-18T06:55:06.929Z` (01:55:06 EST)
- **Wall-clock duration:** **83.81 minutes** (5,028.7 s — self-terminated under the 90:00 cap)
- **Compute:** 10 worker threads, Node.js `v26.7.0` on Apple Silicon (10 cores: 4P + 6E, 16 GB RAM), **1,968 generations**, **2,937,912 games**, **7.35 billion physics ticks** (`7,347,332,843`)
- **Seed:** `20261217` (fresh random Xavier initialization)

### PSRO Progression
- **Phase 1:** `LinA_Aggro` briefly hit `Ch:100%` (gens 60–120) and `LinC_Edge` hit `Ch:83%` (gen 140). `LinC_Edge` won the Phase 1 dev round-robin (69% Nash weight).
- **Phase 2 (all 6 exploiters found and absorbed):**
  - `Exp_1` (fork): `98.1%` vs `Main` → `Main_c1` hardened to `opp(10)=84% / min 50%`
  - `Exp_2` (fresh): `100.0%` vs `Main` (872 avg ticks) → `Main_c2` hardened to `opp(10)=78% / min 50%`
  - `Exp_3` (fork): `100.0%` vs `Main` → `Main_c3` hardened to `opp(10)=70% / min 50%`
  - `Exp_4` (fresh): `100.0%` vs `Main` → `Main_c4` hardened to `opp(10)=62% / min 50%`
  - `Exp_5` (fork): `86.9%` vs `Main` → `Main_c5` hardened to `opp(10)=58% / min 38%`
  - `Exp_6` (fresh): `100.0%` vs `Main` → `Main_c6` hardened to `opp(10)=55% / min 49%`
- **Phase 3:** `Polish_A` climbed from `opp(10)=50%/min 50%` to **`80%/min 50%`**; `Polish_B` climbed from `opp(8)=73%/min 50%` to **`86%/min 50%`**.

### Phase 4 Champion Selection (Disjoint Dev Seeds)
Top 5 of the 30-entrant round-robin (100 seeds × 2 sides = 200 games/pair, `selection.json`):

| Rank | Checkpoint | Composite | vsNash | vsTop10 | MeanAll | MinAll | Elo | Worst Opp |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 1 | `polishB_g25` | 60.90% | 50.0% | 69.4% | 83.8% | 50.0% | 2499 | `Charger` |
| 2 | **`polishB_end`** | 60.73% | 43.9% | **79.1%** | **86.7%** | 42.5% | **2542** | `polishB_g25` |
| 3 | `main_c6_end` | 53.55% | 50.0% | 53.9% | 65.8% | 50.0% | 2313 | `Charger` |
| 4 | `polishA_g60` | 50.90% | 48.2% | 54.1% | 75.3% | 17.0% | 2402 | `polishB_end` |
| 5 | `main_c6_g60` | 46.57% | 44.9% | 48.5% | 63.6% | 22.8% | 2294 | `polishB_end` |

200-seed × 2-side confirmation (400 games/pair) on top 5: **`polishB_end`** won (`confScore = 53.89%`, `vsPeers = 62.7%` vs `polishB_g25`'s `53.82%` / `54.4%`). Notably, `polishB_end` scored 86.7% across all 29 opponents and 79.1% against the top 10 (including 90.0% vs `polishA_end`, 83.0% vs `polishA_g60`, 83.5% vs `polishA_g30`, and 97.5% vs `main_c4_g60`).

*Honest observation:* As `Main` hardened against 6 increasingly strong exploiters, it dropped the risky inside-spiral lines that briefly beat `Charger` 100% in Phase 1 (because those lines were trivially exploitable by aggressive self-play/exploiters) and settled on a rock-solid, zero-loss positional equilibrium against the three active `POLICIES` bots while dominating other neural networks.

---

## Final Self-Check Results (Frozen `bot.json`)

Evaluated **once** after freezing `bot.json` on the 500 `final` seeds `[4191200000..4191200499]` from both sides (1,000 games per opponent, 4,000 games total) using `src/simulation.ts` + `networkPolicy`:

| Opponent | Record (W-D-L) | Score | Side 0 Wins | Side 1 Wins | Avg Ticks |
|---|---:|---:|---:|---:|---:|
| `Dummy` | 1000-0-0 | 100.00% (1000.0/1000) | 500 | 500 | 2299 |
| `Charger` | 0-1000-0 | 50.00% (500.0/1000) | 0 | 0 | 2700 |
| `Circler` | 0-1000-0 | 50.00% (500.0/1000) | 0 | 0 | 2700 |
| `Guardian` | 0-1000-0 | 50.00% (500.0/1000) | 0 | 0 | 2700 |
| **Overall** | **1000-3000-0** | **62.50% (2500.0/4000)** | **500** | **500** | **2600** |

**0 losses out of 4,000 games** (`simOut = 0` across all 4,000 games). `bot.json` was not modified after this evaluation.

---

## Commands to Rerun

Run from the repository root (`.`):

```bash
# 1. Verify simulator equivalence and Z2 symmetry
./node_modules/.bin/tsx competitors/gemini-4-neon/code/verify.ts

# 2. Run the official training run (check AC power & idle first)
caffeinate -is node competitors/gemini-4-neon/code/train_official.ts \
  --minutes 88.5 --workers 10 --arch 15-48-48-2 --sym true \
  --seed 20261217 --outDir competitors/gemini-4-neon

# 3. Record SHA-256 and run the official 500-seed final self-check
shasum -a 256 competitors/gemini-4-neon/bot.json
./node_modules/.bin/tsx competitors/gemini-4-neon/code/eval_official.ts \
  --bot competitors/gemini-4-neon/bot.json --split final --count 500 --confirm-frozen
```

---

## Seed & Rule Compliance

- **Training seeds used:** `[820000000, 829999999]` (optimization only).
- **Development seeds used:** `[2520000000, 2520000039]` (monitoring), `[2520001000, 2520001019]` (PFSP win-rate refresh & screening), `[2520100000, 2520100099]` (Phase 4 round-robin), `[2520200000, 2520200199]` (Phase 4 top-5 confirmation).
- **Final seeds used:** `[4191200000, 4191200499]` — touched **only once** after `bot.json` was frozen.
- **`doNotUse` seeds:** Never accessed.
- **No external packages, no ML libraries, no other agents, no web access, no pretrained weights, no files written outside `competitors/gemini-4-neon/`.**
