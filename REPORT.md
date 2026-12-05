# LaneRunner × Laya: benchmark report

We fine-tuned **Laya** (a ModernBERT-large *decision model*: game state + a typed question in, one
probability per option out, in a single forward pass) to play **LaneRunner**, our headless 3-lane
endless runner. This report compares it with simple baselines, the zero-shot model, and an exact
planner. It covers offline accuracy, survival over whole levels, a real-time race, calibration,
latency and cost. Negative results are included.

![Real-time demo: zero-shot Laya, fine-tuned Laya, and the 10-row planner on the same unseen level](docs/report/demo.gif)

*Unseen level 500009 (chosen by rule: the fine-tuned model's median-distance level), real time.
The zero-shot model crashes at row 7. The fine-tuned model reaches row 230 (it crashes into a wall
after the 100 ticks shown). The planner finishes. The full levels are in the interactive
[3D replay page](docs/report/replay.html) (open the file in a browser; it needs no network).*

## Summary
- **Fine-tuning works.** Optimal-move rate rises from 0.67 to **0.996** on test states, and mean
  distance from 10 rows to **203 of 300**. That is about 2× the hand-written heuristic (104).
- **It still crashes on most levels.** 70 % of in-distribution and **100 % of OOD** levels end in a crash.
  Per move it is almost perfect (0.2 % fatal errors on test states), but 0.998^300 ≈ 0.55 predicts more finishes than the 30 % observed: in its own play the model drifts into states the planner rarely visits, where it errs more (distribution shift).
- **The 10 visible rows are enough to survive.** An exact planner that sees only the same window
  finishes **every** level, in-distribution and OOD. So the model's failures come from learning,
  not from missing information.
- **In real time, speed decides.** On a GPU (6 ms) or MPS (44 ms), thinking time costs nothing. On CPU
  (103 ms) OOD distance falls from 94 to 31 rows. At ≥ 300 ms per decision the model plays no better
  than "always stay".
- **Calibration:** the model is well calibrated against the planner's soft labels (ECE-acc 0.006).
  The large "best move" ECE (0.55) is caused by tied moves, and no temperature fixes it.
- **Cost:** about **$0.51 per 1M decisions** batched on an RTX 4090 (`compile=True`), and **6 ms
  p50** per decision with `fast=True`. Total GPU spend for the whole project so far: ≈ $2.45.

## Setup in brief
- **Game.** 3 lanes, 300 rows per level. Each tick the runner picks one move: left, right, jump, duck or stay.
  Obstacles: trains and walls (change lane), hurdles (jump), gates (duck). The game speeds up
  from 4 to 7 ticks/s (OOD levels: 8 to 14 ticks/s, with denser and new obstacle patterns). Rules: [docs/01_game.md](docs/01_game.md).
- **What models see.** A *window* of the next 10 rows plus the runner's lane, mode and timer, written as
  text. R2 = runner-centred features in words (the representation we deploy); R1 = a text grid.
  A test checks that no input depends on rows beyond the window.
- **Labels.** An exact search (the *planner*) looks 10 rows ahead and gives **soft labels**: equal
  probability on every move that is equally good. Data: [docs/data_card.md](docs/data_card.md).
- **Deployed model** = R2, fine-tuned 2 epochs, plus one *DAgger* epoch (we play the model, relabel the
  states it visits with the planner, and retrain), plus a fitted temperature T = 1.31.
- **Metrics** are defined in plain language in [docs/03_metrics.md](docs/03_metrics.md). The key ones:
  *opt* = share of moves that are among the planner's best; *fatal* = share that crash within 10
  rows although a safe move existed; *ECE* = the gap between stated confidence and how often the model is right.

## 1. Offline: per-state accuracy and calibration (5,128 test / 5,186 OOD states)
| policy | split | opt ↑ | fatal ↓ | acc ↑ | NLL ↓ | Brier ↓ | ECE ↓ | ECE-acc ↓ | coverage @ 0.9 |
|---|---|---|---|---|---|---|---|---|---|
| always stay | test | 0.675 | 0.251 | 0.164 | 3.86 | 1.04 | 0.285 | 0.796 | 1.00 |
| random | test | 0.654 | 0.276 | 0.201 | 1.61 | 0.25 | 0.454 | 0.001 | 0.00 |
| heuristic | test | 0.921 | 0.009 | 0.389 | 2.83 | 0.61 | **0.039** | 0.571 | 1.00 |
| Laya R1 zero-shot | test | 0.734 | 0.188 | 0.209 | 1.80 | 0.35 | 0.352 | 0.183 | 0.00 |
| Laya R2 zero-shot | test | 0.668 | 0.259 | 0.163 | 1.74 | 0.31 | 0.311 | 0.195 | 0.00 |
| Laya R1 fine-tuned | test | 0.986 | 0.008 | 0.438 | 1.08 | 0.022 | 0.543 | 0.008 | 0.22 |
| Laya R2 fine-tuned | test | 0.994 | 0.003 | 0.443 | 1.07 | 0.016 | 0.547 | 0.006 | 0.23 |
| **R2 + DAgger (deployed)** | test | **0.996** | **0.002** | **0.444** | **1.06** | **0.014** | 0.552 | 0.007 | 0.23 |
| heuristic | OOD | 0.925 | 0.022 | 0.444 | 2.58 | 0.56 | **0.035** | 0.516 | 1.00 |
| Laya R2 zero-shot | OOD | 0.590 | 0.356 | 0.152 | 1.75 | 0.37 | 0.239 | 0.202 | 0.00 |
| Laya R1 fine-tuned | OOD | 0.969 | 0.024 | 0.483 | 1.01 | 0.044 | 0.488 | 0.013 | 0.26 |
| Laya R2 fine-tuned | OOD | 0.981 | 0.013 | 0.489 | 0.98 | 0.033 | 0.489 | 0.009 | 0.27 |
| **R2 + DAgger (deployed)** | OOD | **0.986** | **0.008** | **0.493** | **0.97** | **0.029** | 0.498 | 0.014 | 0.28 |

`acc` is low for every policy because of ties: with k equally good moves, even a perfect model
matches a randomly tie-broken label only 1/k of the time. Runs: Stage 3 `20261204-154300`,
Stage 4 `20261204-191620` / `20261204-204141`, Stage 5 `20261204-231601` (all at T = 1; T does not
change the top move).

## 2. Closed loop: whole unseen levels (50 in-distribution + 50 OOD, turn-based)
| policy | in-dist distance | coins | crash rate | OOD distance | OOD crash rate | top crash causes (in-dist) |
|---|---|---|---|---|---|---|
| always stay | 10.4 ± 3.8 | 1.0 | 1.00 | 8.3 ± 2.1 | 1.00 | gate 21 |
| random | 11.2 ± 5.1 | 0.8 | 1.00 | 9.1 ± 2.1 | 1.00 | wall 17 |
| heuristic | 104.0 ± 87.5 | 10.8 | 0.94 | 63.7 ± 41.6 | 1.00 | train 32 |
| Laya R1 / R2 zero-shot | 14.2 / 10.4 | 1.4 / 1.0 | 1.00 | 9.6 / 8.3 | 1.00 | hurdle 30 / gate 21 |
| Laya R1 fine-tuned | 145.7 ± 92.0 | 25.4 | 0.84 | 50.7 ± 33.1 | 1.00 | hurdle 16, wall 15 |
| Laya R2 fine-tuned | 190.4 ± 97.8 | 32.3 | 0.76 | 90.1 ± 60.8 | 1.00 | wall 14, train 11 |
| **R2 + DAgger (deployed)** | **203.5 ± 93.4** | **34.5** | **0.68** | **96.6 ± 64.3** | 1.00 | wall 15, train 10 |
| **planner, 10-row window** | **300.0 ± 0** | 49.0 | **0.00** | **300.0 ± 0** | **0.00** | none |

± is the standard deviation over levels. A control run that trained one more epoch without the DAgger data
reached 196.2 / 0.70 / 84.8, so the extra epoch alone explains most of DAgger's gain (Stage 5).

## 3. Real-time race
The world keeps ticking while a policy thinks. A tick that passes before its decision is ready runs
with no new input (= stay). The `simulated` rows replay the deployed model with a fixed thinking
time, to find where real time starts to cost survival. Run `20261205-092453_stage6_race`.

| policy | thinking time (p50) | in-dist distance | crash rate | OOD distance | thinking ticks per decision (OOD) |
|---|---|---|---|---|---|
| planner, 10-row window | 0.14 ms | **300.0** | **0.00** | **300.0** | 0 |
| fine-tuned Laya, MPS | 44 ms | 203.4 ± 93.3 | 0.70 | 94.3 ± 63.9 | 0 |
| fine-tuned Laya, CPU | 103 ms | 192.9 ± 90.4 | 0.78 | 31.2 ± 19.1 | 0.09 |
| fine-tuned, simulated | 150 ms | 193.5 ± 83.5 | 1.00 | 9.7 ± 4.0 | 1.00 |
| fine-tuned, simulated | 300 ms | 11.9 ± 6.0 | 1.00 | 8.2 ± 1.8 | ≥ 1 |
| fine-tuned, simulated | 600 ms / 1 s | 10.0 / 10.4 | 1.00 | 8.3 / 8.3 | ≥ 2 |
| heuristic | 0.01 ms | 104.0 ± 87.5 | 0.94 | 63.7 ± 41.6 | 0 |
| zero-shot Laya, MPS | 43 ms | 10.4 ± 3.8 | 1.00 | 8.3 ± 2.1 | 0 |

![Distance vs thinking time](docs/report/figures/race_latency.png)

- The cliff sits at **one tick period**. In-distribution ticks last 143–250 ms, so 103 ms is safe there. On OOD
  (71–125 ms per tick), the CPU model loses ticks once the game speeds up: **30 of its 50 fatal
  mistakes were made on stale ticks**.
- At 150 ms, in-distribution play holds until the speed passes 6.7 ticks/s near row 270, and then every
  level ends in a crash (death rate 1.00 at a mean of 193 rows).
- A frontier-LLM baseline (seconds per call) was not run: it was skipped in Stage 3 (paid API).
  The simulated rows show what happens at that latency: ≥ 300 ms per decision is already as bad as always-stay.

## 4. R1 vs R2 ablation (identical recipe, one seed each)
| representation | zero-shot test opt | fine-tuned test opt / fatal | OOD opt / fatal | in-dist distance | OOD distance |
|---|---|---|---|---|---|
| R1 (text grid) | **0.734** | 0.986 / 0.008 | 0.969 / 0.024 | 145.7 | 50.7 (below the heuristic) |
| R2 (runner-centred words) | 0.668 | **0.994 / 0.003** | **0.981 / 0.013** | **190.4** | **90.1** |

R1 starts better but ends worse on every metric. A 0.5-point offline gap matters: per-move
survival 0.992 vs 0.997 compounds to 0.30 vs 0.64 over 150 moves. R1's OOD crashes are mostly
hurdles (25/50). One seed per arm, so there is no variance estimate; the gap is consistent across all metrics.

## 5. Calibration
| split | T | NLL | ECE (best-move event) | ECE-acc (soft-label event) | mean confidence |
|---|---|---|---|---|---|
| test | 1.00 | 1.061 | 0.552 | 0.0069 | 0.444 |
| test | 1.31 (fitted on val) | 1.059 | 0.555 | **0.0063** | 0.441 |
| OOD | 1.00 | 0.968 | 0.498 | 0.0141 | 0.490 |
| OOD | 1.31 | 0.963 | 0.499 | **0.0131** | 0.487 |

![Reliability, test](docs/report/figures/calibration_test.png)
![Reliability, OOD](docs/report/figures/calibration_ood.png)

- **The temperature barely changes anything.** The model already matches its soft labels. In the
  right panels the bars follow the diagonal.
- **The best-move ECE is a tie effect, not overconfidence.** When k moves are equally good, the honest
  output puts about 1/k on each, so confidence is ~0.33 while the top move is "right" ~100 % of the time
  (left panels). No temperature closes that gap (even T = 0.1 only gets to 0.53 on test).
- **Confidence-gated fallback** (below τ, hand control to the heuristic): every τ > 0 is worse than the
  model alone, because low top-probability marks safe tied states, not risky ones.
  ![Gate sweep](docs/report/figures/gate_sweep.png)
  We deploy without a gate. A tie-aware signal (the mass on the set of top moves) is an open idea.

## 6. The 20 worst confident errors
An error is a move that is not among the planner's best. We rank errors by the deployed model's
confidence in it (run `20261205-100458_worst_errors`).

| split | states | errors | of which fatal | errors at confidence ≥ 0.9 |
|---|---|---|---|---|
| test | 5,128 | 22 (0.43 %) | 12 | 1 |
| OOD | 5,186 | 70 (1.35 %) | 43 | 5 |

![Worst confident errors, test](docs/report/figures/worst_test.png)
![Worst confident errors, OOD](docs/report/figures/worst_ood.png)

Each tile shows the window (the runner at the bottom, the next 10 rows above), the model's bars, and an ✕ on
moves that the planner rates fatal.

- **Lane changes dominate:** 12/20 (test) and 18/20 (OOD). The model switches into a lane that becomes
  blocked within the window, while staying, jumping or ducking was safe. None of them is a move into the
  edge (that is a no-op). This matches the most common real crash causes (walls and trains, Section 2).
- **Confident errors are rare in distribution** (1 at ≥ 0.9). On OOD five are ≥ 0.9, up to 0.995: the
  model is confidently wrong on unfamiliar patterns. This is another reason a confidence gate cannot
  protect OOD play.
- 15 of the 20 test errors are in `danger` states (several moves crash). OOD errors cluster in
  `single_safe` states (exactly one move survives).

## 7. Latency and cost per 1M decisions
Deployed model (DAgger + T), batch 1 = one decision at a time (what real-time play needs); batch 32 =
offline labelling. Runs: `20261205-092303_latency_local` (Apple M-series, 10 threads),
`20261205-040354_latency_gpu` (RTX 4090 Secure Cloud at $0.89/h, torch 2.15 + cu132, TileLang 0.1.16).

| device / mode | p50 | p95 | batch 1 (/s) | batch 32 (/s) | cost per 1M, batch 1 | cost per 1M, batch 32 |
|---|---|---|---|---|---|---|
| RTX 4090, stock | 30.6 ms | 38.9 ms | 31 | 384 | $7.88 | $0.64 |
| RTX 4090, `compile=True` | 9.8 ms | 10.9 ms | 101 | **486** | $2.46 | **$0.51** |
| RTX 4090, `fast=True` | **6.0 ms** | **6.1 ms** | **167** | 431 | **$1.48** | $0.57 |
| Apple MPS | 43.6 ms | 48.6 ms | 23 | 31 | 12.1 h of own machine | 9.1 h |
| Apple CPU | 104 ms | 114 ms | 9.5 | 14 | 29.3 h | 19.3 h |
| planner (Python, CPU) | 0.12 ms | 0.16 ms | 7,811 | — | 2.1 min | — |
| heuristic (Python, CPU) | 0.01 ms | 0.02 ms | 92,000 | — | 11 s | — |

- GPU cost = $/h ÷ decisions per hour. Local hardware has no hourly price, so we give machine-hours.
- `compile` needs a 131 s warm-up at load and `fast` 47 s. Pick `fast` for live play and `compile` for bulk labelling.
- The GPU run took 17 minutes of pod time ($0.25), mostly uploading the 819 MB checkpoint.

## 8. System 1 vs System 2
Laya is a "System 1" policy: one forward pass, no search. The planner is "System 2": it explicitly
searches every move sequence over the window. An LLM would be a slower, more general System 2.

- **On this game, System 2 wins on every axis.** The planner is perfect (0 crashes), about 50× faster than the
  fastest GPU forward pass, runs on a CPU, and costs essentially nothing. The game is small:
  3 lanes × 3 modes × 10 rows of exact search fit in a fraction of a millisecond.
- **So why train System 1?** Because exact search does not exist for most real decisions. A decision model
  pays off where (a) no simulator or exact model of the world exists, (b) the state is only described in
  text, or (c) the search space is too large. LaneRunner is a toy where we *do* have the
  simulator. That is what lets us grade the model exactly and measure what one forward pass gives up.
- **What it gives up:** about 0.4 % of moves (and 1.4 % OOD) are wrong. Over a long horizon that compounds
  into crashing on most levels. The errors are short-horizon "trap" mistakes (a lane change into a lane
  that closes 3–5 rows later), which is the kind of mistake that look-ahead removes for free.
- **Latency is System 1's real advantage over an LLM.** At 6–44 ms it never misses a tick here, while
  anything ≥ 300 ms per decision fails completely (Section 3). An LLM-speed planner would lose to a
  one-row reflex.
- **A practical hybrid:** use System 1 for speed, and add a cheap verifier on its top move (e.g. a 2–3 row
  look-ahead) for the trap cases. We did not test this; it is a candidate for future work.

## Limitations
- **Toy domain:** a synthetic game with an exact planner. The absolute numbers say nothing about real tasks.
- **One seed per training arm.** The R1/R2, DAgger and control comparisons have no seed variance. Some
  differences (DAgger vs control) are within the level-to-level noise (sd ≈ 93 rows over 50 levels).
- **50 levels per closed-loop condition.** The standard error of the mean distance is about ±13 rows.
- **Labels look 10 rows ahead.** "Optimal" means optimal within the window, which is enough to never crash
  here (the planner proves it), but coins beyond the window are ignored.
- **OOD is not solved.** Every model crashes on every OOD level. DAgger data came from in-distribution levels only.
- **No LLM baseline** (paid; skipped by decision in Stage 3). LLM behaviour is approximated by simulated latency only.
- **Latency was measured on one machine per device class.** CPU numbers depend on the thread count (10
  here). GPU numbers come from one pod session. The demo GIF is a 100-tick excerpt; full levels are in the replay page.
- The calibration fit used the fitter's raw logits, while the public API rounds probabilities to 1e-4.
  Figures recomputed from the rounded outputs differ in the fourth decimal (ECE-acc 0.0064 vs 0.0063).

## Reproduce
```bash
uv sync -q --extra dev
uv run python -m lanerunner.eval.run --config configs/eval/stage6_race.yaml        # race, ~50 min on MPS
uv run python -m lanerunner.eval.latency --config configs/eval/latency_local.yaml  # CPU/MPS latency
uv run python -m lanerunner.eval.latency --config configs/eval/latency_gpu.yaml    # on a CUDA pod
uv run python -m lanerunner.eval.worst --config configs/eval/worst_errors.yaml     # worst errors
uv run python -m lanerunner.eval.report_figs --config configs/eval/report_figs.yaml
uv run python -m lanerunner.render.demo --config configs/render/demo.yaml          # GIF + 3D replay page
```
Earlier stages (data, training, calibration, DAgger): [docs/02_data.md](docs/02_data.md),
[docs/04_finetune.md](docs/04_finetune.md), [docs/05_calibrate_dagger.md](docs/05_calibrate_dagger.md).
