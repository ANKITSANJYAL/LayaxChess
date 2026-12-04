# Stage 5: Calibrate + DAgger + confidence gate

## What we built and why
Three ways to make the Stage 4 R2 model safer to deploy. Each has an ML idea behind it.

1. **Temperature scaling** (`src/lanerunner/train/calibrate.py`). *Calibration* means the model's
   stated probability matches how often it is right. Temperature scaling divides every logit
   (pre-softmax score) by one number T, fitted on held-out data: T > 1 softens, T < 1 sharpens.
   Argmax never changes, so only confidence moves. We fit T on val using **raw logits**: we call the
   model directly, because `laya.Agent` rounds probabilities to 1e-4. We use **laya's own fitter**
   (`laya.calibrate.fit_temperature_map`, which minimises NLL against our soft labels) and write
   laya's calibration JSON, so `laya.Agent(..., calibration=path)` applies it.
2. **DAgger** (Dataset Aggregation; `src/lanerunner/data/dagger.py`). Stage 4 trained on states
   from planner play, but at test time the model reaches states its *own* mistakes created
   (covariate shift). DAgger lets the model drive, has the planner (the expert) label every visited
   state, adds those states to the training set, and retrains. One round on 200 reserved seeds
   (400000+), keep_prob 0.2. The model sees only the visible window; a test checks it (rule 7).
3. **Confidence-gated fallback** (`src/lanerunner/eval/gate.py`). If the model's top probability is
   below τ, the hand-written heuristic acts instead. Sweeping τ traces *automation rate* (share of
   decisions the model makes) against survival. Model decisions are cached per window and shared
   across τ values: the sweep reuses them because games with different τ coincide until they diverge.

## Key decisions (alternative rejected)
- Fit T against the **soft label** (NLL), not the opt event: no single T can fix opt-ECE (see numbers).
- Raw logits for fitting (Agent's rounded probabilities: lose resolution, cause ties).
- laya's fitter and calibration format (a hand-written LBFGS fitter: a second code path to trust).
- **Control run**: the same extra epoch without DAgger rows (no control: "more training" would be credited to DAgger).
- DAgger retrain continues from the Stage 4 checkpoint, recipe LRs, σ = 0.1 (= Stage 4's final σ).
- Pure model rollouts (β = 0, no expert mixing): Stage 2 already covered expert states.
- Code reached the pod as a git bundle over rsync (a GitHub push without asking).

## Numbers
**5a Temperature** (R2 Stage 4 checkpoint; `runs/20261204-212542_calibrate_r2/metrics.json`). Fitted T = **1.240**.
| split | T | NLL | ECE (opt event) | ECE (acc event) | mean conf |
|---|---|---|---|---|---|
| test | 1 | 1.067 | 0.547 | 0.0057 | 0.448 |
| test | 1.24 | 1.066 | 0.551 | **0.0023** | 0.444 |
| OOD | 1 | 0.978 | 0.489 | 0.0085 | 0.494 |
| OOD | 1.24 | 0.974 | 0.492 | 0.0076 | 0.489 |
Sweep: even T = 0.1 (10× sharpening) only takes test opt-ECE to 0.475; it costs NLL 1.25 and ECE_acc 0.077.
DAgger checkpoint: T = 1.311, test NLL 1.061 → 1.059, opt-ECE 0.552 → 0.555 (`runs/20261204-230652_calibrate_r2_dagger`).
**Negative result:** the model is already calibrated against its own labels. The 0.55 "miscalibration"
is the tie effect: k equally good moves → top prob ≈ 1/k although the pick is optimal.
Temperature cannot separate tied logits.

**5b DAgger collection** (`runs/20261204-213737_dagger_r2/metrics.json`): 60,000 model decisions on 200
levels; non-optimal picks 0.85 %, fatal 0.53 %; 1.6 deaths per level (18 % of levels without one);
11,939 states → 13,212 rows (single_safe ×2) → aggregate 71,528 rows. Doomed (all-fatal) states 1.4 %
of visits vs 0.8 % under Stage 2's planner + ε play: the model walks into states it cannot escape.

**Retrain** (RTX 4090, pod px9oi3rmd998bf, ~$0.76): DAgger `runs/20261204-165938_train_r2_dagger`
(12.3 min, 97 samples/s); control `runs/20261204-171332_train_r2_extra_epoch` (10.3 min).
Val-400 opt 0.9875 → 0.9900 for both; NLL 1.115 → 1.108 (DAgger) / 1.098 (control).

**Eval** (`runs/20261204-231601_stage5_dagger/metrics.json`; same splits/seeds as Stage 4; heuristic reproduced exactly)
| policy | test opt | test fatal | OOD opt | OOD fatal | in-dist dist | death | OOD dist | OOD death |
|---|---|---|---|---|---|---|---|---|
| Stage 4 R2 | 0.994 | 0.003 | 0.981 | 0.013 | 190.4 ± 97.8 | 0.76 | 90.1 ± 60.8 | 1.00 |
| + control epoch | 0.993 | 0.004 | 0.983 | 0.012 | 196.2 ± 98.8 | 0.70 | 84.8 ± 59.3 | 0.98 |
| **+ DAgger epoch** | **0.996** | **0.002** | **0.986** | **0.008** | **203.5 ± 93.4** | **0.68** | **96.6 ± 64.3** | 1.00 |
**Reading:** the extra epoch alone explains most of the death drop (0.76 → 0.70). DAgger adds a small,
consistent offline gain (OOD fatal 0.013 / 0.012 → 0.008), but no closed-loop difference beyond noise
(SE of the distance mean ≈ 13 with 50 levels). DAgger did **not** fix wall deaths (15 vs 17 control, 14 Stage 4). Real-time = closed loop (p50 44 ms, 0 lost ticks).
**Confound:** the control is not compute-matched: 912 optimizer updates vs 1,118 for DAgger (+23 %, more rows).
So even the small offline gain may be extra updates rather than DAgger states.

**5c Gate** (DAgger checkpoint, T = 1.311; `runs/20261205-000445_gate_r2_dagger/metrics.json`, figure `figures/gate_sweep.png`)
| τ | test auto | test opt | test fatal | in-dist auto | death | dist | OOD auto | OOD dist |
|---|---|---|---|---|---|---|---|---|
| 0 (model) | 1.00 | **0.996** | **0.0023** | 1.00 | **0.70** | **203.4** | 1.00 | **94.3** |
| 0.3 | 0.40 | 0.975 | 0.0051 | 0.35 | 0.72 | 183.5 | 0.44 | 89.9 |
| 0.5 | 0.29 | 0.962 | 0.0060 | 0.25 | 0.82 | 162.8 | 0.33 | 72.7 |
| 0.9 | 0.23 | 0.958 | 0.0070 | 0.18 | 0.86 | 160.9 | 0.23 | 71.6 |
| heuristic | 0 | 0.921 | 0.0086 | 0 | 0.94 | 104.0 | 0 | 63.7 |
**Negative result:** every τ > 0 is worse than the model alone on offline opt/fatal and on closed-loop
distance; closed-loop death is worse or equal within noise (OOD τ = 0.3: 0.98 vs 1.00, one level). The
fallback is worse than the model everywhere, and top probability flags *tied safe* states as
"unsure" (τ = 0.5 hands off 71 % of test decisions). Recommendation: deploy without the gate.
(τ = 0 death 0.70 vs 0.68 in the eval: cached decisions fix each window's tie-break.)

## Reproduce
```bash
uv run python -m lanerunner.train.calibrate --config configs/calibrate/r2.yaml         # MPS ~9 min
uv run python -m lanerunner.data.dagger --config configs/data/dagger_r2.yaml           # MPS ~36 min
# GPU (git bundle + rsync of the Stage 4 checkpoint and data; /runpod-run): both on one pod
uv run python -m lanerunner.train.finetune --config configs/train/r2_dagger.yaml       # 12 min on a 4090
uv run python -m lanerunner.train.finetune --config configs/train/r2_extra_epoch.yaml  # 10 min
uv run python -m lanerunner.train.calibrate --config configs/calibrate/r2_dagger.yaml
uv run python -m lanerunner.eval.run --config configs/eval/stage5.yaml                 # MPS ~48 min
uv run python -m lanerunner.eval.gate --config configs/eval/gate_r2_dagger.yaml        # MPS ~22 min
```
Smoke configs: configs/calibrate/smoke.yaml, configs/data/dagger_smoke.yaml, configs/eval/gate_smoke.yaml.

## Tests added (6; 1 slow)
tests/test_calibrate.py (sharpening keeps argmax; ties cap opt-confidence; laya's fitter recovers a known T, slow);
tests/test_dagger.py (rule 7: the model receives only Window objects, and every stored state is one it saw;
respawn keeps play going); tests/test_gate.py (threshold routing, cache reuse, τ > 1 never calls the model; offline endpoints).

## Known gaps
- The DAgger collection run's git_hash says `99c4f43-dirty`: it started before the commit. The code is identical to 831b011 except formatting.
- Control not compute-matched (912 vs 1,118 updates); a fair control would use max_steps = 4471 micro-steps.
- The eval's `unseen` view compares against Stage 2 train only; for the DAgger/control checkpoints it is not truly unseen.
- Run-dir timestamps mix clocks: pod runs are named in UTC (16:59, 17:13), local runs in local time (21:37, 23:16);
  provenance holds via data_sha256 (DAgger train.r2 82e88000… = runs/20261204-213737_dagger_r2).
- Calibration is verified to be applied: on 16 val rows, Agent(calibration=...) probs = softmax(z/1.311) within 1.3e-4
  (vs 4.0e-3 for T = 1). One-off check, not a test (needs the 819 MB checkpoint).
- One DAgger round, one seed: the closed-loop differences are within noise. More rounds/levels would be needed to claim a gain.
- The gate's confidence is top probability. A tie-aware signal (mass on the top cluster) or a better fallback is untested.
- OOD still dies in every game; wall deaths (~15/50) are unexplained (inspect before more training).
- Sweep figure plots survival only (for OOD, distance is the informative column). Pod: the 819 MB upload took 10/52 min.

## Check answers
1. A temperature rescales all logits equally, so tied logits stay tied. A model that gives three
   equally good moves 0.33 each keeps a top prob near 0.33 at any T, yet its pick is optimal. Only a
   different confidence signal (e.g. mass on the set of top moves) or different labels would fix the opt-event ECE.
2. The gate helps only if (a) low confidence marks the states where the model is actually wrong, and
   (b) the fallback is better than the model on those states. Both failed: low confidence mostly marks
   safe tied states, and the heuristic (fatal 0.0086) is worse than the model (0.0023) overall.
3. Without the control we would credit DAgger with the full drop in death rate (0.76 → 0.68). The
   control shows that one more epoch on the old data gives 0.76 → 0.70, so DAgger's own share is ≈ 0.02 (noise).
