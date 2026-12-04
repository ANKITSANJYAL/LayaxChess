# PROGRESS (hand-off between sessions; ≤40 lines; overwrite this file, don't append to it)
Stage: 6 (Benchmark report + demo) IN PROGRESS, paused 2026-12-05 01:15 by user
## Stage 6 resume here
- Code done + committed (82cd9f3..d3dabd1): eval/{latency,worst,report_figs}.py, render/demo.py + replay_template.html,
  `planner` window policy (test: = full planner). GPU 4090 Secure (~$0.36) APPROVED; user starts `/runpod-run configs/eval/latency_gpu.yaml`.
- Done runs: latency_local 20261205-010525 (MPS p50 43 ms, CPU 102 ms, planner 0.13 ms; CPU p95 maybe contended -> re-run).
- Race 20261205-011053_stage6_race STOPPED partway (planner 300/300 never dies in-dist+OOD; heuristic = St.3; zero-shot 10.4/8.3).
  TODO: rerun latency_local, stage6_race (~50 min), worst_errors; fill worst_run in configs/eval/report_figs.yaml;
  write configs/render/demo.yaml (gif seed = level nearest fine-tuned median distance), run demo; REPORT.md; GPU pod; stage-close.
Updated: 2026-12-05

## Done
- Stages 0–4 (docs/0{1..4}_*.md). Stage 5: docs/05_calibrate_dagger.md. Temperature fit (laya fitter, raw logits),
  one DAgger round + compute-unmatched control on a 4090, eval, confidence-gate sweep. Code 831b011..488c486.
- Final checkpoint = DAgger: runs/20261204-165938_train_r2_dagger/checkpoint, calibration
  runs/20261204-230652_calibrate_r2_dagger/calibration.json (T = 1.311; verified that Agent applies it).
- Runs: calibrate R2 20261204-212542 · DAgger data 20261204-213737 · control 20261204-171332 ·
  eval 20261204-231601_stage5_dagger · gate 20261205-000445_gate_r2_dagger.

## Findings (negative results included)
- Temperature ≈ no-op (T 1.24/1.31). The model is calibrated vs its soft labels (ECE_acc 0.006); opt-ECE 0.55 is the
  tie effect (k tied best moves → top p ≈ 1/k) and no T fixes it (T = 0.1 → 0.475).
- DAgger: small offline gain, closed-loop within noise; the extra epoch alone explains most of the death drop.
- Gate: every τ > 0 is worse than the model alone (heuristic worse everywhere; low top-p = safe tied states). Deploy without it.

## Open questions
- Wall deaths (~15/50) unchanged by DAgger: inspect before more training.
- OOD still dies in every game (death 0.98–1.00).
- A tie-aware confidence signal (mass on the top cluster) for any future gate / abstain.
- r51 conformance mismatch (Stage 7); systemone manifest `evaluation` schema; noulxp/0.1 registry acceptance.

## Key numbers (test split; closed loop = 50 levels, 300 rows max)
| policy | test opt | fatal | in-dist dist | death | OOD dist | OOD death |
|---|---|---|---|---|---|---|
| heuristic | 0.921 | 0.009 | 104.0 ± 87.5 | 0.94 | 63.7 ± 41.6 | 1.00 |
| laya R2 fine-tuned (St. 4) | 0.994 | 0.003 | 190.4 ± 97.8 | 0.76 | 90.1 ± 60.8 | 1.00 |
| + extra epoch (control) | 0.993 | 0.004 | 196.2 ± 98.8 | 0.70 | 84.8 ± 59.3 | 0.98 |
| **+ DAgger epoch** | **0.996** | **0.002** | **203.5 ± 93.4** | **0.68** | **96.6 ± 64.3** | 1.00 |
Latency p50 44 ms on MPS, 0 lost ticks in real time.

## Budget ledger (RunPod: $15 cap, $6 target)
spent ~$2.20; no pods or volumes live (reads 2026-12-04 17:31Z). Balance read $73.53 -> $72.76 across the Stage 5 pod
(account topped up since Stage 4; the project cap stays $15). uc74y8vmrc5ylb ~$0.42 · 8h8joxnt6nor95 $0.14 (lost) ·
nm4k65xv5x3qk8 R2 $0.47 · tyyq9n0kjhanga R1 ~$0.41 · px9oi3rmd998bf DAgger + control ~$0.76 (4090 Secure, 52 min).
Pod lessons: git bundle + rsync (no push); /workspace is a network FS; the 819 MB checkpoint upload took 10 min.

## Pointers
plan docs/00_plan.md · stage docs docs/0{1..5}_*.md · data card docs/data_card.md · notes docs/notes/ · spec docs/SPEC.md
