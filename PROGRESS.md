# PROGRESS (hand-off between sessions; ≤40 lines; overwrite this file, don't append to it)
Stage: 6 (Benchmark report + demo) CLOSED 2026-12-05 → next: Stage 7 (Export + package: ONNX parity ≤1e-3 on
500 states, NoulXP package + conformance, `noulxp serve` ×3 requests, `noulxp mcp` once). Read SPEC §7 first.
Updated: 2026-12-05

## Done
- Stages 0–5: docs/0{1..5}_*.md. Stage 6: docs/06_report_demo.md, REPORT.md, README.md, docs/index.html (Pages),
  demo GIF/WebP + 3D replay page. Code 82cd9f3..9670cdf.
- Final checkpoint = DAgger: runs/20261204-165938_train_r2_dagger/checkpoint; calibration
  runs/20261204-230652_calibrate_r2_dagger/calibration.json (T = 1.311).
- Stage 6 runs: race 20261205-092453_stage6_race · latency 092303_latency_local / 040354_latency_gpu ·
  worst 100458_worst_errors · demo 190530_demo.

## Findings (negative results included)
- A planner that sees only the same 10-row window finishes every level (in-dist + OOD): the model's crashes are learning errors.
- Real time: the cliff sits at one tick period. CPU (103 ms) drops OOD distance 94 → 31; ≥ 300 ms ≈ always-stay.
- Search beats System 1 on every axis here (0.14 ms, 0 crashes). Temperature ≈ no-op; gate hurts; DAgger ≈ noise.

## Open questions
- Wall deaths (~15/50) and OOD (crash in every level): inspect before any more training.
- System 1 + 2–3 row look-ahead verifier (REPORT §8): untested.
- r51 conformance mismatch; systemone manifest `evaluation` schema; noulxp/0.1 registry acceptance (Stage 7).

## Key numbers (closed loop, 50 levels, 300 rows max)
| policy | test opt | in-dist dist | death | OOD dist | OOD death |
|---|---|---|---|---|---|
| heuristic | 0.921 | 104.0 ± 87.5 | 0.94 | 63.7 ± 41.6 | 1.00 |
| laya fine-tuned (St. 4) | 0.994 | 190.4 ± 97.8 | 0.76 | 90.1 ± 60.8 | 1.00 |
| **+ DAgger (deployed)** | **0.996** | **203.4 ± 93.3** | **0.70** | **94.3 ± 63.9** | 1.00 |
| window planner | 1.000 | 300.0 | 0.00 | 300.0 | 0.00 |
Latency p50: 4090 `fast=True` 6.0 ms · MPS 43.6 ms · CPU 104 ms. Cost $0.51/1M (4090 batched, compile).

## Budget ledger (RunPod: $15 cap, $6 target)
spent ≈ $2.45; no pods live (latency pod yfmgo6u150k805 terminated ~04:09Z, $0.25). Earlier: uc74y8vmrc5ylb ~$0.42 ·
8h8joxnt6nor95 $0.14 · nm4k65xv5x3qk8 $0.47 · tyyq9n0kjhanga ~$0.41 · px9oi3rmd998bf ~$0.76.
Pod lessons: git bundle + rsync (no push); /workspace is a network FS; 819 MB checkpoint upload ≈ 10 min.

## Pointers
plan docs/00_plan.md · stage docs docs/0{1..6}_*.md · REPORT.md · data card docs/data_card.md · notes docs/notes/ · spec docs/SPEC.md
