# PROGRESS (hand-off between sessions; ≤40 lines; overwrite this file, don't append to it)
Stage: 4 (Fine-tune) DONE, closing; next = Stage 5 (Calibrate + DAgger)
Updated: 2026-12-04

## Done
- Stages 0–3 (docs/0{1,2,3}_*.md). Stage 4: docs/04_finetune.md (fine-tune script, R2 + R1 runs on a RunPod 4090,
  eval vs Stage 3 seeds, option-order check, review fixes: data sha256 + hardware in metrics.json).
- R2 run runs/20261204-123446_train_r2 (2e1ec06); R1 run runs/20261204-143121_train_r1 (ed485c4). Both synced, sha256 checked.
- Eval R2 runs/20261204-191620_stage4_finetune_r2 (8909e00); R1 runs/20261204-204141_stage4_finetune_r1 (5f01545);
  option order runs/20261204-194406_perm_r2_ft (benign flips 17–20 %, harmful ≤0.6 %).

## Next (Stage 5, SPEC §5)
1. Fit temperature on val for the R2 checkpoint; before/after on test + OOD (needs raw logits, see open questions).
2. DAgger round: run the model, relabel visited states with the planner, retrain 1 epoch (GPU: /runpod-run).
3. Confidence-gated fallback (below τ → heuristic); plot automation rate vs survival.

## Open questions
- Laya rounds output probs to 1e-4 (agent.py:1514): temperature fitting needs raw logits (call the model directly?)
- Calibration target: opt event vs acc event (they disagree on tied labels); ties are ~20 % of rows
- Wall deaths (R2 14/50, R1 15/50): why does the model steer into the edge? Inspect before DAgger
- r51 conformance mismatch (Stage 7); systemone manifest `evaluation` schema; noulxp/0.1 registry acceptance

## Key numbers (test split; closed loop = 50 levels, 300 rows max)
| policy | test opt | fatal | ECE | in-dist dist | death | OOD dist |
|---|---|---|---|---|---|---|
| heuristic | 0.921 | 0.009 | 0.039 | 104.0 ± 87.5 | 0.94 | 63.7 ± 41.6 |
| laya R2 zero-shot | 0.668 | 0.259 | 0.311 | 10.4 ± 3.8 | 1.00 | 8.3 ± 2.1 |
| laya R1 fine-tuned | 0.986 | 0.008 | 0.543 | 145.7 ± 92.0 | 0.84 | 50.7 ± 33.1 |
| **laya R2 fine-tuned** | **0.994** | **0.003** | 0.547 | **190.4 ± 97.8** | **0.76** | **90.1 ± 60.8** |
Latency p50 45–49 ms on MPS, 0 lost ticks in real time. OOD death is still 1.00 for every policy.

## Budget ledger (RunPod: $15 cap, $6 target)
spent ~$2.20; no pods or volumes live (reads 2026-12-04 17:31Z). Balance read $73.53 -> $72.76 across the Stage 5 pod.
uc74y8vmrc5ylb ~$0.42 · 8h8joxnt6nor95 $0.14 (lost, no artifacts) · nm4k65xv5x3qk8 R2 $0.47 · tyyq9n0kjhanga R1 ~$0.41 ·
px9oi3rmd998bf Stage 5 DAgger + control ~$0.76 (4090 Secure, 52 min; 10 min of it uploading the checkpoint).
Pod recipe + lessons: .claude/skills/runpod-run, docs/notes/runpod.md ("Verified on our pods").

## Pointers
plan docs/00_plan.md · stage docs docs/0{1..4}_*.md · data card docs/data_card.md · notes docs/notes/ · spec docs/SPEC.md
