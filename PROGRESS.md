# PROGRESS (hand-off between sessions; ≤40 lines; overwrite this file, don't append to it)
Stage: 4 (Fine-tune), IN PROGRESS: GPU run DONE + synced; eval, docs, stage-close remain
Updated: 2026-12-04

## Done
- Stages 0–3 (see docs/0{1,2,3}_*.md). Stage 3 re-run on clean hash b7dcde0: runs/20261204-154300_stage3_baselines, metrics identical.
- Stage 4: src/lanerunner/train/finetune.py (laya train_model loop + bf16, abort check, val per epoch, T reset to 1),
  configs/train/{r2,smoke_mps}.yaml, tests/test_train.py (3; 1 slow). Base = convaiinnovations/laya @ ed6524f (vendor/laya-hf has LFS pointers only).
- MPS smoke runs/20261204-155758_smoke_mps: 16 steps, finite loss, val_nll 2.00→1.61, 3.9 samples/s fp32 → full run ≈8.3 h on MPS (too slow).
- Spike: laya.load OK; noulxp export parity 2e-5; check 51/52 (r51 empty-instructions refusal mismatch, laya 0.5.12 vs noulxp 0.5.0; see notes/friction_log).
- noulxp 0.5.0 installed in dev extra (git pin 098a819, no laya extra; user approved).

## Next (Stage 4)
1. DONE: runs/20261204-123446_train_r2 (4090, 18.7 min, 103.8 samples/s, exit 0, hash 2e1ec06; synced, 9 files sha256 match).
   val (400 rows): before nll 1.959 / opt 0.693 → ep1 1.154 / 0.980 → ep2 1.115 / 0.988. checkpoint_latest not synced (= rolling copy).
2. Commit (PROGRESS, notes/runpod.md, runpod-run skill). Eval the checkpoint with configs/eval (kind: laya, model: runs/<id>/checkpoint); + option-order permutation check (plan risk 5, still not done); docs/04_finetune.md; stage-close

## Open questions
- r51 conformance mismatch (Stage 7): custom request set or upstream fix
- Laya output probs are rounded to 1e-4 (agent.py:1514): Stage 5 temperature fitting needs raw logits
- Two ECEs (opt vs acc event) disagree on tied labels: pick the Stage 5 calibration target
- frogger ε / batch size / RLCD weights (GPU throughput answered: 4090 = 104 samples/s, 9 GB)
- systemone manifest `evaluation` schema; registry acceptance of runtime.standard noulxp/0.1

## Key numbers (runs/20261204-154300_stage3_baselines; clean hash b7dcde0)
| policy | test opt | test fatal | ECE (opt) | closed-loop dist (in-dist) | death |
|---|---|---|---|---|---|
| stay | 0.675 | 0.251 | 0.285 | 10.4 ± 3.8 | 1.00 |
| heuristic | 0.921 | 0.009 | 0.039 | 104.0 ± 87.5 | 0.94 |
| laya R1 zero-shot | 0.734 | 0.188 | 0.352 | 14.2 ± 7.8 | 1.00 |
| laya R2 zero-shot | 0.668 | 0.259 | 0.311 | 10.4 ± 3.8 (= stay) | 1.00 |
Laya latency on MPS: p50 43–49 ms (0 lost ticks in real time). Heuristic at a simulated 0.5 s: 11.8 rows.
Lesson: offline opt-rate is not closed-loop survival (heuristic: 92 % opt but 47/50 deaths).

## Budget ledger (RunPod: $15 cap, $6 target)
spent: ~$1.44, no pods or volumes live (list-pods + list-network-volumes empty, 2026-12-04 ~14:56Z). uc74y8vmrc5ylb ~$0.42 (throttled CPU). 8h8joxnt6nor95 $0.14 (stopped at 572 s, cause unknown; restart refused, terminated, no artifacts).
nm4k65xv5x3qk8 $0.47 (balance 14.43→13.96) + network volume yexxw2cwx0 (deleted). tyyq9n0kjhanga (R1, US-NC-1, host-local disk) ~$0.41 (27 min; balance 13.96→13.56, last minutes may post). Balance $13.56.
## Pointers
plan docs/00_plan.md · stage docs docs/0{1,2,3}_*.md · data card docs/data_card.md · notes docs/notes/ · spec docs/SPEC.md
