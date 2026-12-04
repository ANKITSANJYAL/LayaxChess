# PROGRESS (hand-off between sessions; ≤40 lines; overwrite this file, don't append to it)
Stage: 2 (Data), DONE. Next: Stage 3 (Baselines + eval harness)
Updated: 2026-12-04

## Done
- Stage 0: notes, docs/00_plan.md, docs/00_recon.md
- Stage 1: game, generator, exact planner, renderer (docs/01_game.md; clean re-run runs/20261204-143430_stage1_check)
- Stage 2: obs/{window,encode,tokens}, data/{rollout,items,build}; docs/02_data.md + docs/data_card.md.
  Dataset: runs/20261204-144555_stage2_data/data/{split}.{records,r1,r2}.jsonl (gitignored; regenerate with the build).
  37 tests (35 fast ~5 s, 2 slow).

## Next (Stage 3: baselines + eval harness)
0. Re-run `python -m lanerunner.data.build --config configs/data/stage2.yaml` on the committed code (clean hash); update run ids in docs/02_data.md + data_card.md
1. eval/offline.py: opt/fatal/acc, NLL, Brier, ECE15, reliability, selective@{.5,.7,.9}; weighted + unweighted; per-tier breakdown
2. eval/closed_loop.py on 50 levels from seeds 500,000+ (in-dist game = default + in_dist_overrides); deaths broken down by cause/tier
3. eval/realtime.py (rules pinned in docs/01_game.md); policies get a Window via `WindowPolicy` (never a Level)
4. Policies: stay, random, heuristic, zero-shot Laya R1/R2 (needs `laya` + torch: ask first, heavyweight dep). Paid LLM: ask
5. docs/03_metrics.md. Check our token count against laya's `build_sequence` once laya is installed

## Open questions
- Does our fine-tuned checkpoint load with `laya.load` and pass `noulxp check`? (Stage 4 spike, first item)
- Real GPU throughput (Stage 4); frogger ε / batch size / RLCD weights (unknown)
- systemone manifest `evaluation` schema; registry acceptance of runtime.standard noulxp/0.1
- Rare killer candidate: "only stay is safe" = 9/50,750 train states. Watch it in the death breakdown

## Key numbers (runs/20261204-144555_stage2_data; dirty hash, re-run pending)
| split | states | danger rate | single_safe | all_fatal | survival gap | max tok R1/R2 |
|---|---|---|---|---|---|---|
| train | 50,750 (58,316 weighted) | 0.628 | 0.151 | 0.008 | 0.000 | 240/260 |
| test | 5,128 | 0.628 | 0.149 | 0.009 | 0.000 | 240/256 |
| OOD | 5,186 | 0.767 | 0.233 | 0.013 | 0.000 | 240/264 |
Generator fallback rate 0.000. Window overlap with train: test 0.2 %, OOD 0. Parity slice: data/val_parity_ids.json (400).

## Budget ledger (RunPod: $15 cap, $6 target)
spent: $0.00

## Pointers
plan docs/00_plan.md · stage docs docs/0{1,2}_*.md · data card docs/data_card.md · notes docs/notes/ · spec docs/SPEC.md
