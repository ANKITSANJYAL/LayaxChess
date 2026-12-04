# PROGRESS (hand-off between sessions; ≤40 lines; overwrite this file, don't append to it)
Stage: 3 (Baselines + eval harness), DONE. Next: Stage 4 (Fine-tune)
Updated: 2026-12-04

## Done
- Stages 0–2: plan, game + planner, dataset (clean re-run runs/20261204-145413_stage2_data, byte-identical)
- Stage 3: eval/{metrics,offline,closed_loop,realtime,policies,figures,run}.py; configs/eval/stage3.yaml; docs/03_metrics.md.
  laya 0.5.12 + torch 2.15 + matplotlib installed (user approved laya). Paid LLM: user said skip.
  50 tests (46 fast ~5.4 s, 4 slow). Token counter == laya build_sequence (600 seqs).

## Next (Stage 4: fine-tune; docs/SPEC.md §4)
0. Re-run `python -m lanerunner.eval.run --config configs/eval/stage3.yaml` on committed code (clean hash); update the run id in docs/03
1. Spike: fine-tuned checkpoint loads with `laya.load` and passes `noulxp check`
2. Adapt the notebook loop into train/ script (frogger recipe); R2 first; option shuffling is in data/items.py
3. Smoke on MPS with tiny data; then ask before RunPod (runpod-run skill)
4. Eval the checkpoint with configs/eval (kind: laya, model: <ckpt path>)

## Open questions
- Laya output probs are rounded to 1e-4 (agent.py:1514): Stage 5 temperature fitting needs raw logits
- Two ECEs (opt vs acc event) disagree on tied labels: pick the Stage 5 calibration target
- Option-order permutation check (plan risk 5) not done yet
- Real GPU throughput; frogger ε / batch size / RLCD weights
- systemone manifest `evaluation` schema; registry acceptance of runtime.standard noulxp/0.1

## Key numbers (runs/20261204-152033_stage3_baselines; dirty hash, re-run pending)
| policy | test opt | test fatal | ECE (opt) | closed-loop dist (in-dist) | death |
|---|---|---|---|---|---|
| stay | 0.675 | 0.251 | 0.285 | 10.4 ± 3.8 | 1.00 |
| heuristic | 0.921 | 0.009 | 0.039 | 104.0 ± 87.5 | 0.94 |
| laya R1 zero-shot | 0.734 | 0.188 | 0.352 | 14.2 ± 7.8 | 1.00 |
| laya R2 zero-shot | 0.668 | 0.259 | 0.311 | 10.4 ± 3.8 (= stay) | 1.00 |
Laya latency on MPS: p50 43–49 ms (0 lost ticks in real time). Heuristic at a simulated 0.5 s: 11.8 rows.
Lesson: offline opt-rate is not closed-loop survival (heuristic: 92 % opt but 47/50 deaths).

## Budget ledger (RunPod: $15 cap, $6 target)
spent: $0.00

## Pointers
plan docs/00_plan.md · stage docs docs/0{1,2,3}_*.md · data card docs/data_card.md · notes docs/notes/ · spec docs/SPEC.md
