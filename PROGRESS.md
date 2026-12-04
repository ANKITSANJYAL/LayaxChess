# PROGRESS (hand-off between sessions; ≤40 lines; overwrite this file, don't append to it)
Stage: 1 (Game + planner), DONE. Next: Stage 2 (Data)
Updated: 2026-12-04

## Done
- Stage 0: notes, docs/00_plan.md, docs/00_recon.md
- Stage 1: game/{rules,engine,levels,episode,realtime}, planner/{search,check}, render/frames, runlog.
  Rules pinned in docs/01_game.md + configs/game/default.yaml. 23 tests (21 fast ~4 s, 2 slow 14 s).
  Generator bans "long traps" (doomed poses must die within H-2 rows), so the H=10 labeller provably survives.

## Next (Stage 2: Data)
0. Re-run `python -m lanerunner.planner.check --config configs/game/stage1_check.yaml` after the Stage 1 commit (clean git hash); update the run id in docs/01_game.md
1. obs/{r1,r2,question}: visible window only; pass obs (not Level) to model policies; rule-7 leakage test; ≤300 tokens
2. ε-random rollouts → ~50k states, soft labels + fatal flags; danger-rate on ε-play; splits by seed (train/val/test/OOD)
3. OOD generator knobs (higher speed/density, held-out combos e.g. train next to low barrier)
4. Measure the generator fallback rate (trap ban may thin levels); item builder shuffles options with gold
5. Data card

## Open questions
- Does our fine-tuned checkpoint load with `laya.load` and pass `noulxp check`? (Stage 4 spike, first item)
- Real GPU throughput (Stage 4); frogger ε / batch size / RLCD weights (unknown)
- systemone manifest `evaluation` schema; registry acceptance of runtime.standard noulxp/0.1
- Paid LLM baseline: ask the user in Stage 3

## Key numbers (runs/20261204-142957_stage1_check, 1000 seeds × 300 rows; dirty hash, re-run pending)
| oracle survival | H10 survival | danger rate (planner path) | single-best rate | survival gap | ms/label |
|---|---|---|---|---|---|
| 1.000 | 1.000 | 0.637 | 0.255 | 0.000 | 0.16 |

## Budget ledger (RunPod: $15 cap, $6 target)
spent: $0.00

## Pointers
plan docs/00_plan.md · stage docs docs/01_game.md · notes docs/notes/ · spec docs/SPEC.md · runs runs/
