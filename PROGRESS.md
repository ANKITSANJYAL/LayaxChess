# PROGRESS (hand-off between sessions; ≤40 lines; overwrite this file, don't append to it)
Stage: 0 (Recon & plan), DONE. Next: Stage 1 (Game + planner)
Updated: 2026-12-04

## Done
- Stage A: Claude Code scaffolding (CLAUDE.md, .claude/{settings,hooks,agents,skills}), pyright-lsp plugin (project scope)
- Stage 0: 6 cited notes in docs/notes/; docs/00_plan.md (approved and reviewed); docs/00_recon.md (teaching write-up)

## Next (Stage 1: Game + planner)
1. Add `[build-system]` (hatchling) + src/lanerunner layout to pyproject (reviewer finding)
2. game/{rules,engine,levels}, planner/search (value = (ticks survived, coins); fatal[a]), render (GIF)
3. Tests:
   - every level solvable;
   - the H=10 labeller survives on 1,000 seeds;
   - the planner is never fatal when a safe move exists;
   - determinism by seed;
   - real-time tick rule.
4. docs/01_game.md pins the timing rules (see 00_plan.md "Game rules")

## Open questions
- Does our fine-tuned checkpoint load with `laya.load` and pass `noulxp check`? (Stage 4 spike, first item)
- Real GPU throughput (measure at Stage 4); frogger ε / batch size / RLCD weights (unknown)
- systemone manifest `evaluation` schema; whether the registry accepts runtime.standard noulxp/0.1
- Paid LLM baseline: ask the user in Stage 3

## Key numbers
- Plan estimate: 3.2 GPU-h, ≈ $2.9 (Secure 4090) / $1.1 (Community); ×1.5 contingency ≈ $4.3
- Targets from frogger: optimal 0.938, fatal 0.002; zero-shot Laya expected near chance

## Budget ledger (RunPod: $15 cap, $6 target)
spent: $0.00

## Pointers
plan docs/00_plan.md · notes docs/notes/ · spec docs/SPEC.md · runs runs/ · vendor repos vendor/ (gitignored)
