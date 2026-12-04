# 01 Game + planner

## What we built and why
LaneRunner is a headless 3-lane runner. Each tick the world scrolls one row toward the runner,
and the runner picks one of 5 actions: left, right, jump, duck, stay.
Later stages train Laya to imitate a **teacher**. The teacher is an exact planner that sees the
level's hidden future and outputs a **soft label**: a probability spread evenly over all equally
good actions. Teaching from soft labels instead of one "right answer" is a form of
*knowledge distillation*: the model learns *which moves are equivalent*, not an arbitrary tie-break.
For distillation to work, the teacher must be (a) exact, (b) deterministic and (c) fair, meaning it
uses only information the student could also see. This stage delivers all three.

## Rules (pinned here and in tests/test_game.py)
| rule | value |
|---|---|
| tick order | apply action → scroll 1 row → collide on the new row |
| left/right | instant; no-op at the edge; allowed while airborne or ducking |
| jump / duck | airborne / low for `jump_ticks` = `duck_ticks` = 2 rows; start only from running (otherwise acts like stay; no double jump) |
| death | `low` unless airborne; `high` unless ducking (jumping into it is fatal); `wall`/`train` in every mode |
| coins | +1 on entering the cell |
| speed | tick rate 4 → 10 ticks/s (+1 per 100 rows); logic stays 1 row/tick |
| view / horizon | V = 10 rows ahead; planner H = 10 |
| level | 300 playable rows; the first 6 are empty; rows past the end count as empty |
| real-time | lost ticks = #{k ≥ 1 : T_k < L}, integrated over the speed schedule. A decision exactly on the deadline is in time. Lost ticks play `stay` (an ongoing jump/duck continues; a lane move is not repeated) |
All numbers live in configs/game/default.yaml (no defaults in code; unknown or missing keys raise).

## Key ideas
- **One physics function.** The engine, the generator and the planner all call `next_pose`
  (engine.py), so they cannot disagree about the rules.
- **Pose space is tiny:** 3 lanes × (run, mid-jump, mid-duck) = 9 poses between ticks
  (15 including the jump/duck start states that `apply_action` creates). So the planner is an exact
  **backward dynamic program**: it starts at the last look-ahead row, computes the best value of
  every pose, and steps back one row at a time. That is 0.16 ms per label, with no search heuristics.
- **Value = (ticks survived, coins).** Python tuples compare lexicographically, so survival always
  beats coins. The label is uniform over the tied best actions.
- **fatal[a]** = action a survives fewer than H rows *although* another action survives H. In a doomed
  state (every action dies) all flags are False.
- **Generator guarantee by construction.** The generator tracks the **reachable set** (every pose that can
  still be alive at the current row). A segment that would empty that set is resampled. The fallback is an
  empty row, which every pose survives. Non-empty at every row ⇒ a surviving path exists.

## A negative result that changed the design
The first generator guaranteed solvability, but the **H = 10 labeller died on 2/20 levels**.
Cause: *long traps*. In seed 12, the runner had to be in lane 1 at row 189 to clear row 190,
and that position was decided before row 180, beyond what the labeller can see.
A model with a 10-row view could not see such a trap either, so it is unfair as well as bad for labels.
**Fix (`has_long_trap`, levels.py):** every reachable doomed pose must die within H−2 rows. The
H-step planner then scores any doomed move below every safe move, so it can never walk into a trap.
The check runs per segment over the last H+1 rows. That is enough because pinned doom can't be
undone by later rows, and any longer trap passes through a pose of depth exactly H−1 inside that window.
Cost: level generation takes ~25 ms instead of ~3 ms.

## Numbers (run `runs/20261204-142957_stage1_check/metrics.json`, 1,000 seeds × 300 rows)
| metric | value |
|---|---|
| full-level oracle survival | 1.000 |
| H = 10 labeller survival (closed loop) | 1.000 |
| states (labeller path) | 300,000 |
| danger-state rate (≥ 1 fatal action) | 0.637 |
| single-best-action rate | 0.255 (75 % of labels are ties) |
| label gap H vs full level (best sets differ) | 0.0001 (coins only) |
| survival gap (an H-best action is not survival-optimal on the full level) | 0.000 |
| coins/level: H labeller vs oracle | 48.50 vs 48.51 |
| planner time per label | 0.16 ms |
The 63.7 % danger rate is measured on the *planner's own path*, which is dense with obstacles. Stage 2
must report it on ε-random play too. The 75 % tie rate is why soft labels matter: a hard argmax label
would teach noise.
GIF: `runs/20261204-142957_stage1_check/planner_seed7.gif` (+ `replay_seed7.json`).

## Rejected alternatives
- Search (BFS/MCTS) planner: unnecessary; exact DP over 15 poses is faster and provably optimal.
- Doomed-free levels (every reachable pose can survive): too easy, since only 1-step look-ahead would be needed.
- Longer horizon than the view: the labels would depend on rows the model can't see (the frogger lesson).
- numpy grid: plain tuples are hashable, deterministic and fast enough.

## Tests (23: 21 fast in ~4 s, 2 slow in 14 s)
- Every rule above.
- Determinism (levels and episodes) by seed.
- DP values equal to **brute force over all 5⁴ action sequences** using `engine.step` (an independent path).
- Labels: uniform over ties, never fatal when a safe move exists. On ε-random states, every
  H-best action is also non-fatal for the full-level oracle (added after review).
- The trap detector flags a 12-row hand-built trap and accepts a short one.
- Changing rows beyond the view leaves the H = V label unchanged.
- Real-time rule (flat speed and ramping speed).
- Frame/GIF size.
- Slow: oracle and labeller survive all 1,000 seeds.

## Reproduce
```
uv sync -q --extra dev
uv run pytest -q                                   # all 23 tests
uv run python -m lanerunner.planner.check --config configs/game/stage1_check.yaml
```

## Known gaps
- The cited run was made on uncommitted code (`git_hash` = Stage 0 commit + `-dirty`) and stores
  only the rules path. `check.py` now snapshots the resolved rules into config.yaml. **Re-run it
  after the Stage 1 commit** and update the run id above.
- `Policy.decide(level, state)` gives every policy the full hidden level. Stage 2 must route model
  policies through a visible-window observation and test that (rule 7).
- R1/R2 observations and the rule-7 leakage test for model inputs: Stage 2.
- MP4 output and the static HTML replay page: Stage 6 (the replay JSON already exists).
- OOD generator knobs (held-out obstacle combinations): Stage 2.
- The generator's fallback rate (how often the trap ban forces an empty row) is not measured yet.
  It may make levels sparser than `gap_prob` suggests.

## Check answers
1. *Why must H not exceed V?* If the label depended on a row outside the view, two states that look
   identical to the model could carry different labels. The model would then learn noise, and its
   calibration would suffer. The trap ban is the same idea applied to the generator.
2. *What would break with hard argmax labels?* In 75 % of states several actions are equally optimal.
   An argmax picks one arbitrarily (by action order or RNG). The model would then learn a fake
   preference and become over- or under-confident, and NLL/ECE would penalise correct ties.
3. *What does survival_gap = 0 with label_gap = 0.0001 mean?* The 10-row labeller is never wrong about
   *staying alive* compared with an oracle that sees the whole level. It differs only in 0.01 % of
   states, and only in coin choices beyond the horizon.
