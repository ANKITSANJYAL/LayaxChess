# Data card: LaneRunner Stage-1 dataset (planner-labelled states)

Run: `runs/20261204-144555_stage2_data` (config `configs/data/stage2.yaml`; files in `data/`).
Synthetic data we generated ourselves. No personal data. Licence: same as the repo.

## What one example is
- **Input**: the runner's visible window, the next V = 10 rows × 3 lanes, plus lane, mode
  (run/air/duck), rows left in that mode, and speed (rows/s). It is rendered as either
  - **R1**: a text grid, farthest row first, or
  - **R2**: runner-centred words: hazards per lane, relative to the runner (e.g. `"1 lane left": "+2 wall, +4 coin"`).
- **Question**: one fixed 5-option `choice` (left, right, jump, duck, stay). The canonical order is the
  inference order. The train JSONL shuffles the order per row, and gold moves with each option.
- **Label (soft)**: the exact H = 10 planner's value per action, (rows survived, coins). The probability
  is spread evenly over the tied best actions. Also stored: `fatal[a]` (a dies within 10 rows although
  another action survives) and the danger tier.
- Files: `{split}.records.jsonl` (raw: window, probs, fatal, values, tier, provenance) and
  `{split}.{r1,r2}.jsonl` (laya `{id, state, questions, gold}` rows).

## How it was made
1. Levels from the seeded generator. Each split has its own seed range; the ranges are disjoint, and a test checks this.
2. On each level the planner plays with **ε = 0.2 random moves**. Random moves create recovery and doomed states.
3. After a death the runner **respawns** on the same row, in a pose the full-level oracle proves can finish.
4. Every visited state is labelled, and 10 % of them are stored (about 30 per level, from many levels).

| split | level seeds | levels | states | game |
|---|---|---|---|---|
| train | 0–1,699 | 1,700 | 50,750 (58,316 rows after oversampling) | in-distribution |
| val | 100,000–100,139 | 140 | 4,274 | in-distribution |
| test | 200,000–200,169 | 170 | 5,128 | in-distribution |
| OOD | 300,000–300,169 | 170 | 5,186 | faster, denser, held-out combo |
Reserved for later stages: DAgger 400,000+, closed-loop eval 500,000+.

**In-distribution** = default rules, except that barriers beside a train are only `high`.
**OOD** = speed 8–14 rows/s (train 4–7), fewer gaps between obstacles, and the held-out
combination **low barrier beside a train** (0 rows in train/val/test, 38.5 rows per OOD level).
Speed changes no label: the game logic is 1 row per tick. Speed reaches the model only as an
input number, and it matters in real-time mode (Stage 3).

## Composition (share of all visited states; stored states match within 0.011)
| tier | meaning | train | val | test | OOD |
|---|---|---|---|---|---|
| safe | no action is fatal | 0.364 | 0.364 | 0.363 | 0.220 |
| danger | ≥ 2 safe actions, ≥ 1 fatal | 0.478 | 0.479 | 0.478 | 0.534 |
| single_safe | exactly one safe action | 0.151 | 0.148 | 0.149 | 0.233 |
| all_fatal | doomed: every action dies within 10 rows | 0.008 | 0.009 | 0.009 | 0.013 |
| **danger rate** (≥ 1 fatal action) | | **0.628** | 0.627 | 0.628 | 0.767 |
- Other train shares:
  - Modes: run 0.70, air 0.14, duck 0.17.
  - Number of tied best actions: 1 → 0.25, 2 → 0.08, 3 → 0.08, 4 → 0.33, 5 → 0.27.
  - 20 % of states come right after a random move, and 5.4 % right after a respawn.
- ε-play dies 5.4 times per 100 rows (OOD: 7.2).
- **Rarest situation**: "stay is the only safe action" appears **9 times in 50,750** train states (0.02 %).
  For comparison, the only safe action is left 2,118 times, right 2,117, jump 1,090 and duck 2,232.
  This is our analogue of frogger's 0.1 % killer. Watch it in the Stage 3/5 death breakdown.

## Upweighting
- Only `single_safe` is upweighted: 2 copies (cap 5), train split only. It goes from 15 % to 26 % of training rows.
- `all_fatal` keeps its natural 0.8 %. Its label (the actions that survive longest) is valid, but such
  states are rare and cannot be saved.
- Dangerous states are *not* rare here (63 %), unlike frogger. So a large upweight would mainly shift
  the model's prior and hurt calibration. Temperature is fitted on the **unweighted** val split.
- Report metrics both weighted and unweighted.

## Quality checks
| check | value |
|---|---|
| label gap: H = 10 best set ≠ full-level best set (visited states) | 0.0001 (train), 0.0004 (OOD) |
| survival gap: an H-best action is fatal for the full-level oracle | 0.000 in all splits |
| generator fallback rate (trap ban forced an empty row) | 0.000; 0.4 % of segment draws are resampled |
| max tokens per sequence, R1 / R2 (cap 300) | 240 / 264; median 233 / 209 |
| model inputs read only rows tick+1..tick+V | tested (tests/test_obs.py) |
| train windows that are unique | 0.998 |
| val / test / OOD windows also present in train | 0.003 / 0.002 / 0.000 (flag `seen_in_train` per record) |
| frogger-parity slice | 400 seeded val ids, `data/val_parity_ids.json` |

## Known limitations
- Labels prefer coins only after survival, and only within 10 rows. The model is never taught long-term coin routes.
- A respawn pose may not be reachable from the start by real play (5 % of states come right after a respawn).
- One fixed question wording. Paraphrases are untested.
- Token counts come from our re-implementation of laya's layout (`obs/tokens.py`), not from laya itself.
  Stage 4 must confirm them with `laya`'s `build_sequence`.
