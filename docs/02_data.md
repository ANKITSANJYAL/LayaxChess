# 02 Data

## What we built and why
Stage 4 fine-tunes Laya by **imitation learning**: the model copies a teacher (our exact planner).
Imitation has a known weakness, **distribution shift**. A student trained only on the teacher's
perfect path never sees the messy states its own mistakes lead to, so it doesn't know how to recover.
The standard first fix is to inject noise while collecting data. Our teacher plays, but 20 % of
moves are random (**ε-greedy rollouts**, ε = 0.2). Every visited state is then labelled with what
the teacher *would* do there. Stage 5 adds the stronger fix, **DAgger**: relabel the states that
the model itself visits.

The model never reads the game directly. `obs/window.py:observe` is the only function that reads a
Level for a model. It copies the 10 visible rows plus the runner's pose. R1/R2 text and the
`WindowPolicy` adapter take only that `Window`. So rule 7 ("only the planner sees the future")
holds by construction, and tests check it.

| module | role |
|---|---|
| `obs/window.py` | `Window`, `observe`, `WindowPolicy` (model policies get a Window, never a Level) |
| `obs/encode.py` | R1 grid text, R2 runner-centred words, the fixed 5-option question |
| `obs/tokens.py` | token count with laya's layout (via `tokenizers` and the vendored laya tokenizer) |
| `data/rollout.py` | ε-play, respawn, labels, danger tiers, oracle label/survival gap |
| `data/items.py` | record → laya `{id, state, questions, gold}` row; option shuffle |
| `data/build.py` | splits, oversampling, token cap, metrics; writes `runs/<id>/data/` |
| `game/levels.py`, `rules.py` | new knob `train_side_cells`; YAML overrides; fallback counters |

## Key decisions (and rejected alternatives)
- **Respawn instead of ending the level on death.** With ε = 0.2 the runner dies about every 19
  rows, so ending the level would bias the data toward the slow start. The runner respawns on the
  death row, in a pose the full-level oracle proves can finish. Rejected: restarting the level.
- **Store 10 % of visited states** (about 30 per level, 1,700 train levels). Rejected: whole
  levels, where neighbouring states are near-duplicates.
- **Splits by level seed** in disjoint ranges of 100k (train/val/test/OOD, plus reserved DAgger and
  closed-loop eval). Rejected: a random split over states, which leaks a level's states into test.
- **The OOD held-out combo is a generator knob, not a filter.** In-distribution levels may put only
  `high` barriers beside trains; OOD allows `low` as well. The default game is unchanged (a test pins its
  fingerprint). In-distribution levels differ from default levels with the same seed, because the RNG consumes a different number of bits. Rejected: dropping rows after generation, which would break
  the solvability guarantee.
- **Option shuffling in our item builder.** Gold is keyed by name, so its mass moves with the option.
  Val/test/OOD keep the canonical order used at inference.
- **Oversample `single_safe` ×2, not ×3.** It is 15 % of states, not rare, so ×3 (35 %) would mainly
  distort the prior. Rejected: per-action weights for the 9 "only stay is safe" states, since 9 unique
  states copied many times would just be memorised.
- **R2 wording shortened** ("low", "high" + legend) so that even an impossible all-hazard window fits
  under the 300-token cap (tested).

## Numbers (`runs/20261204-145413_stage2_data/metrics.json`; details in docs/data_card.md)
| split | levels | states | danger rate | single_safe | all_fatal | deaths / 100 rows |
|---|---|---|---|---|---|---|
| train | 1,700 | 50,750 (58,316 rows weighted) | 0.628 | 0.151 | 0.008 | 5.35 |
| val | 140 | 4,274 | 0.627 | 0.148 | 0.009 | 5.24 |
| test | 170 | 5,128 | 0.628 | 0.149 | 0.009 | 5.29 |
| OOD | 170 | 5,186 | 0.767 | 0.233 | 0.013 | 7.15 |
| check | value |
|---|---|
| danger rate, planner path (Stage 1) vs ε-play | 0.637 vs 0.628 |
| survival gap (H = 10 vs full level), all splits | 0.000 |
| label gap | 0.0001–0.0004 |
| generator fallback rate (open Stage 1 question) | **0.000**: the trap ban never thins a level |
| max tokens R1 / R2 (cap 300) | 240 / 264 |
| rarest case: only `stay` is safe | 9 / 50,750 train states |
| train windows that are unique | 0.998 |
| val / test / OOD windows also present in train | 0.003 / 0.002 / 0.000 |
| frogger-parity slice | 400 val ids in `data/val_parity_ids.json` |
| build time (8 workers, 2,180 levels) | under 1 min |
- Negative/neutral results:
  - The danger rate under ε-play (0.628, in-distribution game) is close to the planner path's (0.637, default game).
    Both the policy and the game differ, so this is no causal claim.
  - Re-run on the committed code (4ee2d36, clean hash) as `runs/20261204-145413_stage2_data`: byte-identical JSONL and metrics to the earlier dirty-hash run (deterministic).

## Reproduce
```
uv sync -q --extra dev
uv run pytest -q                                              # 37 tests
uv run python -m lanerunner.data.build --config configs/data/stage2.yaml
```
The vendored tokenizer (`vendor/laya-hf/tokenizer/tokenizer.json`) is needed for the build and the token test.

## Tests added (14, all fast)
- Rule 7:
  - R1/R2 are unchanged when rows beyond tick+V are scrambled.
  - Changing row tick+V does change them (a sensitivity check).
  - `WindowPolicy` hands over only Window objects.
- R1 and R2 tell apart every (lane, mode, timer) pose, including timer 1 vs 2.
- The worst-case window is ≤ 300 tokens.
- Seed ranges are disjoint, and an overlap raises.
- The held-out combo is absent from in-distribution levels and present in OOD.
- Option shuffle: gold follows the key; slot 0 is evenly used; canonical order without an RNG.
- Rollout:
  - It is deterministic.
  - The label never puts mass on a fatal action.
  - The tier definitions hold.
  - A respawn is never doomed.
- The default level fingerprint is pinned; generator stats don't change levels; an unknown override raises.

## Known gaps
- Token counts are our re-implementation of laya's layout; confirm with laya's `build_sequence` in Stage 4.
- Re-run the build on the committed code for a clean git hash.
- The token-budget test skips when vendor/ (gitignored) is missing. The build itself also enforces the cap on real data.
- Exact train/test window overlap is measured (0.2 %) but not removed. Stage 3 can also report on unseen windows only.
- Respawn poses may be unreachable from the start (5 % of states).
- Policies other than the planner don't exist yet (Stage 3). `WindowPolicy` is the required entry point.
- Only one held-out combination, and one question wording.

## Check answers
1. *Why split by level seed, not by random state?* States from one level share obstacles and are
   near-duplicates of each other. A random split would put neighbours of training states into test,
   so test scores would measure memory, not generalisation. Seed ranges keep whole levels apart. We
   also measured exact window overlap: 0.2 % of test.
2. *Why only ×2 for `single_safe`?* At 15 % those states are not rare. Oversampling changes the
   frequencies the model learns, so a big factor would make it expect danger too often. Its
   probabilities would then be miscalibrated. ×2 gives more practice where one mistake kills, but
   keeps the prior close, and the temperature is fitted on unweighted val.
3. *Why can't oversampling fix "only stay is safe" (9 states)?* Copying 9 unique states teaches
   those 9 boards, not the pattern. The fix is more *distinct* examples: targeted generation or DAgger
   on the model's own visits. The Stage 3/5 death breakdown by situation will show whether it matters.
