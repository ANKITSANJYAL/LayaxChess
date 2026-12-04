# 03 Baselines + eval harness

## What we built and why
One harness, three ways to judge a policy, so that later stages (fine-tune, calibration, DAgger)
answer "did it get better?" with numbers that can be compared:
1. **Offline**: score the policy's probabilities on stored states with planner labels (cheap and
   exact, but it ignores how mistakes compound).
2. **Closed-loop**: the policy plays 50 unseen levels; one bad move ends the level.
3. **Real-time**: the same, but the world keeps moving while the policy thinks.
Every policy sees only the visible `Window` (rule 7). A test scrambles all rows past the view and
checks that no decision changes.

Entry point: `uv run python -m lanerunner.eval.run --config configs/eval/stage3.yaml` (the
`eval-run` skill wraps it). Code: `src/lanerunner/eval/{metrics,offline,closed_loop,realtime,policies,figures,run}.py`.

## Every metric in plain language
Gold label = the planner's soft label: equal probability on every best move (ties are common).
**Prediction** = the policy's most likely move. Exact ties are broken by a seeded coin, so a uniform policy picks at random.

| metric | meaning | good |
|---|---|---|
| opt-rate | share of states where the predicted move is one of the planner's best moves | ↑ |
| fatal-rate | share where the predicted move dies within H=10 rows although another move survives | ↓ |
| acc | chance the prediction equals the planner's move if the planner breaks ties at random (= gold prob. of the prediction). Lower than opt-rate whenever there are ties | ↑ |
| NLL | soft cross-entropy −Σ gold·log p: how surprised the model is by the label. Uniform = ln 5 = 1.61. It cannot go below the label's own entropy | ↓ |
| Brier | Σ (p − gold)²: squared distance between the two distributions (0 to 2) | ↓ |
| confidence | the top probability, max p | |
| ECE (15 bins) | group states by confidence; in each bin compare mean confidence with opt-rate; weighted average gap. 0 = "when it says 80 %, it is right 80 % of the time" | ↓ |
| ECE-acc | the same, but "correct" = gold prob. of the prediction (the `acc` event). With tied labels the opt-ECE calls a model that outputs exactly the label miscalibrated (conf 0.5, opt 1); ECE-acc gives it 0. Stage 5 must pick one as its target | ↓ |
| reliability diagram | that comparison drawn per bin; bars on the diagonal = calibrated | |
| selective @ τ | keep only states with confidence ≥ τ. **Coverage** = share kept, opt/fatal-rate on those. This is the basis for the Stage 5 "fall back below τ" switch | |
| closed-loop | distance (rows survived, max 300), coins, death rate over 50 levels | |
| death cause | the cell that killed the runner (low/high/wall/train) | |
| mistake tier | walk back from the death to the **last state that could still survive H rows**: that step was the real mistake. Its tier (danger / single_safe) and the rows between it and the death (lag) | |
| lost ticks | real-time ticks that ran with no new input (forced `stay`) while the policy was thinking | ↓ |

Views: `all` (unweighted; the headline), `weighted` (the train-time ×2 single_safe upweighting used as weight), per tier, and `unseen` (windows that never occur in train).

## Key decisions (and rejected alternatives)
- Opt-rate and ECE use "a best move" as the correct event, because labels have ties. Rejected: top-1 vs one hard label, which would penalise a correct tie choice.
- Deterministic baselines get smoothed one-hot probs (5 % spread), so their NLL is finite. Rejected: an NLL floor alone (that would make NLL measure the floor).
- Death analysis uses the mistake state, not the death state. The first run showed that **every** heuristic death happened in an `all_fatal` state, which says nothing.
- Laya outputs are renormalised: laya rounds each probability to 4 decimals (agent.py:1514).
- Real-time latency is measured wall-clock (per decision, batch 1). `latency_override_s` simulates a slow thinker.
- Heuristic = hand-written reflexes 2 rows deep (survive the next row, keep an escape, take the lane whose wall/train is farthest, grab coins, least effort). Rejected: dynamic programming over the window, which would *be* the planner (H = V).

## Numbers (`runs/20261204-154300_stage3_baselines/metrics.json`; clean hash b7dcde0, metrics identical to the earlier dirty-hash run)
Offline (test = in-distribution, 5,128 states; OOD 5,186):

| policy | split | opt | fatal | acc | NLL | Brier | ECE | ECE-acc | cov@0.9 | single_safe fatal |
|---|---|---|---|---|---|---|---|---|---|---|
| stay | test | 0.675 | 0.251 | 0.164 | 3.86 | 1.04 | 0.285 | 0.796 | 1.00 | 1.000 |
| random | test | 0.654 | 0.276 | 0.201 | 1.61 | 0.25 | 0.454 | 0.001 | 0.00 | 0.815 |
| heuristic | test | **0.921** | **0.009** | 0.389 | 2.83 | 0.61 | 0.039 | 0.571 | 1.00 | 0.036 |
| laya R1 (zero-shot) | test | 0.734 | 0.188 | 0.209 | 1.80 | 0.35 | 0.352 | 0.183 | 0.00 | 0.805 |
| laya R2 (zero-shot) | test | 0.668 | 0.259 | 0.163 | 1.74 | 0.31 | 0.311 | 0.195 | 0.00 | 0.996 |
| heuristic | OOD | 0.925 | 0.022 | 0.444 | 2.58 | 0.56 | 0.035 | 0.516 | 1.00 | 0.076 |
| laya R1 | OOD | 0.649 | 0.292 | 0.198 | 1.82 | 0.41 | 0.301 | 0.195 | 0.00 | 0.843 |
| laya R2 | OOD | 0.590 | 0.356 | 0.152 | 1.75 | 0.37 | 0.239 | 0.202 | 0.00 | 0.996 |

Closed-loop, 50 levels (seeds 500,000+ in-dist; 550,000+ OOD). Real-time in-dist was identical for every policy below (0 lost ticks):

| policy | in-dist distance | coins | death | OOD distance | top death cause | mistake tier | latency p50 |
|---|---|---|---|---|---|---|---|
| stay | 10.4 ± 3.8 | 1.0 | 1.00 | 8.3 ± 2.1 | high 21 | danger 34 | 0 ms |
| random | 11.2 ± 5.1 | 0.8 | 1.00 | 9.1 ± 2.1 | wall 17 | danger 29 | 0 ms |
| heuristic | **104.0 ± 87.5** | 10.8 | 0.94 | 63.7 ± 41.6 | train 32 | single_safe 36 | 0.01 ms |
| laya R1 | 14.2 ± 7.8 | 1.4 | 1.00 | 9.6 ± 3.4 | low 30 | danger 27 | 49 ms (MPS) |
| laya R2 | 10.4 ± 3.8 | 1.0 | 1.00 | 8.3 ± 2.1 | high 21 | danger 34 | 43 ms (MPS) |

Real-time sanity row (`heuristic_500ms`, same run): the heuristic at a simulated 0.5 s per
decision loses 1.92 ticks per decision and falls from 104.0 to **11.8 ± 5.7** rows. 38 of its 50 fatal mistakes were forced `stay` ticks.

What the numbers say (negative results included):
- **Zero-shot Laya is no better than trivial.** R2 plays exactly like always-stay (identical closed-loop numbers on every level). R1 never dies on a high barrier but has 30 low-barrier deaths: it ducks under everything. Its confidence never reaches 0.9.
  This matches the README's "base checkpoints near chance" warning.
- **Offline ≠ closed-loop.** The heuristic is 92 % optimal and <1 % fatal per state, yet dies on 47/50 levels: about 1 fatal move in 100 rows compounds over 300 rows. Its mistakes are mostly in `single_safe` states about 4 rows before the death, against trains (32/47): too short a look-ahead to escape a train corridor.
- The two ECEs disagree: the heuristic is well calibrated for "a best move" (0.04) but not for matching the tie-broken label (0.57), because it puts 96 % on one of several tied moves.
- So the bar for the fine-tune is closed-loop survival, not opt-rate. Also, the heuristic is a weak Stage 5 fallback.
- At 4–10 ticks/s a 45 ms model loses no ticks. Real time only bites above ~100 ms, for example a CPU run or an LLM.

## Reproduce
```
uv run python -m lanerunner.data.build --config configs/data/stage2.yaml   # dataset (deterministic)
uv run python -m lanerunner.eval.run --config configs/eval/stage3.yaml      # ~15 min on M-series MPS
```
Figures: `runs/<id>/figures/reliability_{test,ood}.png`.

## Tests added (13: 11 fast incl. 3 parametrised, 2 slow)
Metrics on hand-computed cases (perfect, uniform, fatal, weights) · seeded uniform tie-break · rule 7
for each baseline (scrambled hidden future → same decision) · heuristic reflexes · turn-based play =
`episode.play` · real-time: 0.6 s latency loses 2 ticks and hits a wall that a fast policy dodges ·
closed-loop determinism + death-breakdown counts · (slow) Laya outputs are distributions and act = argmax.
(slow) our token counter == `laya.common.build_sequence` (also checked by hand on 600 OOD sequences, max 252).
Rule 7 for the Laya inputs is tests/test_obs.py:39 (R1/R2 unchanged when the hidden future is scrambled).

## Known gaps
- The eval run has a dirty git hash (eval code not yet committed). Re-run after the commit.
- The option-order permutation check (plan risk 5) is not done yet. It matters for the fine-tune, so it is planned for Stage 4/5.
- Laya's public outputs are rounded to 1e-4. Stage 5 temperature fitting should use raw logits.
- Paid LLM baseline skipped (user decision); `latency_override_s` / a new `kind` is the hook.
- No planner "ceiling" row in closed-loop (Stage 1 measured it: the H-step planner never dies when a safe move exists).
- Reviewer (low, fixed): lost ticks cut short by death are no longer counted; Laya act breaks ties with a seeded RNG; a missing `seen_in_train` now raises.
- Latency is measured at batch 1 on MPS only. CPU/GPU latency comes in Stage 6.

## Check answers
1. *Heuristic: 92 % opt-rate offline, yet 47/50 deaths. How?* Offline scores each state independently,
   on states from ε-planner play. In closed loop a 300-row level needs ~300 good moves in a row, and the policy
   visits its own states: a 1 % per-row fatal rate gives about 0.99^300 ≈ 5 % survival. The mistake analysis shows that
   short look-ahead traps it in train corridors about 4 rows before the death.
2. *Why would a 45 ms model lose no ticks while the 0.5 s heuristic collapses?* One tick lasts 1/rate = 100–250 ms.
   Lost ticks = boundaries passed before the answer is ready: 0 at 45 ms, about 2 at 0.5 s. Those ticks play `stay`, and the stale
   action lands too late (38/50 fatal mistakes were forced stays).
3. *A model outputs exactly the planner label [0, .5, 0, 0, .5]. Opt-ECE = 0.25 for it; ECE-acc = 0. Which is
   right?* Both are consistent with their own event: it is always "a best move" (opt 1) at 0.5 confidence, and it matches the
   tie-broken label 50 % of the time. For a fallback switch ("is this move safe?") the opt event matters; for
   NLL-style calibration (temperature fit) ECE-acc matches the loss. Stage 5 must say which one it targets.
