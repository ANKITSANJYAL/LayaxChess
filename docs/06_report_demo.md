# Stage 6: benchmark report + demo

## What we built and why
Stages 1–5 trained and calibrated the model. Stage 6 asks the questions a user would ask before deploying it:
1. **Is the failure about information or about learning?** We added a `planner` *window policy*: the exact
   planner restricted to the same 10 visible rows the model sees. If it never crashes, the information is
   there and the model's crashes are learning errors.
2. **Does thinking time matter?** In a *real-time race*, the world keeps ticking while a policy thinks. A tick
   that passes before the decision is ready runs as "stay" (a *stale tick*). We ran the real model on MPS and CPU,
   then *simulated* slower models by replaying the same model with a fixed delay (150 ms – 1 s) to locate the cliff.
3. **What does a decision cost?** A *latency bench* measures p50/p95 per decision (p50 = median; p95 = the value
   95 % of decisions finish under) at batch 1 (live play) and batch 32 (bulk labelling), and converts GPU
   throughput to $ per 1M decisions.
4. **What do the errors look like?** `worst_errors` ranks the most confident wrong moves on test/OOD and draws them.
5. **Show it.** A 3D chase-camera GIF/WebP teaser and a canvas replay page (`replay.html`) that plays full levels
   for zero-shot vs fine-tuned, plus REPORT.md, README and a GitHub Pages project page.

## Key decisions (alternatives rejected)
- Planner with a window, not with the full level: a full-level planner would see the hidden future (rule 7) and prove nothing about the model's inputs.
- Simulated latency instead of an LLM baseline: an LLM is a paid API (skipped in Stage 3); the delay sweep gives the same answer for free.
- Cost on a 4090 Secure pod (~$0.25), not an estimate: measured numbers beat spec-sheet arithmetic.
- Report three inference modes (stock / `compile=True` / `fast=True`): they win on different axes (bulk vs live).
- Demo GIF = 100-tick teaser; full levels live in the replay page (the full GIF was 17.8 MB).
- Demo seed = the level closest to the fine-tuned median distance, so the clip shows a typical run, not the best one.

## Numbers
Race, `runs/20261205-092453_stage6_race/metrics.json` (50 levels each, 300 rows max):

| policy | think p50 | in-dist distance | crash | OOD distance |
|---|---|---|---|---|
| planner, 10-row window | 0.14 ms | **300.0** | **0.00** | **300.0** (crash 0.00) |
| fine-tuned Laya, MPS | 44 ms | 203.4 ± 93.3 | 0.70 | 94.3 ± 63.9 |
| fine-tuned Laya, CPU | 103 ms | 192.9 ± 90.4 | 0.78 | 31.2 ± 19.1 |
| fine-tuned, simulated 150 ms | — | 193.5 ± 83.5 | 1.00 | 9.7 ± 4.0 |
| fine-tuned, simulated 300 ms | — | 11.9 ± 6.0 | 1.00 | 8.2 ± 1.8 |
| heuristic | 0.01 ms | 104.0 ± 87.5 | 0.94 | 63.7 ± 41.6 |
| zero-shot Laya, MPS | 43 ms | 10.4 ± 3.8 | 1.00 | 8.3 ± 2.1 |

Latency/cost, `runs/20261205-040354_latency_gpu` (RTX 4090, $0.89/h) and `runs/20261205-092303_latency_local`:

| device / mode | p50 | batch 1 /s | batch 32 /s | $ per 1M (b1 / b32) |
|---|---|---|---|---|
| 4090 stock | 30.6 ms | 31 | 384 | 7.88 / 0.64 |
| 4090 `compile=True` | 9.8 ms | 101 | 486 | 2.46 / **0.51** |
| 4090 `fast=True` | **6.0 ms** | 167 | 431 | **1.48** / 0.57 |
| Apple MPS | 43.6 ms | 23 | 31 | own machine |
| planner (CPU) | 0.12 ms | 7,811 | — | ≈ 0 |

Worst errors, `runs/20261205-100458_worst_errors`: test 22 errors / 5,128 states (12 fatal, 1 with confidence ≥ 0.9);
OOD 70 / 5,186 (43 fatal, 5 with confidence ≥ 0.9). They are mostly short-horizon traps: a lane change into a lane that closes 3–5 rows later.

Demo, `runs/20261205-190530_demo` (seed 500009): zero-shot crashes at row 7; fine-tuned reaches 230 (wall crash), the same on MPS and CPU.

**Negative / sobering results.**
- The model is beaten on every axis by a 0.14 ms window planner. On this toy game, search wins.
- The CPU model loses ticks on OOD (fast tick periods 71–125 ms): 30 of its 50 fatal mistakes were on stale ticks.
- The cliff sits at one tick period: at ≥ 300 ms per decision the model is no better than always-stay.
- First CPU latency run (20261205-010525) looked contended at p95. We re-ran it (092303). The first race was stopped partway and fully re-run.

## How to reproduce
```bash
uv run python -m lanerunner.eval.run --config configs/eval/stage6_race.yaml        # ~50 min on MPS
uv run python -m lanerunner.eval.latency --config configs/eval/latency_local.yaml
uv run python -m lanerunner.eval.latency --config configs/eval/latency_gpu.yaml    # on a CUDA pod
uv run python -m lanerunner.eval.worst --config configs/eval/worst_errors.yaml
uv run python -m lanerunner.eval.report_figs --config configs/eval/report_figs.yaml
uv run python -m lanerunner.render.demo --config configs/render/demo.yaml
```

## Known gaps
- No LLM baseline (paid); approximated by simulated latency only.
- Latency comes from one machine per device class and one pod session; CPU depends on thread count (10).
- OOD remains unsolved (crash in every level); wall deaths are not yet analysed.
- System 1 + cheap look-ahead verifier hybrid proposed in REPORT §8 but not tested.
- One seed per training arm (inherited from Stages 4–5).
- Reviewer (low): a stale tick applies STAY, but SPEC §3 says "keeps last action". Every race and demo number uses STAY; this deviation is not yet in REPORT §3.
- Reviewer (low): `worst.py` uses argmax (first maximum), but `LayaPolicy.act` breaks ties at random, so tied states can be miscounted. No tie test.
- Reviewer (low): there is no untimed warm-up before the race. The first decision (~337 ms) loses one tick (lost/decision 0.0002–0.0019; REPORT shows 0).
- Reviewer (low): "thinking time costs nothing on GPU" is inferred from MPS. The 4090 never played the race.
- Reviewer (low): REPORT summary "70 %" crash = race; the turn-based figure is 0.68. The GIF replays at a fixed 6 ticks/s, not in real time.

## Check answers
1. *Why does the window planner finishing every level matter?* It sees exactly the model's inputs (10 rows)
   and never crashes, so the information needed is present. The model's crashes are therefore learning/generalisation
   errors, not an input-design problem. More data or training could fix them; a bigger window would not.
2. *Why does CPU (103 ms) hurt OOD but not in-distribution?* In-distribution ticks last 143–250 ms, so the
   decision is ready in time. OOD ticks last 71–125 ms, so once the game speeds up a decision misses its tick
   and the runner "stays" on stale input. 30 of 50 fatal mistakes happened on stale ticks. The cliff is one tick period.
3. *What does "$0.51 per 1M decisions" mean and when is it the wrong number?* It is the 4090 hourly price divided by
   batch-32 throughput with `compile=True`. That fits offline labelling. Live play runs at batch 1, where the cost is
   $1.48–7.88 per 1M, and `compile` also needs a 131 s warm-up. Quoting $0.51 for a real-time agent would understate the cost by 3–15×.
