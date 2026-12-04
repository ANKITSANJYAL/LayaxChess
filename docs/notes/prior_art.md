# Prior art: laya-playground and laya-mlx (Snake)

## Sources
- https://github.com/wdobry/laya-playground, vendor/laya-playground, commit 5a825ba0472a460830bc937907d43262a87410f8, MIT.
- https://github.com/mizorewww/laya-mlx, vendor/laya-mlx, commit b2756cdf34e12b4c6c2bfeb74c2216bc947a43cf, Apache-2.0.
- Read 2026-12-04. Frogger: see docs/notes/laya_frogger.md.

## TL;DR
- Neither repo fine-tunes Laya. Both run the base checkpoint zero-shot and move reasoning into code or words.
- laya-playground has a 3-lane "Lane Runner". Laya is asked "Which lane is empty?" (a perception question) and code maps
  the answer to steering (static/demos/runner.js:47-61).
- Its recorder runs the game headlessly; the simulation advances by the measured model latency before the action
  applies. This is our SPEC real-time mode (tools/record_run.mjs:41-49).
- Replay JSON: compact `decisions: [[obs_step, apply_step, [probs], latency_ms], ...]` plus seed/params/summary. A
  verifier replays it deterministically (tools/verify_replay.mjs).
- laya-mlx Snake: a planner writes per-option descriptions ("Safe. Best route to food."). A shield executes the
  highest-probability *safe* move and counts interventions (laya_mlx/snake/policy.py:136-205).
- Snake recording: JSONL of `metadata` + `frame` events (game state, full decision, stats). A PIL renderer turns them
  into MP4/GIF (laya_mlx/snake/replay.py:17-35).
- Integration-skill lessons: ask perception questions, put numbers into words, describe each option (SKILL.md:77-97).

## laya-playground: encoding game state
- Runner state is a sentence per lane: `The ${l} lane is ${blocked ? 'blocked by a barrier' : 'empty'}.`;
  question `{lane: {type: 'choice', instructions: 'Which lane is empty?', criteria: ['left','middle','right']}}`
  (runner.js:47-52). Only the next row is shown.
- Policy: stay if P(current lane empty) ≥ `stay` (default 0.25), else step one lane toward the argmax (runner.js:55-61, 107).
- Game: rows have 1 or 2 blocked lanes (p=0.45 for 2); speed rises from 19 to a cap of 31 (runner.js:18-29).
  No jump/duck, so it is much simpler than our spec.
- SKILL.md:80-83: "Which way must the bird move?" came out inverted on every checkpoint ("up" pulled toward "above").
  SKILL.md:84-86: raw numbers fail ("altitude 20 vs 60"), so compute comparisons in code. SKILL.md:97: "blocked by a barrier"
  separated lanes far better than "blocked by a train".
- Limits: English checkpoint 512 tokens total; options truncated to 48 tokens each, 192-token budget across options
  (SKILL.md:89-94). Temperatures `agent.temperature = [choice, score, noul]` plus `temperature_by_options`; refit by
  minimising NLL of renormalised `p ** (1/T)` (SKILL.md:154-160).
- Latency on M1 Max, one question: ~34 ms GPU, 139 ms CPU (English) (SKILL.md:183-185). The runner recording's median
  was 26.2 ms, 29.9 decisions/s.

## laya-playground: replay format (tools/record_run.mjs:52-58; static/sim.js)
- File `static/data/run-<demo>.json`:
      { demo, checkpoint, seed, steps, params, recorded (YYYY-MM-DD), machine, laya (version),
        summary: {score, best, crashes, decisions, per_second, median_ms},
        decisions: [[s0, s1, [p_opt1..p_optK], latency_ms], ...] }
- Example (run-runner.json): seed 20260920, steps 7200, params {"stay":0.25}, laya "0.3.4",
  summary {score:113, crashes:0, decisions:1792, per_second:29.9, median_ms:26.2}; first decision
  `[0,4,[0.883,0.079,0.038],26.7]`.
- s0 = step observed, s1 = step the action applied (s0 + ceil(latency/STEP)). STEP = 1/120 s; MAX_RATE 40/s gives
  MIN_GAP between observations (sim.js:4-6). Probabilities are rounded to 3 dp *before* acting, so replay is bit-exact
  (record_run.mjs:46-47).
- No states are stored. Replay re-simulates from the seed and reapplies the probabilities; verify_replay.mjs checks that
  score/best/crashes match. `answersFrom(obs, probs)` rebuilds the answers object (sim.js:9-14).

## laya-mlx Snake: encoding and safety layer
- Laya receives planner features, not the board. Compact prompt: state "Safe route: yes|no. Food reachable through
  empty cells: yes|no."; `move` choice over UP/DOWN/LEFT/RIGHT with descriptions "Blocked. Collision." / "Unsafe. Traps
  the snake." / "Safe. Eat food now. Best." / "Safe. Best route to food." / "Safe. Slower route."; plus two `noul`
  questions (risk, food), all in one `predict` call (policy.py:154-192).
- Shield (policy.py:199-205): `proposed = argmax(probs)`; if guarded and proposed is not in `safe`,
  `executed = max(allowed, key=probs)`; `intervened = proposed != executed`. Raw probabilities are kept for display.
  It raises if no safe action exists (policy.py:132-133). Safety comes from a Hamiltonian-cycle planner, so the board needs
  an even dimension (SNAKE_DEMO.md:53, 97).
- Results: 8,160 moves, 0 deaths, 4 interventions; uncapped 63.61 moves/s; inference p50/p95/p99
  10.08/31.68/33.61 ms on M3 Max FP16 (SNAKE_BENCHMARKS.md:3-18). Unshielded control (3 seeds × 600 moves) also
  survived but scored lower (SNAKE_BENCHMARKS.md:56). The authors say this shows no unaided board reasoning.
- Paced mode waits for a fresh result, so the game slows rather than acting on stale actions (SNAKE_BENCHMARKS.md:29).
  Our SPEC differs: the runner keeps its last action.

## laya-mlx recording format (replay.py:17-35; benchmarks/results/snake-fast.jsonl)
- JSONL. Line 1: `{type:"metadata", format, created_utc, model, settings, note}`. Then
  `{type:"frame", at (s, strictly increasing), game:{width,height,seed,body,food,score,length,ticks,alive,won,
  death_reason}, decision:{probabilities, proposed, executed, safe_directions, intervened, dead_end_risk,
  food_reachable, inference_ms, decision_ms, input_tokens, output_tokens, safe_count, planner_best},
  stats:{hardware, guarded, interventions, best, round, paused, elapsed, steps_per_second}}`.
- The PIL raster exports MP4 (1920×1080, 30 fps, H.264, original speed) and a GIF of the first 15 s, labelled
  "RECORDED RUN · 1×" with a JSON sidecar (SNAKE_DEMO.md:72-76).

## Reusable for our renderer/replay page
- Real-time harness: the record_run.mjs loop (observe, time predict, advance ceil(lat/STEP) ticks, apply). Add our rule
  that the last action persists while waiting.
- Replay JSON: store the seed + params + per-decision [obs_tick, apply_tick, probs, latency_ms] (small file) and verify
  by re-simulation. Also store planner labels/fatal flags and `executed` vs `proposed` per frame (laya-mlx fields), so
  overlays can show the optimum (frogger GIF uses ★, README.md:25-27).
- Confidence-gated fallback (SPEC stage 5) has the same shape as the Snake shield: keep raw probs, log interventions,
  report the rate.
- Overlay contents: per-option bars, executed move + "SHIELD"/fallback tag, inference ms, decisions/s.

## Gotchas / contradictions
- Name clash: laya-playground already ships a "Lane Runner" (3 lanes, no jump/duck). Ours should be clearly different
  or credited.
- Zero-shot action questions are risky: SKILL.md says they invert, and frogger's base model said `up` every time. SPEC's
  zero-shot R1/R2 baselines with a 5-way action choice will likely be poor; a perception-question variant may be a
  fairer baseline.
- R1 (raw grid) conflicts with "put the state into words, never numbers" (SKILL.md:84). Frogger's whole-board view
  failed too. Expect R2 to beat R1, which matches SPEC's ordering.
- laya-mlx is inference-only (no training, CUDA or ONNX; README.md:130-132). It is relevant only for MPS-free Mac
  latency comparisons.
- Playground recordings used laya 0.3.4; laya-mlx follows upstream v0.5.12 (README.md:129). Check the version pins.

## Open questions
- Does the laya HTTP server's `latency_ms` (playground server.py) include tokenization? Not checked.
- Is laya-playground's 3-dp rounding enough for our NoulXP conformance tolerance (0.01)? Probably yes; verify.
