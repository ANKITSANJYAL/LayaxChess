# 00 Plan: LaneRunner × Laya (approved 2026-12-04)
Sources: docs/notes/{laya,laya_frogger,prior_art,noulxp,systemone,runpod}.md. Spec: docs/SPEC.md.
## Findings that change the original spec (verified in the notes)
1. **`laya.Agent()` with no arguments loads "vega" (Qwen), not ModernBERT.** Always pass `"convaiinnovations/laya"` (laya.md §TL;DR).
2. **Precision:** laya's loop is fp16; frogger used bf16. We write our own loop with bf16 autocast on CUDA and reuse
   laya's pieces: `items_from_rows`, `rlcd_loss`, `soft_ce_loss`, `save_checkpoint`, `split_calibration`.
3. **Package conflict:** `noulxp[laya]` pins laya==0.3.5. Install `noulxp[export,onnx]` *without* the laya extra, next
   to laya 0.5.12. The native adapter only needs `laya.load(...).system_one`, which exists in 0.5.12
   (vendor/laya/laya/agent.py:2045, checked by hand). Loading *our* checkpoint is still unverified, so it is the first item of the Stage 4 spike.
4. **Calibration trap:** the checkpoint has a `choice:3-5` bucket temperature (1.76) that *overrides* the per-type
   temperature for our 5 options. Our refit must replace that bucket, or the refit does nothing. Laya and NoulXP clamp T to [0.5, 5].
5. **Position bias:** option slots carry a logit bias of about ±1.8. `shuffle_options` belongs to `laya.train`, and we use our own loop, so we
   shuffle in our item builder, permuting gold *with* the options (a unit test checks that label mass follows the option key). Option order stays fixed at inference.
6. **Zero-shot will be near chance.** Frogger's base model always said "up". The zero-shot baseline is a sanity floor, not a bug.
7. **NoulXP conformance:**
   - The decision rule allows a 0.001 near-tie.
   - A request set made only of LaneRunner cases fails the coverage minimum. We use the default set
     (requests-0.1) plus about 40 LaneRunner cases, so we are both badge-eligible and on-task.
   - The fine-tune must be saved with laya's `save_checkpoint` layout.
8. **systemone:**
   - `--private` only applies when the repository is created. We run `systemone create --private` first.
   - eval.json is read only from a Studio-style `run.json` parent folder, so we build that layout in dist/.
9. **Name:** laya-playground already has a simple "Lane Runner" (no jump or duck). We credit it in the README.

## Architecture (src/lanerunner/)
| module | contents |
|---|---|
| `game/` | `rules.py` (constants, timing), `engine.py` (pure `step(state, action) -> state, event`), `levels.py` (seeded generator with a survivability guarantee) |
| `planner/` | `search.py`: exact backward dynamic programming (DP) over (tick, lane, mode, timer) for H ticks → lexicographic value (survival, coins); value = (ticks survived 0..H, coins); label = uniform over tied best actions; `fatal[a]` = the best continuation after a survives < H ticks while some other action survives H |
| `obs/` | `r1.py` (grid text), `r2.py` (runner-centred features, in words); **both** must encode lane, mode and remaining jump/duck timer (a test checks this); `question.py` (one fixed 5-option `choice`). Token-count test ≤300 |
| `policies/` | stay, random, heuristic, `laya_policy` (batched), `gated` (confidence fallback → heuristic, logs interventions) |
| `eval/` | `offline.py` (opt/fatal/acc, NLL, Brier, ECE15, reliability, selective@{.5,.7,.9}), `closed_loop.py`, `realtime.py`, `run.py` (YAML entry) |
| `data/` | `rollout.py` (ε-random planner play), `build.py` (splits by seed, danger weights, JSONL in laya `{state,questions,gold}` form), data card |
| `train/` | `run.py` (own loop: bf16, encoder 2.5e-5 / head 1e-4, soft-CE + RLCD, cosine, clip 1.0), `dagger.py` |
| `calib/` | `temperature.py` (our 1-D NLL fit on val is primary; laya's `fit_temperature_map` is only a sanity check, since MIN_BUCKET_N=2000 keeps the 1.76 bucket). Calibrate and evaluate the **reloaded fp16 checkpoint** |
| `render/` | PIL frames + probability bars + latency overlay → GIF/MP4; replay JSON; static `replay.html` |
| `export/` | ONNX parity test (≤1e-3 on 500 states), `noulxp export laya` + `conformance generate` + `check` + `validate` |
Shared: `runlog.py` creates `runs/<ts>_<name>/{config.yaml,log.txt,metrics.json,git_hash}`. Configs live in configs/{game,data,train,eval}/.

## Game rules: recommended defaults (Stage 1 pins them in docs/01_game.md and tests)
- **Tick order:** apply the action → scroll 1 row → collide on row 0.
- **Moves:** `left` and `right` are instant lane moves; at a wall edge they do nothing.
- **Jump and duck:** `jump` keeps the runner airborne for 2 ticks, and `duck` keeps it low for 2 ticks. Neither can start while the other is active.
- **Lane change while airborne:** allowed, as is usual in the genre.
- **Death:**
  - `barrier_low` while not airborne;
  - `barrier_high` while not ducking (a jump into it is fatal);
  - `wall` or `train` in any state.
- **Coins:** +1 when the runner occupies the coin's cell.
- **Speed:** a real-time tick rate in ticks/s, rising with distance. The game logic stays 1 row per tick, so labels are exact.
  - The tick rate is fed to R2 as a feature, as the spec asks.
  - OOD = a higher tick rate, higher density, and obstacle combinations held out of training (for example, a train next to a low barrier).
- **Real-time mode:** decision latency L is measured. Thinking starts at a tick boundary, and the action applies at the first tick boundary *after* L.
  - The ticks that pass with no new input = the number of whole tick periods inside L (floor; with Δtick varying by distance, we integrate over the schedule).
  - So L < Δtick costs zero ticks. A unit test pins this rule.
  - Interpretation of the spec's "keeps its last action": no *new* input while the model thinks, so an ongoing jump or duck continues.
  - Repeating `left` would be a second, unrequested move, so it isn't repeated.
  - Latency traces are recorded, so real-time runs replay deterministically.
- **Generator guarantee:**
  - The generator builds row by row while tracking the set of states the runner can still reach alive.
  - A row that would empty that set is resampled.
  - The proof is a test: from the start, the planner over the full level survives on 1,000 seeds.
  - A second test: the **H=10 labelling policy** itself survives closed-loop on 1,000 seeds, so there are no dead ends just past the horizon.
    If it fails, add a generator constraint that no forced manoeuvre spans more than V rows.
- **Planner horizon:** H = V = 10 ticks, so labels depend only on what the model can see.
  - Stage 2 reports an "information gap": how often H=10 labels differ from full-level labels. Frogger's lesson is that the
    view must contain every hazard the label depends on.

## Data (Stage 2)
- About 50k states from planner play with ε = 0.2 random moves, from training seeds.
- Splits by level seed:
  - train ~50k;
  - val ~4k, used for temperature and early stopping, with a 400-state slice for frogger parity;
  - test ~5k;
  - OOD ~5k.
- Danger tiers:
  - "single safe action" (exactly one non-fatal action);
  - "all fatal" (after a random move; label = the actions that survive longest).
  - We report the frequency of each tier and upweight **only** the "single safe action" tier, by oversampling. The all-fatal tier keeps its natural frequency (capped at ×5; laya has no sample-weight API),
    and report both weighted and unweighted metrics.

## Compute and cost
- **Frogger reference:** 50k states × 2 epochs = 31.7 min, plus DAgger (82k × 1 epoch) = 24.4 min on an RTX 5080, which is roughly 4090-class.
- **Stage 4 local smoke (free):** about 64 states for 20 steps on M4 Pro MPS. This measures samples/s and checks the
  checkpoint → `noulxp export` → `check` chain end to end **before** any GPU spend.
  - If MPS throughput puts a full run at ≤3 h, I'll show the trade-off ($0 and slow vs about $1).
- **GPU:** RTX 4090.
  - Secure Cloud at $0.89/h (reliable SSH and rsync) is recommended.
  - Community Cloud at $0.34/h works if the pod gets a public IP; otherwise we use `runpodctl send`.

| pod session | work | est. h (incl. 0.3 h setup) | Secure $ | Community $ |
|---|---|---|---|---|
| A (Stage 4) | R2 train, 2 epochs | 0.9 | 0.80 | 0.31 |
| A′ (Stage 4, if budget) | R1 ablation train (longer tokens) | 0.9 | 0.80 | 0.31 |
| B (Stage 5) | DAgger rollouts on 200 levels + relabel + 1 epoch | 1.0 | 0.89 | 0.34 |
| C (Stage 6) | GPU latency benchmark (+ `fast`/`compile`) | 0.4 | 0.36 | 0.14 |
| **total** | | **3.2 GPU-h** | **≈ $2.9** | **≈ $1.1** |
- With a 1.5× contingency, the Secure total is about $4.3: under the $6 target and $15 cap.
- **Throughput check:** after 200 steps, abort if the extrapolated time is over 1.5× the estimate.
- **Dead-man switch:** `runpodctl pod stop $RUNPOD_POD_ID` after 1.5× the estimated hours.

## Top risks → mitigation
1. Version or layout mismatch blocks NoulXP → run the end-to-end spike in the Stage 4 smoke test on a 20-step checkpoint.
2. A rare deadly situation dominates deaths (frogger: 0.1% of data, 87% of deaths) → danger tiers + oversampling + DAgger +
   per-cause death breakdown + confidence gate.
3. Labels unlearnable from the observation → H = V + information-gap metric; R2 lists every hazard in the window.
4. Calibration refit silently ignored (bucket override) → a unit test that the loaded agent's effective T equals the fitted T.
5. Option position bias → shuffle_options + an eval with permuted option order (probabilities should be invariant within ±0.05).
6. Train/test leakage → splits by seed + a test that no seed crosses splits + a test that obs/ never reads beyond the window.
7. RunPod billing surprises → the dead-man switch, `pod delete` checklist, and budget ledger in PROGRESS.md.
8. MPS latency spikes or warmup in real-time mode → a warmup burst before timing; report p50/p95 latency, not the mean.

## Stage-by-stage deliverables (unchanged from SPEC; sessions: one stage each)
- 1 game + planner + renderer + GIF;
- 2 data + data card;
- 3 harness + baselines + docs/03_metrics.md;
- 4 smoke → pod A;
- 5 calibrate + DAgger (pod B) + gate;
- 6 REPORT.md + demo (pod C);
- 7 ONNX + NoulXP;
- 8 publish (dry run, then "yes");
- 9 optional RLCD-RL.
- Optional paid LLM baseline: I'll ask in Stage 3.

