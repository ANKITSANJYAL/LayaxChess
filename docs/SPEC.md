# SPEC: LaneRunner × Laya (Part B of the original brief, verbatim; source of truth)
Read only the section for the current stage.

## Facts to start from (have `researcher` verify them; never invent APIs)
- System One / decision model: STATE + typed QUESTIONS in, one probability per allowed option out, in ONE forward pass, no text generation. Types: `choice` (K options), `score`, `noul` (yes/no probability).
- **Laya** (Convai Innovations, Apache-2.0): ModernBERT-large, 421M params. Each option is scored at its own [MASK] token, then softmaxed across the options.
  - `uv pip install laya` · https://huggingface.co/convaiinnovations/laya · https://github.com/NandhaKishorM/laya
  - notebook: notebooks/laya_finetune_typed_decisions_2xT4_kaggle.ipynb
  - The card says to refit the temperature on your own data before trusting probabilities.
- **Prior art to copy: https://huggingface.co/zsla-oc/laya-frogger** (Laya fine-tuned to play Frogger). Recipe:
  - training data: an exact planner labels optimal moves; tied moves share probability;
  - stage 1: ~50k states from planner play mixed with random moves;
  - stage 2: DAgger, i.e. add states from the model's own games, relabelled by the planner;
  - loss: soft-label cross-entropy + an RLCD proper-scoring term;
  - learning rates: encoder 2.5e-5, head 1e-4; bf16;
  - temperature fitted on 400 held-out states; ~56 min total on one GPU;
  - `laya.Agent` options `compile=True` / `fast=True` for speed.
  - Lessons: (1) the state representation mattered most (a frog-centred window with the next tick beat a whole-board view); (2) DAgger improved closed-loop play even when offline accuracy barely moved; (3) most deaths came from a situation that was 0.1% of the training data.
- Also skim https://github.com/wdobry/laya-playground (games + replay site) and https://github.com/mizorewww/laya-mlx (Snake with a safety layer).
- Packaging: **NoulXP**, our company's standard (https://github.com/systemonemodels/noulxp).
  - Profile `encoder-markers`: ONNX + template.json, a calibration declaration (temperatures as data), a conformance file.
  - An engine conforms if it reproduces the conformance probabilities within 0.01 with the same decisions.
  - CLI: `noulxp serve`, `noulxp mcp`.
- Registry: `pip install systemonemodels`; `systemone login/search/pull/push`. `push` supports --dry-run, --private, --version, --notes. Docs: https://systemonemodels.ai/docs/sdk

## Golden rules
1. Work in stages. End each stage with the `stage-close` skill and WAIT for "continue".
2. Smoke-test on CPU with tiny data before any GPU work.
3. Ask before: starting RunPod (budget $15 total, target ≤$6), any paid API call, any non-dry-run publish.
4. Reproducibility: seeds, pinned requirements, YAML configs; every run gets runs/<timestamp>/{config,log,metrics.json,git_hash}.
5. Honest reporting: include failures and negative results.

## Game spec: "LaneRunner" (pure Python, no game-engine dependency, headless)
- 3 lanes. Tick-based. The world scrolls one row per tick. View window of V=10 rows ahead.
- Obstacles: `barrier_low` → must JUMP; `barrier_high` → must DUCK; `wall`/`train` (spans several rows) → must change lane; coins (optional reward).
- Actions (one `choice` with 5 options): left, right, jump, duck, stay. Define precise timing rules: how long jump/duck last, whether you can switch lane while airborne, death conditions. Document them.
- Difficulty ramps with distance. A seeded level generator GUARANTEES at least one survivable path; prove it with a test.
- Exact planner: search over a horizon H using the full (hidden) future. Label = the set of actions that maximise survival, then coins, lexicographically. Ties share probability. Also output a per-action "fatal" flag.
- Two state representations, as an ablation: (R1) a raw grid, V rows × 3 lanes; (R2) runner-centred features: per lane, the distance and type of the next obstacles, current lane, airborne/ducking state, speed. Both are compact JSON, ≤300 tokens including the question.
- Renderer: frames via PIL → GIF/MP4, with an overlay showing action-probability bars, confidence and per-decision latency. Also record runs as JSON for a static HTML replay page.

## Stages
**0. Recon & plan.** `researcher` writes notes on: Laya's input format, training loop and loss; the frogger recipe; NoulXP encoder-markers requirements. Write docs/00_plan.md: architecture, risks, GPU-hour and cost estimate (RunPod, whichever GPU is most efficient for this task given the budget). Use plan mode.

**1. Game + planner.** Engine, generator, planner, renderer. Tests: every level is solvable; the planner is never fatal when a safe move exists; determinism by seed; a GIF of the planner playing.

**2. Data.** Stage-1 dataset: ~50k states from planner play with ε-random moves (so recovery states are covered). Soft labels from the planner. Splits by level seed: train/val/test/OOD (OOD = higher speed and obstacle patterns never seen in training). Upweight rare dangerous states, and report how rare they are. Write a data card.

**3. Baselines + eval harness.**
- Offline metrics: optimal-move rate, fatal-move rate, accuracy; NLL, Brier, ECE (15 bins), reliability diagrams; selective accuracy and coverage at thresholds {0.5, 0.7, 0.9}.
- Closed-loop metrics over 50 unseen levels: distance, coins, deaths.
- Real-time mode: the game keeps running while a model "thinks". It advances by the model's measured latency per decision. If the model is too slow, the runner keeps its last action.
- Policies: always-stay; random; a hand-written heuristic; zero-shot Laya (R1 and R2); (optional, ask first, paid) a frontier LLM via API in real-time mode.
- docs/03_metrics.md explains every metric in plain language.

**4. Fine-tune.** Adapt the official notebook loop into a script (follow the frogger recipe). Train R2 first; train R1 only if budget allows, for the ablation. Smoke-test on CPU / Mac MPS, whichever is best. Then use the `runpod-run` skill for the GPU run. Wait for approval.

**5. Calibrate + DAgger.** Fit the temperature on val; report before/after on test and OOD. DAgger round: run the model, relabel visited states with the planner, retrain 1 epoch. Add a confidence-gated fallback (below τ → heuristic) and plot automation rate vs survival.

**6. Benchmark report + demo.** REPORT.md: the offline table; the closed-loop table; the real-time race; the R1 vs R2 ablation; calibration plots; the 20 worst confident errors; latency and cost per 1M decisions on CPU, MPS and GPU; limitations; a short "System 1 vs System 2" discussion (one forward pass vs planner search vs LLM). Demo: a side-by-side MP4/GIF of zero-shot vs fine-tuned Laya vs (if approved) the LLM, in real-time mode; the static HTML replay page.

**7. Export + package.** ONNX export with a parity test vs PyTorch (≤1e-3 on 500 states). NoulXP package; pass NoulXP's own conformance check. `noulxp serve` with 3 sample requests; run `noulxp mcp` once.

**8. Publish** (`publish-model` skill). Model card: intended use, a "toy game model" disclaimer, licences (Laya Apache-2.0, our synthetic data), metrics, the demo GIF. Private push only after a "yes". Log product friction in docs/friction_log.md (feedback for our company).

**9. (Optional, ask first) RLCD-style phase.** Proper-scoring-rule reward, Gaussian logit-noise exploration, REINFORCE with a group-mean baseline, starting from the stage 5 checkpoint. Compare against the supervised fine-tune. Label it experimental.
