# Prior art: zsla-oc/laya-frogger (Laya fine-tuned to play Frogger)

## Sources
- https://huggingface.co/zsla-oc/laya-frogger, cloned to vendor/laya-frogger (GIT_LFS_SKIP_SMUDGE=1),
  commit 7f4c21a88b5e0ca4cec2a0742022519d94a8a235, read 2026-12-04.
- Repo files (HF API tree): README.md, rl_agent_config.json, encoder/config.json, model.safetensors (842.6 MB),
  tokenizer/{tokenizer.json,tokenizer_config.json}, docs/level-clear.gif. **No training, planner or eval code.**
- Loss defaults come from the upstream notebook, unpinned (main):
  https://raw.githubusercontent.com/NandhaKishorM/laya/main/notebooks/laya_finetune_typed_decisions_2xT4_kaggle.ipynb
  and https://raw.githubusercontent.com/NandhaKishorM/laya/main/laya/train.py (read 2026-12-04).

## TL;DR
- 5-way `choice` (up/down/left/right/wait). Input is a frog-centred JSON state of 5 rows × 9 cells, "now" and
  "next tick", at most 313 tokens with the question (README.md:33).
- Labels: an exact planner, one backward pass per life, marks every move that reaches a home fastest; ties share
  probability (README.md:154-156).
- Stage 1: 49,946 states from 2,000 levels, 2 epochs, 31.7 min. Stage 2 (DAgger, one round): +32,018 states,
  1 epoch, 24.4 min (rl_agent_config.json:18-48).
- Soft CE + RLCD, encoder LR 2.5e-5, head LR 1e-4, bf16, temperature fitted on 400 states, one RTX 5080 (README.md:157-162).
- Offline on 5,000 test states: optimal 0.938, fatal 0.002. Closed loop on 50 levels: 208/250 homes, 91 deaths (README.md:41-45).
- 79 of 91 deaths are one mistake (a log carries the frog off the board), a situation that is 0.1% of training data (README.md:62-64).
- Median latency on RTX 5080: 14.4 ms default, 7.7 ms `compile=True`, 5.6 ms `fast=True` (README.md:166-172).

## State representation (README.md:88-145)
- Board is 13 columns; row 0 is the start, rows 1-5 road, row 6 a safe median, rows 7-11 river, row 12 homes at
  columns 0,3,6,9,12. Each lane shifts 1 cell every 1-4 ticks (README.md:120-122).
- Fields: `rows_to_home` (12 minus the frog's row), `time_left` (out of 60), `empty_homes_dx` (column offsets),
  `rows` (3 above to 1 below the frog, clipped, top first), `legend` (fixed text) (README.md:124-130).
- Row format: `<offset> <kind> <motion>: now <9 cells> | next <9 cells>`. Motion `<N`/`>N` means one cell every N ticks.
- Exact example (README.md:89-107):
      "rows_to_home": 11, "time_left": 58, "empty_homes_dx": [-6, -3, 0, 3, 6],
      "+3 road >3: now C C . . . C C . . | next C C C . . . C C ."
      "+2 road >3: now . . C . . . . . C | next . . . C . . . . ."
      "+1 road <3: now . . C . . . . . . | next . C . . . . . . C"
      "+0 road <3: now . . C C F . . . . | next . . C C . . . . ."
      "-1 safe: now . . . . . . . . . | next . . . . . . . . ."
- Legend (verbatim): "rows relative to the frog, +1 is the row above. Each row shows the 9 cells centred on the frog
  now and after the next tick. F frog, C car, = log, ~ water, H empty home, X filled home, # hedge, | edge of the board".
- Question (README.md:71-86): `{"move": {"type": "choice", "instructions": "Which move gets the frog into an empty home
  soonest without dying?", "criteria": {"up": "hop one row up, toward the homes", "down": "hop one row down, back
  toward the start", "left": "hop one cell left", "right": "hop one cell right", "wait": "stay in place for this tick"}}}`.
  "Send the question and the legend exactly as written; the model was trained on them" (README.md:115-116).
- Ablation (README.md:55-58): a whole-board view, one string per row, "barely beat always pressing up". The ego
  window with the next tick reached 0.94. Config `"view": "ego"` (rl_agent_config.json:22).

## Planner (README.md:154-156)
- "solves each life with one backward pass and marks every move that reaches a home fastest; tied moves share the
  probability." Probably backward induction over (tick, position) with horizon = the life (≤60 ticks). Inferred: no code.
- UNVERIFIED: whether ties are split uniformly, and how "fatal" is defined beyond the footnote "dies or leaves no
  way home in time" (README.md:47-48).

## Data
- Stage 1: "49,946 planner-labelled states from levels 0-1,999", train_items 49,546, calibration_items 400
  (rl_agent_config.json:25-29). 49,946 − 400 = 49,546, so the 400 calibration states appear to come from that pool. Inferred.
- Random moves are mixed into planner play (README.md:151). UNVERIFIED: the mix ratio/epsilon (not in card or config).
- Test: 50 levels, none seen in training (README.md:39, 156).

## DAgger (rl_agent_config.json:34-47; README.md:152, 59-61)
- One round. "dagger1.jsonl: 32,018 states from v2's own play on levels 2,000,000-2,000,199" (200 levels), relabelled
  by the planner. Run v3 starts from v2 and trains on train.jsonl + dagger1, 1 epoch, train_items 81,564.
- Effect: homes 182 to 208, drowning ended, "test-set accuracy barely moved". UNVERIFIED: v2's offline numbers.

## Loss and hyperparameters
- Card: "soft-label cross-entropy plus the RLCD proper-scoring term, encoder learning rate 2.5e-5, head 1e-4, bf16"
  (README.md:157-160). Config: "loss": "cross-entropy + RLCD", "amp_dtype": "bf16" (rl_agent_config.json:11,30).
- UNVERIFIED for frogger: RLCD weights, batch size, schedule. Upstream notebook defaults: `rlcd_loss(logits, target,
  mask, qtype, sigma, samples=GROUP_SIZE, w_sph=0.75, w_rps=1.0)`, GROUP_SIZE=4, SIGMA 0.4→0.1, MICRO_BATCH=8,
  GRAD_ACCUM=4 (effective 64 on 2 GPUs), EPOCHS=4, AdamW wd 0.01, cosine to 1e-6, no warmup, clip 1.0,
  fp16 autocast + GradScaler.
- rlcd_loss body (laya/train.py, paraphrased; exact formula UNVERIFIED): Gaussian noise (sigma, projected onto valid
  options) added to detached logits, `samples` draws; each softmax scored by `proper_reward` (spherical w_sph + RPS w_rps);
  centred/normalised advantage × Gaussian log-density (REINFORCE); plus soft CE against the target.
- Head config: head_layers 2, max_len 512, head_max_len 192, max_prefixes 6 (rl_agent_config.json:3-6).
- GPU: one RTX 5080; 31.7 + 24.4 = 56.1 min (rl_agent_config.json:31-32, 45-46).

## Temperature
- Fitted on 400 held-out states (README.md:160). Stored as `"temperature": [1.0725, 1.2514, 1.9834]`
  (rl_agent_config.json:13-17), ordered [choice, score, noul] (vendor/laya-playground/skills/laya-integration/SKILL.md:155).
  Only the choice value (1.072) matters here.

## Eval (README.md:39-51)
| Policy | Games | Homes | Deaths | Optimal | Fatal |
|---|--:|--:|--:|--:|--:|
| Base Laya zero-shot | 3 | 0/15 | 9 | 0.664 (500 states) | 0.306 |
| Always up | | | | 0.689 | 0.285 |
| Fine-tuned | 50 | 208/250 | 91 | 0.938 | 0.002 |
- Zero-shot answers `up` every time and dies within 13 moves. Closed loop: 50 unseen levels, 5 homes, 3 lives.
- Failure: 79/91 deaths come from hopping onto a log that carries the frog off the board next tick; 0.1% of training data.

## Inference speed (README.md:109-110, 164-177)
- `laya.Agent("zsla-oc/laya-frogger", device="cuda", fast=True)`; `fast=True` needs tilelang (TileLang kernels +
  CUDA graphs). `compile=True` uses torch.compile. Output: `agent.predict(state, Q)["answers"]["move"]` with `choice`, `probabilities`.
- WSL2: after ~1.5 s idle the GPU slowed to 27 ms per decision; a 50 ms burst of calls restored full speed.

## Gotchas / contradictions
- No training code, so recipe details beyond the card are inferred from upstream defaults (unpinned main).
- Upstream notebook uses fp16 autocast + GradScaler (T4); frogger used bf16. Use bf16 on Ampere or newer.
- Frogger stage 1 ran 2 epochs vs notebook EPOCHS=4. The DAgger retrain used old + new data, not DAgger-only.
- vs SPEC: all "Facts to start from" check out (~50k, DAgger, LRs, bf16, 400-state temperature, ~56 min,
  compile/fast). Differences: the planner objective is fastest-home, not lexicographic survival then coins;
  frogger has no per-action fatal label in its output (fatal is an eval metric only); only 1 DAgger round.
- The card warns perfect play is unreachable because the ego view hides rows the planner sees. Our R2 should
  include every hazard inside the planner's horizon H.

## Open questions
- Random-move epsilon? Batch size? RLCD weights and sigma schedule? Uniform tie split?
- Offline metrics of v2 vs v3 (the size of "barely moved")?
- Should we upweight rare dangerous states, as SPEC stage 2 says, given the 0.1% log-carry failure? (Frogger did not.)
