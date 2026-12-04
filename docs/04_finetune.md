# 04 Fine-tune (R2) on one GPU

## What we built and why
Laya reads a game state as text plus a typed question ("which action…?", 5 options) and outputs one
probability per option in a single forward pass. Zero-shot it was no better than always staying
(Stage 3: opt 0.668, 10 rows per game). We fine-tuned it on our planner-labelled R2 dataset
(**supervised imitation**: copy the exact planner's soft targets, which spread probability evenly over
all equally good actions).

- **Script** `src/lanerunner/train/finetune.py`: laya's model, loss and checkpoint layout, our own loop
  (bf16 autocast, gradient checkpointing, validation each epoch, rolling `checkpoint_latest/`,
  an abort if the projected run time at micro-step 200 exceeds 1.5 × `expected_minutes`).
- **Loss** `rlcd` (frogger recipe): soft cross-entropy on the planner targets + a policy-gradient term
  that rewards proper scoring rules (spherical, RPS); σ anneals 0.4 → 0.1.
- **Option shuffling** during training (`shuffle_options: [choice]`): a fresh option order per item
  per epoch, so the model can't learn "the answer is usually option 1".
- **Option-order check** `src/lanerunner/eval/permutation.py`: ask the same question with the options in 5
  orders and compare answers by action name.

## Key decisions (and rejected alternatives)
- Our own loop over laya's `train_model`: that loop hard-codes fp16 and has no per-step hook (friction log).
- RTX 4090 Secure ($0.89/h) over Community ($0.34/h): Secure gives a public IP, which rsync needs.
- Network volume at /workspace over a host-local disk: a stopped pod lost its GPU and its disk (attempt 1).
- Local dead-man timer + API stop over an in-pod one: in-pod runpodctl 1.14 cannot stop the pod.
- Only R2 trained now. The R1 ablation and DAgger are later, once Stage 5 calibration exists.

## Numbers
Training `runs/20261204-123446_train_r2/metrics.json` (hash 2e1ec06; 58,316 train items, 2 epochs,
1,824 updates of batch 64, 18.7 min, 104 samples/s on an RTX 4090; 9.06 GB used per nvidia-smi read mid-run, not logged; MPS smoke ran 3.9/s):

Data identity: training read the pod-rebuilt `runs/20261204-122956_stage2_data` (not synced). Its
`train.r2.jsonl` (sha256 21dceb80…75f2) and `val.r2.jsonl` (8fd6dbfd…5b42) were hashed on the pod and
matched the local `runs/20261204-145413_stage2_data` that the eval uses (checked live via exec-pod, not
saved as an artifact). From commit 1064897 on, `finetune.py` writes `data_sha256` and `hardware` to metrics.json.

| val (400 rows) | NLL ↓ | opt ↑ |
|---|---|---|
| before (base T=1) | 1.959 | 0.693 |
| epoch 1 | 1.154 | 0.980 |
| epoch 2 | 1.115 | 0.988 |

Eval `runs/20261204-191620_stage4_finetune_r2/metrics.json` (hash 8909e00; identical to the earlier
dirty-hash run 20261204-184959 except latency ±0.5 ms; same splits and seeds as Stage 3). Offline:

| policy | split | opt ↑ | fatal ↓ | NLL ↓ | Brier ↓ | ECE15 (opt) ↓ |
|---|---|---|---|---|---|---|
| laya R2 zero-shot (Stage 3) | test | 0.668 | 0.259 | — | — | 0.311 |
| heuristic | test | 0.921 | 0.009 | 2.829 | 0.610 | 0.039 |
| **laya R2 fine-tuned** | test | **0.994** | **0.003** | 1.067 | 0.016 | **0.547** |
| **laya R2 fine-tuned** | ood | 0.981 | 0.013 | 0.978 | 0.033 | 0.489 |

Closed loop, 50 levels per set, 300 rows = survived:

| policy | in-dist distance | coins | death | OOD distance | OOD death | p50 latency |
|---|---|---|---|---|---|---|
| laya R2 zero-shot (Stage 3) | 10.4 ± 3.8 | 1.0 | 1.00 | 8.3 ± 2.1 | 1.00 | 44 ms |
| heuristic | 104.0 ± 87.5 | 10.8 | 0.94 | 63.7 ± 41.6 | 1.00 | <1 ms |
| **laya R2 fine-tuned** | **190.4 ± 97.8** | **32.3** | **0.76** | 90.1 ± 60.8 | **1.00** | 45 ms |

Real-time results match the closed-loop ones exactly: 0 lost ticks at 45 ms per decision.
Fine-tuned deaths (in-dist): wall 14, train 11, low 7, high 6, survived 12. OOD: train 18, low 12, wall 10, high 10.

Option order, `runs/20261204-194406_perm_r2_ft/metrics.json` (hash 1064897, dirty only by this uncommitted doc;
500 test rows, 5 orders, harness tie-break): opt 0.990–0.996 in every order, mean TV 0.008, argmax agreement 0.79–0.82;
17–20 % of rows switch between two gold-optimal actions and ≤0.6 % switch to a worse one.

### Negative results / surprises
- **Offline ≠ closed loop, again.** A fatal rate of 0.3 % per decision, over about 190 decisions, gives
  about 0.6 fatal choices per game, so 76 % of games still end in death. Errors compound, and the model
  never saw states reached by its own mistakes (covariate shift). DAgger (dataset aggregation) is the planned fix.
- **OOD: every game still dies** (death 1.00), even though OOD opt is 0.981.
- **14 wall deaths**: the model steers into the edge. The heuristic did that only 4 times.
- **Calibration got worse** (ECE 0.311 → 0.547). The model is underconfident: on tied states it spreads
  probability over all optimal actions as trained, so its top probability is low although the pick is
  almost always optimal. Stage 5 needs to choose which event to calibrate against.
- **Position bias, confined to ties.** About 20 % of picks change with option order, but ≤0.6 % of rows change
  to a worse action: the order decides *which* of several equally good actions wins. Harmless now; matters for calibration.
- GPU attempt 1 (pod 8h8joxnt6nor95, $0.14) stopped after 9.5 min for an unknown reason and could not restart.

## Reproduce
```bash
# data (on the pod: fetch tokenizer/tokenizer.json from convaiinnovations/laya @ ed6524f first; vendor/ is gitignored)
uv run python -m lanerunner.data.build --config configs/data/stage2.yaml      # sha256 train.r2 21dceb80…
HF_HUB_DISABLE_XET=1 uv run python -m lanerunner.train.finetune --config configs/train/r2.yaml \
  --data-dir runs/<new>_stage2_data/data                                         # GPU; /runpod-run skill
uv run python -m lanerunner.eval.run --config configs/eval/stage4.yaml          # MPS, about 24 min
uv run python -m lanerunner.eval.permutation --config configs/eval/perm_r2.yaml # MPS, about 2 min
```
The pod-side lessons are in docs/notes/runpod.md under "Verified on our pods".

## Tests added (3 fast, in tests/test_permutation.py; tests/test_train.py came in part 1)
Question permutation keeps content and leaves the original untouched; orders are distinct and start with
identity; the agreement and opt-rate maths.

## Known gaps
- Position bias among tied actions (≈19 % of rows) is measured but not removed; more shuffling epochs or order-averaging would.
- Laya rounds probabilities to 1e-4, so ties are common. Stage 5 temperature fitting needs raw logits (open question).
- One seed, one run: no variance estimate for the training run.
- The cause of attempt 1's early stop is unknown.
- The checkpoint is fp16 (laya's `save_checkpoint`); evaluation used it as saved.

## Check answers
1. The per-decision fatal rate compounds over about 190 decisions per game: 1 − (1 − 0.003)^190 ≈ 0.43 from
   fatal picks alone, plus states never seen in training (covariate shift), where errors are likelier.
   Offline rows come from the planner's own trajectories, not from the model's.
2. ECE compares stated confidence (top probability) with how often the top pick is right. The targets
   spread mass over all tied optimal actions, so on a 3-way tie the model says about 0.33 yet is right
   almost 100 % of the time. That makes it underconfident, so ECE is large even though opt is 0.994.
3. Strictly it *is* position bias (only the order changed), but it is confined to ties: ≤0.6 % of rows
   flip to a worse action, while 17–20 % flip between two gold-optimal ones (opt stays 0.99–0.996, TV 0.008).
   A harmful bias would make opt drop in some orders.
