# Laya (classic ModernBERT decision model): notes

## Sources
- https://github.com/NandhaKishorM/laya, commit a105ae3e720666d8b75907ce2e77576344829718 (vendor/laya), read 2026-12-04
- https://huggingface.co/convaiinnovations/laya, commit ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5 (vendor/laya-hf, LFS skipped), read 2026-12-04
- Notebook: vendor/laya/notebooks/laya_finetune_typed_decisions_2xT4_kaggle.ipynb (cells 6, 8, 12)
- Code: vendor/laya/laya/{common,agent,train,calibrate}.py, scripts/export_onnx.py, docs/reference/agent.md, docs/compile-and-fast-path.md

## TL;DR
- `pip install laya` / `uv pip install laya`. Version 0.5.12, Apache-2.0, Python >=3.10 (vendor/laya/pyproject.toml:6-11).
- **Since 0.5.0, `laya.Agent()` with no arguments loads "vega" (a frozen Qwen 0.8B reader), not ModernBERT.** Use `laya.Agent("convaiinnovations/laya")` or `vegaml=False` (vendor/laya/laya/agent.py:510-535; README:96,102).
- Input is one sequence per question: `[CLS] {type} question: {instr} [SEP] [MASK] opt0 [MASK] opt1 ... [SEP] {state} [SEP]` (common.py:170,226-266). All questions in a call are rows of one batched forward pass.
- Per-option logit = `scorer(h[marker])`, then `/T`, then softmax over that question's options. T is per (type, option-count) bucket, clamped to [0.5, 5.0] at load (common.py:811; agent.py:1483-1489; README:1817).
- Root checkpoint: max_len 512, head_max_len 192, amp bf16, encoder ModernBERT-large (vendor/laya-hf/rl_agent_config.json).
- The notebook loss is `rlcd_loss` = policy gradient over Gaussian-noised logits rewarded by log + spherical (+RPS) score, **plus soft CE** (train.py:499-518). AdamW, encoder 2.5e-5 / head 1e-4, cosine, **fp16** autocast.
- ONNX export exists: `scripts/export_onnx.py --model ... --output laya.onnx [--quantize]`. Inputs: input_ids, attention_mask, marker_pos, marker_mask, qtype. Outputs: logits, act_logits (export_onnx.py:100-127).
- T4 latency: 39.5 ms for 1 question, 158.6 ms for 10 questions batched (`laya`) (HF README:370-375).

## 1. Install
- Deps: torch>=2.0.0, transformers>=4.48.0, safetensors, huggingface_hub, numpy, vegaml>=0.20.0, cryptography (pyproject.toml:27-40).
- Extras: `onnx` (onnx, onnxruntime, onnxscript), `fast` (tilelang>=0.1.14), `serve`, `mcp` (pyproject.toml:46-86).
- Console scripts: `laya`, `laya-serve`, `laya-evals`, `laya-mcp-server`, `laya-train` (pyproject.toml:113-118).
- README says the 3.10 floor comes from "transformers 5.x and torch 2.14" (README:350). Intel Mac needs `numpy<2 torch==2.2.2 transformers==4.57.6` (README:535).
- Licence: Apache-2.0 for code and weights (pyproject.toml:11; HF README:2,44).

## 2. Input format
- `serialize_state`: a str is used as-is; otherwise `json.dumps(state, ensure_ascii=False)`, default separators ", " and ": " (common.py:95-98). `[MASK]` inside the state is replaced by a space (common.py:202).
- Option rendering (common.py:128-154):
  - choice: `"key: description"`, or just `key` if there is no description.
  - score: `"level i: text"`.
  - noul: `"false: <crit or 'no, the statement does not hold'>"`, `"true: <...yes, the statement holds>"`. Order is always [false, true].
- Head = `"%s question: %s" % (type, instructions)`. Each option = `[MASK]` + tokens of `" " + option_text`, capped at 48 tokens. If the options overflow head_max_len, each is cut to `max(4,(head_max_len-16)//k)` tokens (common.py:239-260).
- The state gets `room = max_len - len(head) - 1` tokens. Strings are truncated from the right; lists (conversations) from the left (common.py:200-205; agent.py:1286).
- Tokenizer: PreTrainedTokenizerFast with [CLS]/[SEP]/[MASK]/[PAD] (vendor/laya-hf/tokenizer/tokenizer_config.json). Encoder: 28 layers, hidden 1024, vocab 50368, max_position_embeddings 8192 (vendor/laya-hf/encoder/config.json).
- Example: state `{"lane": 1, "next": {"0": "wall@3"}}`, question `{"type":"choice","instructions":"Which action?","criteria":{"left":"move left","stay":"keep lane"}}` encodes as:
  `[CLS]choice question: Which action?[SEP][MASK] left: move left[MASK] stay: keep lane[SEP]{"lane": 1, "next": {"0": "wall@3"}}[SEP]`
- Outputs per type (agent.py:1509-1546):
  - choice: `choice` (argmax key), `probabilities`, `confidence` = 1 - normalised entropy, `answer_confidence` = max p.
  - score: `score` = expected level sum(i·p_i), plus `legend` and `probabilities` keyed by "0".."k-1".
  - noul: `noul` = p[1] (P(true)).
  - Every answer also has `action.act_probability`, which README says carries no signal (#185, README:1944).
- Optional per question: `option_order` (a slot permutation; probabilities come back in caller order, README:1511-1557), and `labels` on noul (README:1486-1509).

## 3. Inference API
- Signature: `Agent(model_id_or_path="convaiinnovations/laya", device=None, token=None, subfolder=None, fast=False, compile=False, revision=None, expected_sha256=None, lang_temperatures=None, hooks=None, ..., calibration=None, backend=None, compile_warmup=True, compile_cache=False, compile_mode="default", vegaml=None)` (agent.py:597-620).
- `laya.load(...)` is the same as `Agent(...)`, except `backend="onnx"` returns an `ONNXAgent` (docs/reference/agent.md:3-8).
- `fast=True`: TileLang kernels + CUDA graphs. CUDA only; falls back to the stock forward on CPU/MPS. Takes precedence over `compile` (agent.py:638-645; README:1175-1194).
- `compile=True`: `torch.compile`, warms up at load. Docstring warns new shapes usually "cost more than they return" unless traffic is repetitive (agent.py:641-647).
- `calibration=`: a JSON path with `temperature` / `temperature_by_options`, applied over the checkpoint config (agent.py:658-660).
- Device order: CUDA, then MPS, then XPU, then CPU. CUDA uses autocast (checkpoint amp_dtype = bf16, or `LAYA_CUDA_AMP=fp16|bf16|fp32`). CPU and MPS run fp32; MPS uses fp16 only at 5 or more rows (README:501, 1270; agent.py:299-320).
- Calls:
  - `agent.predict(state, questions, min_confidence=None, max_len=None, head_max_len=None, ...)` returns `{"answers": {qid: ...}, "usage": {...}}` (README:1055-1066).
  - `predict_batch(states, questions, batch_size=None, ..., sort_by_length=False, min_confidence=None)` returns one result per state, in input order (agent.py:1551-1596).
  - `decide(state, schema=...)` / `decide_batch` take a JSON schema or pydantic model (README:1364-1394).

## 4. Head, softmax, temperature, calibration
- `DecisionModel`: encoder, plus `type_emb(qtype)` added to every token, plus 2 `nn.TransformerEncoderLayer` (pre-norm, nhead=d/64). Then `scorer` = LayerNorm→Linear→GELU→Linear(d,1), gathered at the marker positions. Masked options get -1e4 (common.py:738-812).
- The `temperature` buffer exists, but **temperature is applied outside the model** in `_decode_answers`: `T = temperature_by_options.get(temp_bucket(qt,k), temperature[qt])`, then `z = logits / T`, then softmax (agent.py:1483-1489).
- Buckets: `choice:2`, `choice:3-5`, `choice:6-10`, `choice:11+`, `score:*`, `noul:2` (rl_agent_config.json; README:1298).
- Shipped root temperatures: [1.637, 1.251, 1.983]; `choice:3-5` 1.760 (applies to a 5-option action choice); `choice:11+` 0.1006, which load clamps to 0.5 (common.py:977-979).
- Fitting utilities:
  - `laya.calibrate.fit_temperature_map(records)` uses LBFGS NLL on softmax(z/T) over records `(qtype, logits, target, k)`. Per-bucket floor MIN_BUCKET_N = 2000; per-type floor MIN_TYPE_N = 10 (calibrate.py:1-58).
  - `laya.train.calibration_records`, `evaluate_records` (ECE, Brier, Brier_top1), `ece_score(conf, correct, bins=15)` (common.py:944).
  - `fit_abstention_thresholds` gives per-bucket `min_confidence` cuts (README:1300).

## 5. Fine-tuning (notebook + laya.train)
- Data rows: `{state, questions, gold}` with `gold[qid]["probabilities"]` (soft labels). Keys are choice labels, "false"/"true" for noul, or "0".."k-1" for score. Rows sum to 1 after normalising (train.py:167-193).
- Alternative row form: `{state, questions, expected}` (hard label, optional `label_smoothing`), or CSV (train.py:317-433). JSONL via `read_jsonl` (train.py:436).
- Notebook pipeline: preprocesses with `items_from_rows(tok, rows, max_len, head_max_len)` and saves `train_items.pt` (cell 6). Trains with max_len=1024, head_max_len=256, gradient checkpointing on encoder and head, `max_tokens_per_batch` 4096 (cell 8).
- Hyperparameters (notebook cell 8; TrainConfig defaults at train.py:91-124):
  - EPOCHS 4; MICRO_BATCH 8; GRAD_ACCUM 4 on 2 GPUs, for an effective batch of 64 (single device: grad_accum 8).
  - AdamW with weight_decay 0.01; encoder LR 2.5e-5, head LR 1e-4.
  - CosineAnnealingLR with T_max = updates, eta_min 1e-6; grad clip 1.0; `GradScaler` + `autocast(float16)`.
- Loss: `rlcd_loss(logits, target, mask, qtype, sigma, samples=4, w_sph=0.75, w_rps=1.0)`.
  - Noise eps ~ N(0, σ²), projected to zero mean over valid options.
  - Advantage = reward minus the group mean, divided by std, using `proper_reward` (log score floored at -9.21, + w_sph·spherical, − w_rps·RPS for score).
  - Loss = −(adv·logp_gauss).mean() + `soft_ce_loss`. σ anneals linearly from 0.4 to 0.1 across epochs (train.py:499-523; common.py:897-923).
  - `loss="soft-ce"` is available (train.py:7-10).
- Calibration slice: `split_calibration(items, calib_max=400, calib_frac=0.1, seed=20260922)` is held out before training. Temperatures are fitted after training; `temperature_by_options` is dropped and refitted (cell 8).
- Checkpoint: `save_checkpoint` writes `model.safetensors` (**fp16**), `encoder/config.json`, `tokenizer/`, and `rl_agent_config.json` (train.py:590-602). The notebook keeps a rolling `checkpoint_latest/` each epoch. Load with `laya.Agent(dir)` or `laya.load(dir)`.
- One-call API: `laya.train.finetune(data, model_dir, output_dir, TrainConfig(...), device="auto")` (train.py:989-997). `TrainConfig.shuffle_options` and `option_layout="parallel"` reduce position bias (README:1559-1590).

## 6. ONNX / NoulXP
- `scripts/export_onnx.py`: `TRACE_BATCH=2`, so the batch axis stays dynamic. Opset 18, or 17 on old torch. `verify_batch_dynamic` checks probabilities against PyTorch at atol 1e-3. `--quantize` writes an INT8 copy, which "trades real accuracy" (export_onnx.py:62-127,253-280; docs/reference/agent.md:16-36).
- The graph returns **raw logits**. Temperatures stay as config data; `ONNXAgent` applies them and "checks its temperatures and option layout at load" (README:319). This lines up with NoulXP's "temperatures as data".
- UNVERIFIED: any NoulXP-related code or docs in laya. None in the README or model card I read; no full-repo search done.

## 7. Throughput / latency (published)
- T4, `laya`, per call: 1 question 39.5 ms; 5 → 84.5 ms; 10 → 158.6 ms; 50 → 771 ms (HF README:370-375).
- 4 questions about a short email:
  - CPU (Intel Mac Pro, 28 threads): 453 ms.
  - MPS (Radeon Pro Vega II): 146 ms.
  - Fastest CPU setting is about `OMP_NUM_THREADS=16` (README:566-577).
- RTX 5060 Ti: about 10 ms per decision one at a time, about 1 ms batched (README:1097-1099).
- `Router(preload=True)` CPU: 193–464 ms (README:893).

## Gotchas / contradictions
- SPEC says "laya.Agent options compile=True/fast=True". True, but plain `laya.Agent()` is now vega. Always name the checkpoint (agent.py:510-546).
- SPEC (frogger recipe) says bf16. Notebook and `laya.train` train in **fp16** autocast (cell 8; train.py:642). bf16 is the inference `amp_dtype` on CUDA cc>=8 (README:1270).
- "ONE forward pass": each question is a separate row of up to 512 tokens. One `choice` question = 1 row; rows are batched, not shared (common.py:157-205).
- Position bias: per-slot logits for identical options span +1.68 to -1.91 (README:1527-1530). This matters for left/right/jump/duck/stay. The parallel layout fixes it but blocks ONNX, `fast` and `compile` (README:1589-1590).
- `noul` can follow its false/true labels instead of the state on the English checkpoint (#156, README:1916-1942). Use `choice` for actions.
- Base checkpoints are near chance zero-shot on typed-decisions, 0.362 (README:1826-1829). Expect weak zero-shot Laya baselines.
- Runtime claim conflict:
  - README: "4-5 hours for 4 epochs over ~30k questions" on 2xT4 (README:1995).
  - Notebook markdown: "~4 to 6 minutes" (cell 9).
  - Hub config: 1.96 h, 7313 updates, 1 epoch (rl_agent_config.json:26-32).
- `fast=True` and `compile=True` give no CPU/MPS speedup: TileLang falls back to stock off CUDA (README:1193).
- Requirement conflict: pyproject floors are torch>=2.0 / transformers>=4.48, but README cites transformers 5.x / torch 2.14.
- Calibration items come from the training distribution. README warns to evaluate on separate held-out data (README:1989-1991).

## Open questions
- `laya-train` CLI flags (`laya/train_cli.py` not read): UNVERIFIED.
- `ONNXAgent` temperature source and file format (`laya/onnx_agent.py` not read): UNVERIFIED.
- Single-state latency for a ~150-token R2 state on M-series MPS and on a RunPod GPU: we need to measure it.
- Whether `shuffle_options=("choice",)` hurts accuracy on a 5-action task (README shows -0.022 on typed-decisions, README:1584-1586).
