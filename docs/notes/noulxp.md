# NoulXP (packaging standard): research notes

Sources:
- https://github.com/systemonemodels/noulxp, cloned to vendor/noulxp at commit 098a8191c3e4e1f14e5e6cf418bfbbbd4a5acc10, read 2026-12-04.
  Package `noulxp` 0.5.0, Apache-2.0, Python >=3.11 (vendor/noulxp/pyproject.toml:6-12).
- Standard version 0.2: vendor/noulxp/SPEC.md:1-9.
- Directory listings came from the GitHub tree pages for /schemas, /src/noulxp, /src/noulxp/export and /src/noulxp/native (read 2026-12-04).

## TL;DR
- Install the runtime with `pip install "noulxp[onnx]"`. The converters need `"noulxp[export,laya]"`, which pins `laya==0.3.5` (README.md:94-98; pyproject.toml:31-42).
- An encoder-markers package holds noulxp.json, model.onnx (with model.safetensors as external data), tokenizer.json, template.json, calibration.json and conformance.jsonl (SPEC.md:175-185).
- `noulxp export laya CKPT OUT` builds the whole package from a Laya checkpoint: graph, template and calibration (cli.py:3; export/laya.py:172-251).
- Conformance rule: max|dp| ≤ 0.01, and the engine's top option equals the expected one or is within 0.001 of the expected maximum. Check it with `noulxp check PKG`, which runs on the CPU (SPEC.md:641-649; cli.py:443-462).
- `noulxp serve PKG` listens on 127.0.0.1:8790 and answers POST /v1/systemone, GET /v1/models and GET /healthz (README.md:143-151; SPEC.md:679-683).
- `noulxp mcp PKG` serves MCP on stdio. With one model the tool is called `decide` (SPEC.md:746-753).
- Converted Laya (ModernBERT-large) packages are in vendor/noulxp/validation/laya-*, without weights. All three pass at level 2.
- Tokenisation happens at serve time from the package's tokenizer.json with add_special_tokens=false. Special tokens are placed by id (SPEC.md:264-268).

## Install
- Extras (pyproject.toml:31-42):
  - `onnx`: onnxruntime>=1.20.
  - `export`: torch>=2.6, transformers>=5.2, safetensors, onnx>=1.17, onnxscript>=0.5, onnx-ir.
  - `laya`: laya==0.3.5.
- The console script is `noulxp = noulxp.cli:main` (pyproject.toml:48-49).
- `noulxp info` lists the machine's backends (README.md:130).

## Package layout and noulxp.json
- A file entry is `{"path","sha256"}`. Paths are relative and may not contain `..`, `\` or `:`. An engine reads only the files the manifest names (SPEC.md:206-209).
- Required manifest fields: standard, name, profile, weights, tokenizer, calibration, limits (schemas/noulxp.schema.json:7).
- For encoder-markers, `template` is also required and weights.format must be "onnx" (schema:59-64).
- `weights.opset` must be ≥17 (schema:96).
- `conformance.tolerance` has fixed values: max_abs_dp 0.01 and tie_margin 0.001 (schema:46-52).
- Real example: validation/laya-typed-decisions/odxp.json:1-86.
  - Opset 18.
  - Limits: max_tokens 1024, max_options 20, max_levels 10, max_option_tokens 48.
  - Confidence: entropy for choice and score, max-probability for noul.

## ONNX graph (SPEC.md:312-330)
| name | dtype | shape |
|---|---|---|
| input_ids | int64 | [batch, tokens] |
| attention_mask | int64 | [batch, tokens] |
| marker_positions | int64 | [batch, options] |
| marker_mask | bool | [batch, options] |
| question_type | int64 | [batch] |
| option_logits (output) | float32 | [batch, options] |
- The dynamic dimensions must be named exactly `batch`, `tokens` and `options`.
- Rows are right-padded with the pad token. A padded option slot has position 0 and mask false.
- Opset: the spec requires ≥17 (SPEC.md:219). The exporter's `--opset` accepts only 18 or 23 and defaults to 18 (cli.py:377-384).
- Weights are not copied: the ONNX initializers point into model.safetensors (SPEC.md:219-227).
- For a custom torch module, use `noulxp.export.onnx_graph.export_graph` (README.md:279-284).
- The exporter compares the ONNX output against torch itself (`compare_with_torch`, export/laya.py:214).

## template.json (schemas/template.schema.json:7)
Required keys: standard, profile, special_tokens{marker,pad}, question_type_ids, layout, head, options, budgets{total,head,option}, truncation.

The exact Laya file (validation/laya-typed-decisions/template.json:1-69), condensed:

    {"standard":"odxp/0.1","profile":"encoder-markers",
     "special_tokens":{"cls":"[CLS]","sep":"[SEP]","marker":"[MASK]","pad":"[PAD]"},
     "question_type_ids":{"choice":0,"score":1,"noul":2},
     "layout":[{"token":"cls"},{"part":"head"},{"token":"sep"},{"part":"options"},
               {"token":"sep"},{"part":"state"},{"token":"sep"}],
     "head":"{type} question: {instructions}",
     "options":{"prefix":" ","choice":{"described":"{name}: {description}","bare":"{name}"},
       "score":{"described":"level {index}: {description}"},
       "noul":{"false":{"described":"false: {description}","bare":"false: no, the statement does not hold"},
               "true":{"described":"true: {description}","bare":"true: yes, the statement holds"}}},
     "budgets":{"total":1024,"head":256,"option":48,"reserve":16,"option_floor":4,"head_floor":8},
     "truncation":"truncate-state","reserved_text":"replace"}

- New packages must write `noulxp/0.1`, not `odxp` (SPEC.md:249-258).
- The exporter takes budgets.total and budgets.head from `max_len` and `head_max_len` in rl_agent_config.json, defaulting to 512 and 192 (export/laya.py:86-93).
- `limits.max_tokens` must equal `budgets.total` (SPEC.md:211-213).
- The input-construction algorithm is at SPEC.md:286-310. It reproduces `laya.common.build_sequence` token for token.

## calibration.json: temperatures as data (SPEC.md:505-521; schemas/calibration.schema.json)
    {"standard":"noulxp/0.1",
     "temperature":{"choice":1.01,"score":1.04,"noul":1.06},
     "by_option_count":[{"type":"choice","min":3,"max":5,"temperature":1.76},
                        {"type":"choice","min":11,"max":null,"temperature":0.5}],
     "source":{...}}
- Lookup order: the first matching by_option_count entry, then the type's temperature, then 1. Every temperature must be > 0 (schema:32).
- Laya clamps temperatures to [0.5, 5.0], and the converter writes the clamped values (export/laya.py:38-52).
- Laya's option-count buckets are 2, 3-5, 6-10 and 11+ (export/laya.py:40). LaneRunner's 5 options fall in the choice 3-5 bucket.
- Readout: p = softmax(z/T), computed in float64 (SPEC.md:334-335).
- To refit without touching the package: `noulxp calibrate PKG labelled.jsonl --test held.jsonl --out cal.json`, then `noulxp serve PKG --calibration cal.json` (README.md:193-195). The output file must be written outside the package (cli.py:326-331).

## Conformance file and rule
- conformance.jsonl has one case per line: `{"id","tags":["lang:en"],"request":{...},"expected":{qid:{"type","probabilities":{key:p}}}}`.
  - A refused request has `"error":{"type","message"}` instead of `expected`.
  - Noul answers are recorded as {"false","true"} (SPEC.md:604-615; schemas/conformance-case.schema.json).
- The file must be generated by the native runtime on a CPU (SPEC.md:619-622).
- The default request set is src/noulxp/data/requests-0.1.jsonl: 52 requests and 91 questions.
- Coverage minimum for a custom set (SPEC.md:626-630):
  - at least 40 cases and at least 5 questions of each type;
  - choice questions with every option count from 2 to 10, plus one with more than 10;
  - at least 3 languages;
  - at least one state of 2000 or more characters.
- A case passes when (SPEC.md:641-649):
  - the option keys are the same, in the same order;
  - max|dp| ≤ 0.01;
  - the engine's top option equals the expected one or is within 0.001 of the expected maximum;
  - refusals match.
- Level 2 ("NoulXP compatible") means the reference runtime passes on CPU (SPEC.md:660).
- EXACT commands (cli.py:5-7; README.md:253-259):

      noulxp export laya CKPT_DIR packages/lanerunner
      noulxp conformance generate packages/lanerunner --native CKPT_DIR --runtime laya
      noulxp check packages/lanerunner      # --device defaults to cpu; writes PKG/check-cpu.json
      noulxp validate packages/lanerunner   # schemas, parsers, coverage, hashes

- `check` exits 1 on FAIL. When every case passes but coverage is short, it prints "PASS (coverage below the minimum: not badge-eligible)" (cli.py:164-168).
- More flags (cli.py:432-462):
  - `generate`: `--requests FILE`, `--limit N`, `--threads 4`.
  - `check`: `--report PATH`, `--no-hashes`, `--precision fast|exact`.
- `--runtime laya` calls `laya.load(ckpt, device="cpu").system_one` (native/__init__.py:67-82).
- `export laya` reads CKPT/rl_agent_config.json, CKPT/encoder/, CKPT/model.safetensors and the tokenizer config for the cls/sep/mask/pad tokens (export/laya.py:132-191).

## noulxp serve (cli.py:480-514; SPEC.md:672-741)
- Usage:

      noulxp serve PKG... [--host 127.0.0.1] [--port 8790] [--device auto]
        [--token T | NOULXP_TOKEN] [--no-auth] [--cors ORIGIN] [--check] [--quiet]
        [--precision fast|exact] [--calibration F] [--batch 32]

- To listen on anything other than loopback, the server needs a token; clients send `Authorization: Bearer ...` (README.md:151-153).
- Every response carries the header `NoulXP-Version: 0.2` (SPEC.md:687-688).
- Sample request (format from README.md:143-148):

      curl -s localhost:8790/v1/systemone -H 'content-type: application/json' -d '{
        "model": "<id from /v1/models>", "state": "{\"lane\":1,\"next\":[...]}",
        "questions": {"action": {"type": "choice", "instructions": "Best action?",
          "criteria": ["left","right","jump","duck","stay"]}}}'

- `model` may be left out only when the server holds a single model (SPEC.md:693-695).
- Response (SPEC.md:148-156, 699-700):

      {"answers":{"action":{"type":"choice","choice":k,"probabilities":{k:p},"confidence":c}},
       "usage":{"input_tokens":n,"output_tokens":0},"model":id,"latency_ms"?}

  Probabilities are rounded to 4 decimals.
- Errors are `{"error":{"type","message"}}` with status 400, 401, 404, 411, 413, 422 (request_refused), 503 or 500 (SPEC.md:719-731).
- `--check` runs the conformance file at startup and reports the result in /v1/models (README.md:153-154).

## noulxp mcp (cli.py:516-533; SPEC.md:743-781; README.md:224-241)
- Usage: `noulxp mcp PKG... [--device] [--threads] [--check] [--precision] [--calibration]`. Transport: stdio.
- One model gives a tool named `decide`; several models give `decide_<id>`.
- The tool's inputSchema is the request schema. Annotations: readOnlyHint true, openWorldHint false.
- Client config: `{"command":"noulxp","args":["mcp","/path/to/pkg"]}`.

## Laya / ModernBERT examples and tokenisation
- validation/ holds three converted Laya packages: laya-typed-decisions, laya-main and laya-multilingual.
  - Their encoder is `answerdotai/ModernBERT-large` (odxp.json:45).
  - Each passes 52/52 cases on CPU with max|dp| ≈ 5e-5 (VALIDATION.md:47-49).
  - The weights are not included (VALIDATION.md:8-9).
- At serve time, text is tokenised as follows (SPEC.md:264-268, 288-290):
  - the engine loads tokenizer.json with HF `tokenizers`;
  - each piece is encoded with add_special_tokens=false;
  - special tokens are placed by id;
  - with `reserved_text: replace`, any "[MASK]" in a request becomes a space.

## Gotchas / contradictions
- Our docs/SPEC.md says "same decisions". The real rule also allows a near-tie (within 0.001 of the expected maximum) and requires refusals to match (SPEC.md:645-647).
- `noulxp check` compares against what the native runtime answered. Our own ≤1e-3 ONNX-vs-PyTorch parity test is a separate check. The exporter runs its own comparison against torch (laya.py:214).
- Our fine-tune must keep Laya's checkpoint layout and load with `laya.load`. Otherwise neither `export laya` nor `--runtime laya` works, and we would need a new adapter in src/noulxp/native/, which means a fork (README.md:292-295).
- The default request set is generic, not LaneRunner states. A LaneRunner-only set, with only 5-option choice questions, fails the coverage minimum. It can pass but won't be badge-eligible.
- Opset: the spec says ≥17, but the CLI offers only 18 or 23.
- noulxp needs Python ≥3.11; our 3.12 is fine. The `laya` extra pins laya 0.3.5, which may differ from the version we train with.
- The validation packages use the old names (`odxp.json`, `odxp/0.1`). New tools must write `noulxp.json` and `noulxp/0.1` (SPEC.md:254-258).

- VERIFIED by our Stage 4 spike (2026-12-04, runs/20261204-155758_smoke_mps checkpoint): export + generate +
  validate pass; `check` = 51/52, the one FAIL is r51 (`empty-instructions`, requests-0.1 line 51). laya 0.5.12
  refuses empty `instructions` (ValueError); the noulxp 0.5.0 ONNX runtime answers it. A runtime-version rule,
  not the weights. Stage 7 must resolve it (custom request set without r51, or an upstream fix).

## Open questions
- Does a fine-tune from the Kaggle notebook save rl_agent_config.json plus encoder/ in the layout `laya.load` expects? UNVERIFIED: I did not read laya's source.
- Laya's head renders as "choice question: ...". Do our R1 and R2 JSON states fit within budgets.total? That depends on the checkpoint's `max_len`.
