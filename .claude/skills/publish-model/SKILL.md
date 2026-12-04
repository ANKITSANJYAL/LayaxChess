---
name: publish-model
description: Prepare and publish the fine-tuned LaneRunner Laya model to the System One registry. Builds the model card and eval.json, validates NoulXP, dry-runs a private push, and does the real push only after an explicit "yes".
disable-model-invocation: true
argument-hint: <version, e.g. 0.1.0>
---
# Publish model (version $ARGUMENTS)

CLI facts come from `docs/notes/noulxp.md` and `docs/notes/systemone.md`. If a command or flag isn't there, send `researcher`. Never guess flags.

## 0. Preconditions
- Stage 7 is done: ONNX parity ≤1e-3 on 500 states, and NoulXP conformance passed (cite the run ids).
- `systemone` is installed and logged in (the user runs `systemone login` themselves).

## Layout (systemone reads eval.json only from a Studio-style run folder: docs/notes/systemone.md)
`dist/run/{run.json, eval.json, model/}`. `model/` = the NoulXP package (model.onnx, noulxp.json, ...) + README.md (card).

## 1. Model card → `dist/run/model/README.md` (HF front matter: license apache-2.0, base_model convaiinnovations/laya, tags)
Sections: summary · intended use · **"Toy game model" disclaimer** (not for real-world decisions) ·
input format (R2 JSON + question) · training data (synthetic, planner-labelled, DAgger) ·
licences (Laya Apache-2.0; our synthetic data and code under the project licence) ·
offline, closed-loop, real-time and calibration metrics (test and OOD, with run ids) ·
limitations and known failure modes · demo GIF · how to run (`noulxp serve`).

## 2. eval.json + run.json → `dist/run/`
eval.json: `{overall:{accuracy,ece,nll,brier,n}, latency_ms:{p50,p95}, dataset, split:"test"}`, built from the final metrics.json files; run.json: name, dataset_name, hyperparameters. Validate it with `python -m json.tool > /dev/null`.

## 3. NoulXP validation
`noulxp validate dist/run/model` and `noulxp check dist/run/model` must both pass (exit 0). Report whether it is badge-eligible (coverage).

## 4. Dry run
Make sure the repository exists as private first: `--private` only applies when push creates the repository. Before a real push, run `systemone create <ns>/<name> --private` (ask first).
`systemone push dist/run/model --repo <ns>/<name> --private --dry-run --version $ARGUMENTS --notes "<one line>"`
Show only a ≤15-line summary of the output.

## 5. Friction log
Append any confusing errors, missing docs or awkward steps to `docs/friction_log.md` (date, step, what happened, suggestion).

## 6. Ask
"Dry run OK. Push for real (private)? yes/no". Only on a literal **yes**, run the same command without `--dry-run` (keep `--private`).
Report the registry URL and record it in PROGRESS.md.
