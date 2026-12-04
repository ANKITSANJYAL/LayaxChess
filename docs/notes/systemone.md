# systemone (registry CLI, PyPI `systemonemodels`): research notes

Sources:
- https://systemonemodels.ai/docs/sdk (WebFetch, read 2026-12-04).
- https://pypi.org/pypi/systemonemodels/json, read 2026-12-04. Version 0.7.1, uploaded 2026-10-07, license_expression Apache-2.0. The HTML page failed to load.
- https://github.com/systemonemodels/systemonemodels-sdk, cloned to vendor/systemonemodels-sdk at commit 48a0c905ee6b7690e60bdafede38fe99afaa47cd, read 2026-12-04. Version 0.7.1, Python >=3.10 (pyproject.toml:5-11).

## TL;DR
- Install with `pip install systemonemodels`. The command is `systemone` (`systemone.cli:app`, built with Typer) (README.md:13-18; pyproject.toml:53-54).
- Auth: `systemone login` uses a browser device code. For CI, use `--token` or `SYSTEMONE_TOKEN=s1_pat_...`. The token is stored with mode 0600 in `$SYSTEMONE_HOME`, by default `~/.config/systemone/config.json` (cli.py:83-152; config.py:43-49, 72-73).
- Push flags, all from the code: `--repo/-r`, `--namespace/-n`, `--version`, `--variant`, `--manifest`, `--readme`, `--license`, `--notes`, `--private`, `--all`, `--yes/-y`, `--dry-run` (cli.py:890-931).
- `--private` only applies when push creates the repository. Versions are immutable.
- `--dry-run` works without signing in. A real push checks whoami first. Publishing is blocked until your email is verified (cli.py:955-963, 222-223).
- The model card is the folder's README.md. Its HF front matter supplies license, tags and base_model (inspect.py:132-151, 364-395).
- `eval.json` is read only from a Studio run folder: the model folder's parent, which must contain run.json. Fields read: overall.accuracy, overall.ece, latency_ms.p50 and latency_ms.p95 (inspect.py:198-262, 399).
- `systemone validate systemone.yaml` checks a manifest against the registry without publishing (cli.py:326-342).

## Install / config
- `pip install systemonemodels`, Python ≥3.10. Dependencies: httpx, pyyaml, rich, typer (pyproject.toml:39-44).
- Environment variables (README.md:219-225):
  - `SYSTEMONE_TOKEN`: overrides the stored login.
  - `SYSTEMONE_API_KEY`: used only by `decide`, never for registry calls.
  - `SYSTEMONE_ENDPOINT`: defaults to https://api.systemonemodels.ai (config.py:17).
  - `SYSTEMONE_HOME` and `SYSTEMONE_CACHE`: where the login and the cache live.

## Commands (signatures from the code)
- `login [--token T] [--paste] [--browser/--no-browser] [--endpoint URL]`. Without a TTY it fails unless you pass --token (cli.py:83-122).
- `logout` revokes the stored token on the server. `whoami` shows the signed-in account (cli.py:184-223).
- `search [QUERY] [--capability ..] [--architecture ..] [--license ..] [--sort relevance|recent|stars|downloads|accuracy|latency] [--limit 20]` (cli.py:226-236).
- `show ns/name` (cli.py:279).
- `pull ns/name [--dest/-d DIR] [--version V] [--variant FOLDER]` (cli.py:345-353).
- `create ns/name [--private]` (cli.py:392-396).
- `cache info` and `cache clear [--yes]` (cli.py:757-771).
- `run noulxp <repo|folder-with-noulxp.json> [--checkpoint] [--request F | --state S --questions JSON] [--device auto] [--threads] [--update] [--json]` (cli.py:570-601).

## push (cli.py:890-1049)
    systemone push [SOURCE=.] [--repo/-r ns/name] [--namespace/-n ORG] [--version V]
      [--variant FOLDER] [--manifest systemone.yaml] [--readme README.md]
      [--license apache-2.0|mit|...] [--notes TEXT] [--private] [--all] [--yes/-y] [--dry-run]
- `--version` defaults to the next minor version, starting at 0.1.0. Pushing a version that already exists fails with "versions cannot be replaced" (cli.py:1023-1031).
- `--private` help text: "Create new repositories private." (cli.py:926). It is passed to create_model only when the repository does not exist yet (cli.py:839-841).
- `--dry-run` help text: "Show the plan and stop." It prints the manifests, cards and files (README.md:96-97).
- Passing `--repo` or `--yes` skips the confirmation prompt (README.md:94-95).
- The manifest is validated on the server before anything is uploaded (cli.py:833-837).
- The docs page lists the same flags. The code defines no others.

## Expected package layout
- A folder is a model if it directly contains any of the following (discover.py:7-10, 26-30, 94-121):
  - `model.onnx` or `model.safetensors`;
  - a file ending in .safetensors, .gguf, .pt, .pth, .ckpt, .tflite or .onnx;
  - a `.mlpackage` directory.
- Discovery skips datasets/, .venv, build, dist and site-packages, among others, and searches at most 6 levels deep (discover.py:31-52).
- A single model keeps its files at the top of the repository. Variants go in one folder each, inside one version (README.md:69-72).
- Files that inspect.py reads (inspect.py:329-333):
  - `questions.json`, `{qid:{"type":..}}`: sets the capabilities; the default is ["choice"].
  - `rl_agent_config.json`: base_model from fine_tuned.base_model, and architecture "laya".
  - `export.json`: target, precision, test.accuracy_exported, ms_per_decision_cpu.
  - the parent folder's `run.json`: name, dataset_name, hyperparameters.
- A NoulXP package folder contains model.onnx, so push discovers it with framework "onnx".

## Inferred manifest (systemone.yaml; inspect.py:416-448)
- Fields:
  - spec_version "0.1", model, namespace, category "system-one";
  - architecture (default "laya") and license (default apache-2.0);
  - summary, base_model, base_model_source;
  - capabilities and tags (at most 20);
  - runtime{framework, hardware};
  - evaluation{suite, decision_accuracy, calibration_error, median_latency_ms, p95_latency_ms}.
- Accepted licence values: apache-2.0, mit, bsd-2-clause, bsd-3-clause, gpl-3.0, agpl-3.0, lgpl-3.0, mpl-2.0, cc-by-4.0, cc-by-sa-4.0, cc-by-nc-4.0, cc0-1.0, openrail, proprietary, other. Anything else is published as "other", with the name kept in license_name (inspect.py:45-63, 187-195).
- The full manifest spec is at https://systemonemodels.ai/docs/manifest. I did not read it.

## Model card
- The card is the folder's README.md, or the file passed with `--readme`. Its YAML front matter is stripped from the body.
- Fields read from the front matter: license, license_name, tags, base_model (the first one if it is a list) and library_name (inspect.py:132-151, 364-395).
- Without a README, a card is generated from the evaluation, questions and variants (README.md:82-84).

## eval.json (inspect.py:213-262)
    {"overall": {"accuracy": 0.93, "ece": 0.03, "nll": .., "brier": .., "accuracy_ci95": [lo, hi], "n": 500},
     "latency_ms": {"p50": 12.0, "p95": 20.0}, "dataset": "name", "split": "test"}
- These map to the manifest's decision_accuracy, calibration_error, median_latency_ms and p95_latency_ms. Accuracy and ECE must be in [0, 1].
- `comparison.json` (base.overall; paired.overall.fixed/broken) only feeds the generated card.
- eval.json must be at `<run>/eval.json`, where `<run>` is the model folder's parent and contains run.json (inspect.py:198-210, 399).
- If `export.json` exists, its numbers replace eval.json's (inspect.py:406-408).

## Auth mechanism
- Device flow: the CLI shows a one-time code, and you approve it on the website's device page (cli.py:125-147). The docs page calls it an "eight-letter code" and names systemonemodels.ai/device.
- Token format: `s1_pat_...`. Create tokens at systemonemodels.ai/settings/tokens (README.md:31).
- The login is stored in config.json with mode 0600 (cli.py:150-152).
- UNVERIFIED: the HTTP header format the client sends (I did not read client.py).

## Gotchas / contradictions
- Our docs/SPEC.md says push supports --private. It does, but only when push creates the repository. Run `systemone create ns/name --private` first, or make sure push is the call that creates it.
- `login` also has `--paste` and `--endpoint`, which the PyPI and docs summaries don't mention.
- The inferred manifest has no `runtime.standard: noulxp/0.1` or `runtime.package` (compare noulxp SPEC.md:236-242). To link our NoulXP package, we need to pass our own `--manifest`. UNVERIFIED: whether the registry's validator accepts those fields.
- Our runs/<ts>/{config,log,metrics.json,git_hash} folders have no run.json or eval.json, so push will not fill in the evaluation. Either write a Studio-style run.json and eval.json, or pass `--manifest`.
- The registry client needs Python ≥3.10 and NoulXP needs ≥3.11, so our 3.12 works for both.

## Open questions
- What is the schema of the manifest's `evaluation` block, and is it required? See https://systemonemodels.ai/docs/manifest (not read).
- Does the registry run `noulxp check`, or show a NoulXP-compatible badge, for pushed packages? UNVERIFIED.
