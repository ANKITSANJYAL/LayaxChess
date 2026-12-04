# LaneRunner × Laya
Fine-tune the Laya decision model (ModernBERT-large; state + typed question in → one probability
per option out, one forward pass) to play LaneRunner, our headless 3-lane endless runner; then
calibrate, evaluate, export (ONNX → NoulXP) and publish.

Current state lives in PROGRESS.md. Read it first.
Full spec: docs/SPEC.md (read only the current stage's section). Verified API facts: docs/notes/*.md.

## Commands
- Setup: `uv sync -q --extra dev`  (Python 3.12; deps pinned in uv.lock; add deps with `uv add -q`)
- Fast tests: `uv run pytest -q -m "not slow" -x`
- All tests: `uv run pytest -q`
- Lint/format: `uv run ruff format . && uv run ruff check --fix .`

## Hard rules
1. One stage per session. Finish with the `stage-close` skill, then WAIT for "continue".
2. Smoke-test on CPU/MPS with tiny data before any GPU work.
3. Ask first before: starting RunPod ($15 cap, target ≤$6), any paid API call, any non-dry-run
   publish, installing plugins or new heavyweight deps.
4. Every run → runs/<YYYYmmdd-HHMMSS>_<name>/{config.yaml,log.txt,metrics.json,git_hash}.
   Seed everything; configs are YAML under configs/. No magic numbers in scripts.
5. Never invent an API (laya, noulxp, systemone, runpod). If it isn't in docs/notes/, send
   `researcher`.
6. Report honestly: failures and negative results go into the docs and PROGRESS.md.
7. Only the planner may see the hidden future. Model inputs (R1/R2) must use only the visible
   window, and a test must check this.
8. Mark any test that takes >1 s with `@pytest.mark.slow`; the fast suite must stay under 30 s
   (the Stop hook runs it).

## Output hygiene
- Never print whole datasets, logs, notebooks or big JSON. Use head/wc/pandas summaries, or `log-digester`.
- Scripts log to runs/<id>/log.txt. The console shows a compact summary every N steps; no tqdm when non-interactive.
- Quiet installs. Read large files by line range. Don't re-read a file you just edited.
- Edit files; don't rewrite them. Output over 50 lines goes to a file; show at most 20 lines.

## Layout (grows by stage)
src/lanerunner/{game,planner,render,data,eval,train,export}/ · configs/ · tests/ · docs/ ·
docs/notes/ (researcher output) · runs/ and vendor/ (gitignored)
