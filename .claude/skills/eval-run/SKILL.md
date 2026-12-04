---
name: eval-run
description: Run the LaneRunner eval harness from a YAML config (offline, closed-loop and/or real-time) and print a compact metrics table. Use it to evaluate a policy or checkpoint. Argument: path to the eval config.
argument-hint: configs/eval/<name>.yaml
---
# Evaluation run

Config: `$ARGUMENTS`

1. Check that the config exists and that the harness entry point exists (`src/lanerunner/eval/run.py`, built in Stage 3).
   If it doesn't exist yet, say so and stop. Don't improvise an eval.
2. Run it with console output saved to a file:
   `uv run python -m lanerunner.eval.run --config $ARGUMENTS > /tmp/eval_console.txt 2>&1; echo exit=$?; tail -n 5 /tmp/eval_console.txt`
   The harness itself writes `runs/<id>/{config.yaml,log.txt,metrics.json,git_hash,figures/}`.
3. If the run failed or its log is over 50 lines, hand `runs/<id>/log.txt` to `log-digester`.
4. Print one compact markdown table from metrics.json, with one row per policy and only the columns relevant to the config:
   - offline: opt-rate, fatal-rate, acc, NLL, Brier, ECE15, sel-acc@0.9 (coverage)
   - closed-loop: mean±sd distance, coins, death rate (50 levels)
   - real-time: same columns, plus p50/p95 latency in ms
   Use `jq` or a ≤10-line Python snippet. Never cat the whole JSON.
5. List the figure paths (don't open them unless asked), then give a 2-line interpretation, including anything surprising or negative.
