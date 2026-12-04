"""Eval entry point: `python -m lanerunner.eval.run --config configs/eval/<name>.yaml`.

Writes runs/<id>/{config.yaml,log.txt,metrics.json,git_hash,figures/}. Sections (offline,
closed_loop, realtime) run only if present in the config; each policy is built once.
"""

from __future__ import annotations

import argparse
import random
import time

import numpy as np

from lanerunner.data.build import game_for
from lanerunner.eval.closed_loop import evaluate_closed_loop
from lanerunner.eval.figures import reliability_figure
from lanerunner.eval.offline import evaluate_offline, load_records
from lanerunner.eval.policies import make_policy
from lanerunner.game.rules import REPO_ROOT
from lanerunner.runlog import Run, load_yaml


def _seeds(game: dict) -> list[int]:
    return list(range(game["seed_start"], game["seed_start"] + game["n_levels"]))


def _short(m: dict) -> str:
    keys = ("opt", "fatal", "acc", "nll", "brier", "ece")
    return " ".join(f"{k}={m[k]:.3f}" for k in keys)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    conf = load_yaml(ap.parse_args().config)
    random.seed(conf["seed"])
    np.random.seed(conf["seed"])
    data_conf = load_yaml(REPO_ROOT / conf["data_config"])
    run = Run(conf["name"], conf)
    data_dir = REPO_ROOT / conf["data_run"] / "data"
    metrics: dict = {"policies": {}}
    for spec in conf["policies"]:
        name = spec["name"]
        only = spec.get("sections")  # optional: restrict a slow policy to some sections
        pm: dict = {}
        metrics["policies"][name] = pm
        # a policy depends on the game config (question text, physics): build one per game
        if "offline" in conf and (only is None or "offline" in only):
            oc = conf["offline"]
            pm["offline"] = {}
            for split in oc["splits"]:
                _, cfg = game_for(data_conf, split)
                pol = make_policy(spec, cfg)
                recs = load_records(data_dir, split, oc.get("limit"))
                t0 = time.perf_counter()
                m = evaluate_offline(pol, recs, oc, data_conf)
                pm["offline"][split] = m
                dt = time.perf_counter() - t0
                run.log(
                    f"{name} offline/{split} n={len(recs)} {_short(m['all'])} ({dt:.1f}s)", True
                )
        for section in ("closed_loop", "realtime"):
            if section not in conf or (only is not None and section not in only):
                continue
            sc = conf[section]
            pm[section] = {}
            for gname, game in sc["games"].items():
                _, cfg = game_for(data_conf, game["split_like"])
                pol = make_policy(spec, cfg)
                t0 = time.perf_counter()
                r = evaluate_closed_loop(
                    pol,
                    cfg,
                    _seeds(game),
                    realtime=section == "realtime",
                    latency_override_s=spec.get("latency_override_s"),
                    log=run.log,
                )
                pm[section][gname] = r
                s = r["summary"]
                run.log(
                    f"{name} {section}/{gname} dist={s['distance_mean']:.1f}±{s['distance_sd']:.1f}"
                    f" coins={s['coins_mean']:.1f} death={s['death_rate']:.2f}"
                    f" p50={s['latency_ms_p50']:.2f}ms ({time.perf_counter() - t0:.1f}s)",
                    True,
                )
        run.save_metrics(metrics)  # save after each policy, so a crash keeps finished work
    if "offline" in conf:
        fig_dir = run.dir / "figures"
        fig_dir.mkdir(exist_ok=True)
        for split in conf["offline"]["splits"]:
            per = {
                n: m["offline"][split]["all"]
                for n, m in metrics["policies"].items()
                if split in m.get("offline", {})
            }
            path = reliability_figure(per, split, fig_dir / f"reliability_{split}.png")
            run.log(f"figure: {path.relative_to(REPO_ROOT)}", True)
    run.log(f"run dir: {run.dir.relative_to(REPO_ROOT)}", True)
    run.close()


if __name__ == "__main__":
    main()
