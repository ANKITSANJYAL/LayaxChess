"""Latency / throughput benchmark: `python -m lanerunner.eval.latency --config <yaml>`.

For each configured policy (laya on a device, the planner, the heuristic) on real test windows:
- latency: `act(window)` one state at a time (batch 1, what real-time play needs): p50/p95/mean;
- throughput: `probs_batch` at the configured batch size (offline labelling), decisions/s.
Cost per 1M decisions = $/h / 3600 / (decisions/s) * 1e6, only where the config gives a $/h
(rented GPU); local hardware gets hours per 1M decisions instead.
"""

from __future__ import annotations

import argparse
import platform
import random
import statistics
import time

import numpy as np

from lanerunner.data.build import game_for
from lanerunner.eval.offline import load_records
from lanerunner.eval.policies import make_policy
from lanerunner.game.rules import REPO_ROOT
from lanerunner.obs.window import Window
from lanerunner.runlog import Run, load_yaml


def _pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def bench(pol, windows: list[Window], conf: dict, batch_size: int | None) -> dict:
    for w in windows[: conf["warmup"]]:
        pol.act(w)
    lat = []
    for w in windows[: conf["n_latency"]]:
        t0 = time.perf_counter()
        pol.act(w)
        lat.append(time.perf_counter() - t0)
    out = {
        "latency_ms_p50": 1000 * _pct(lat, 0.5),
        "latency_ms_p95": 1000 * _pct(lat, 0.95),
        "latency_ms_mean": 1000 * statistics.mean(lat),
        "serial_decisions_per_s": 1.0 / statistics.mean(lat),
    }
    if batch_size:
        tw = windows[: conf["n_throughput"]]
        pol.probs_batch(tw[:batch_size])  # warm the batched shape
        t0 = time.perf_counter()
        pol.probs_batch(tw)
        out["batch_size"] = batch_size
        out["batched_decisions_per_s"] = len(tw) / (time.perf_counter() - t0)
    return out


def costs(m: dict, usd_per_h: float | None) -> dict:
    out = {}
    for key, rate in (("serial", "serial_decisions_per_s"), ("batched", "batched_decisions_per_s")):
        if rate not in m:
            continue
        hours = 1e6 / m[rate] / 3600
        out[f"{key}_hours_per_1M"] = hours
        if usd_per_h is not None:
            out[f"{key}_usd_per_1M"] = hours * usd_per_h
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    conf = load_yaml(ap.parse_args().config)
    random.seed(conf["seed"])
    np.random.seed(conf["seed"])
    run = Run(conf["name"], conf)
    data_conf = load_yaml(REPO_ROOT / conf["data_config"])
    _, cfg = game_for(data_conf, conf["split"])
    n = max(conf["n_latency"] + conf["warmup"], conf["n_throughput"])
    recs = load_records(REPO_ROOT / conf["data_run"] / "data", conf["split"], n)
    windows = [Window.from_dict(r["window"]) for r in recs]
    import torch  # report the thread count the CPU numbers were taken with

    metrics: dict = {
        "host": {
            "machine": platform.machine(),
            "processor": platform.processor(),
            "torch_threads": torch.get_num_threads(),
            "cuda": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "policies": {},
    }
    for spec in conf["policies"]:
        name = spec["name"]
        pspec = {k: v for k, v in spec.items() if k not in ("usd_per_h",)}
        t0 = time.perf_counter()
        try:  # on a paid pod, one failing variant (e.g. a missing kernel) must not end the run
            pol = make_policy(pspec, cfg)
            load_s = time.perf_counter() - t0
            m = bench(pol, windows, conf, spec.get("batch_size"))
        except Exception as e:  # noqa: BLE001 - recorded in metrics.json and reported
            metrics["policies"][name] = {"error": f"{type(e).__name__}: {e}"[:500]}
            run.log(f"{name}: FAILED {metrics['policies'][name]['error']}", True)
            run.save_metrics(metrics)
            continue
        m["load_s"] = load_s
        m.update(costs(m, spec.get("usd_per_h")))
        metrics["policies"][name] = m
        bt = m.get("batched_decisions_per_s", float("nan"))
        run.log(
            f"{name}: p50={m['latency_ms_p50']:.2f}ms p95={m['latency_ms_p95']:.2f}ms "
            f"serial={m['serial_decisions_per_s']:.1f}/s batched={bt:.1f}/s load={load_s:.1f}s",
            True,
        )
        run.save_metrics(metrics)
        del pol
    run.log(f"run dir: {run.dir.relative_to(REPO_ROOT)}", True)
    run.close()


if __name__ == "__main__":
    main()
