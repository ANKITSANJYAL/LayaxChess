"""Closed-loop eval: a policy plays whole unseen levels (seeds from the reserved eval block);
death ends the level. Aggregates distance, coins, deaths (by cause and by tier) and latency."""

from __future__ import annotations

import statistics
from collections import Counter

from lanerunner.eval.realtime import play_level
from lanerunner.game.levels import generate_level
from lanerunner.game.rules import GameConfig
from lanerunner.obs.window import WindowPolicy


def _pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else float("nan")


def aggregate(per_level: list[dict], latencies_s: list[float]) -> dict:
    dist = [r["distance"] for r in per_level]
    coins = [r["coins"] for r in per_level]
    dead = [r for r in per_level if not r["alive"]]
    dec = sum(r["decisions"] for r in per_level)
    return {
        "n_levels": len(per_level),
        "distance_mean": statistics.mean(dist),
        "distance_sd": statistics.pstdev(dist),
        "coins_mean": statistics.mean(coins),
        "coins_sd": statistics.pstdev(coins),
        "death_rate": len(dead) / len(per_level),
        "deaths_by_cause": dict(Counter(r["death_cause"] for r in dead)),
        "deaths_by_tier": dict(Counter(r["death_tier"] for r in dead)),
        "deaths_by_mistake_tier": dict(Counter(str(r["mistake_tier"]) for r in dead)),
        "mistakes_stale": sum(r["mistake_stale"] for r in dead),
        "mistake_lag_mean": statistics.mean(
            [r["mistake_lag"] for r in dead if r["mistake_lag"] is not None] or [float("nan")]
        ),
        "lost_ticks_per_decision": sum(r["lost_ticks"] for r in per_level) / max(1, dec),
        "latency_ms_p50": 1000 * _pct(latencies_s, 0.5),
        "latency_ms_p95": 1000 * _pct(latencies_s, 0.95),
    }


def evaluate_closed_loop(
    inner,
    cfg: GameConfig,
    seeds: list[int],
    realtime: bool,
    latency_override_s: float | None = None,
    log=None,
) -> dict:
    wp = WindowPolicy(inner, cfg)
    per_level, lats = [], []
    for i, seed in enumerate(seeds):
        level = generate_level(seed, cfg)
        res = play_level(level, wp, cfg, realtime, latency_override_s)
        per_level.append(res.summary(level, cfg))
        lats += res.latencies_s
        if log is not None:
            log(f"  level {i + 1}/{len(seeds)} seed={seed} {per_level[-1]}")
    return {"summary": aggregate(per_level, lats), "levels": per_level}
