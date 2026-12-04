"""Build the Stage-2 dataset: rollouts per split -> records + laya JSONL per representation.

    uv run python -m lanerunner.data.build --config configs/data/stage2.yaml

Writes runs/<id>/data/{split}.records.jsonl and {split}.{rep}.jsonl, plus metrics.json.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

from lanerunner.data.items import build_row
from lanerunner.data.rollout import TIERS, rollout_level
from lanerunner.game.rules import ACTION_NAMES, REPO_ROOT, GameConfig
from lanerunner.obs.encode import QUESTION_ID
from lanerunner.obs.tokens import head_tokens, load_tokenizer
from lanerunner.runlog import Run, load_yaml


def seed_ranges(conf: dict[str, Any]) -> dict[str, tuple[int, int]]:
    """[start, start + size) per split and reserved block; raises on overlap or overflow."""
    size = conf["seed_range_size"]
    out = {k: (v["seed_start"], v["seed_start"] + size) for k, v in conf["splits"].items()}
    for k, v in conf["splits"].items():
        if v["n_levels"] > size:
            raise ValueError(f"split {k}: n_levels {v['n_levels']} > seed_range_size {size}")
    out |= {k: (s, s + size) for k, s in conf["reserved_seed_starts"].items()}
    spans = sorted(out.items(), key=lambda kv: kv[1])
    for (a, (_, a_end)), (b, (b_start, _)) in zip(spans, spans[1:], strict=False):
        if b_start < a_end:
            raise ValueError(f"seed ranges overlap: {a} and {b}")
    return out


def game_for(conf: dict[str, Any], split: str) -> tuple[dict[str, Any], GameConfig]:
    ov = dict(conf["in_dist_overrides"])
    if conf["splits"][split]["ood"]:
        ov |= conf["ood_overrides"]
    return ov, GameConfig.from_yaml(REPO_ROOT / conf["game_config"], ov)


def _job(args: tuple) -> tuple[list[dict], dict]:
    seed, game_path, ov, eps, keep, pseed, split = args
    cfg = GameConfig.from_yaml(REPO_ROOT / game_path, ov)
    return rollout_level(seed, cfg, eps, keep, pseed, split)


def split_metrics(records: list[dict], stats: list[dict]) -> dict[str, Any]:
    n_vis = sum(s["n_visited"] for s in stats)
    vis = Counter()
    for s in stats:
        vis.update(s["visited"])
    kept = Counter(r["tier"] for r in records)
    single = Counter(r["best"][0] for r in records if r["tier"] == "single_safe")
    att = sum(s["gen_attempts"] for s in stats)
    rates = [r["window"]["tick_rate"] for r in records]
    return {
        "n_levels": len(stats),
        "n_records": len(records),
        "n_visited": n_vis,
        "tier_visited": {t: vis[t] / n_vis for t in TIERS},
        "tier_records": {t: kept[t] / len(records) for t in TIERS},
        "danger_rate_visited": (vis["danger"] + vis["single_safe"]) / n_vis,
        "single_safe_by_action": {a: single[a] for a in ACTION_NAMES},
        "after_random_visited": vis["after_random"] / n_vis,
        "deaths_per_100_rows": 100 * sum(s["deaths"] for s in stats) / n_vis,
        "respawned_records": sum(r["respawned"] for r in records) / len(records),
        "label_gap_visited": vis["label_gap"] / n_vis,
        "survival_gap_visited": vis["survival_gap"] / n_vis,
        "mean_n_best": statistics.fmean(len(r["best"]) for r in records),
        "gen_fallback_rate": sum(s["gen_fallbacks"] for s in stats) / att,
        "gen_resamples_per_attempt": sum(s["gen_resamples"] for s in stats) / att,
        "held_out_rows_per_level": statistics.fmean(s["held_out_rows"] for s in stats),
        "tick_rate_min_max": [min(rates), max(rates)],
        "mode_records": _shares(Counter(r["window"]["mode"] for r in records)),
        "n_best_records": _shares(Counter(len(r["best"]) for r in records)),
    }


def _shares(c: Counter) -> dict[str, float]:
    n = sum(c.values())
    return {str(k): v / n for k, v in sorted(c.items())}


def window_key(record: dict) -> str:
    """Everything the model sees (with H = V the label is a function of this key)."""
    return json.dumps(record["window"], sort_keys=True)


def token_stats(tok, rows: list[dict]) -> dict[str, float]:
    head = head_tokens(tok, rows[0]["questions"][QUESTION_ID])  # same text in any option order
    states = [json.dumps(r["state"], ensure_ascii=False) for r in rows]
    n = sorted(head + len(e.ids) + 1 for e in tok.encode_batch(states, add_special_tokens=False))
    return {"max": n[-1], "p50": n[len(n) // 2], "p99": n[int(0.99 * (len(n) - 1))]}


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    conf = load_yaml(ap.parse_args().config)
    ranges = seed_ranges(conf)
    games = {s: game_for(conf, s) for s in conf["splits"]}
    run = Run(
        conf["name"],
        {**conf, "resolved_games": {s: asdict(g) for s, (_, g) in games.items()}},
    )
    out = Path(run.dir) / "data"
    out.mkdir()
    tok = load_tokenizer(str(REPO_ROOT / conf["tokenizer"]))
    metrics: dict[str, Any] = {"seed_ranges": ranges, "splits": {}, "tokens": {}}
    shuffle_rng = random.Random(conf["shuffle_seed"])
    if next(iter(conf["splits"])) != "train":
        raise ValueError("train must be the first split (overlap is measured against it)")
    train_keys: set[str] = set()
    with ProcessPoolExecutor(conf["workers"]) as pool:
        for split, sc in conf["splits"].items():
            ov, cfg = games[split]
            seeds = range(sc["seed_start"], sc["seed_start"] + sc["n_levels"])
            jobs = [
                (s, conf["game_config"], ov, conf["epsilon"], conf["keep_prob"],
                 conf["policy_seed"], split)
                for s in seeds
            ]  # fmt: skip
            records, stats = [], []
            for i, (recs, st) in enumerate(pool.map(_job, jobs, chunksize=4), 1):
                records += recs
                stats.append(st)
                if i % conf["log_every"] == 0:
                    run.log(f"{split}: {i}/{len(jobs)} levels, {len(records)} records", True)
            m = split_metrics(records, stats)
            if split == "train":
                train_keys = {window_key(r) for r in records}
                m["unique_windows"] = len(train_keys) / len(records)
            else:  # identical inputs also present in train (memorisable); Stage 3 reports both
                for r in records:
                    r["seen_in_train"] = window_key(r) in train_keys
                m["window_seen_in_train"] = sum(r["seen_in_train"] for r in records) / len(records)
                risky = [r for r in records if r["tier"] != "safe"]
                m["window_seen_in_train_nonsafe"] = sum(r["seen_in_train"] for r in risky) / len(
                    risky
                )
            if split == conf["parity"]["split"]:  # fixed slice for frogger parity (400 states)
                ids = sorted(
                    random.Random(conf["parity"]["seed"]).sample(
                        [r["id"] for r in records], conf["parity"]["n"]
                    )
                )
                (out / f"{split}_parity_ids.json").write_text(json.dumps(ids))
                m["parity_slice"] = len(ids)
            if split == "train":
                copies = {
                    t: min(conf["oversample_cap"], conf["oversample"].get(t, 1)) for t in TIERS
                }
                for r in records:
                    r["copies"] = copies[r["tier"]]
                w = Counter()
                for r in records:
                    w[r["tier"]] += r["copies"]
                m["oversample_copies"] = copies
                m["tier_weighted"] = {t: w[t] / sum(w.values()) for t in TIERS}
                m["n_rows_weighted"] = sum(w.values())
            write_jsonl(out / f"{split}.records.jsonl", records)
            for rep in conf["representations"]:
                rng = shuffle_rng if split == "train" else None
                rows = []
                for r in records:
                    for c in range(r.get("copies", 1)):
                        row = build_row(r, rep, cfg, rng)
                        if c:  # unique ids for oversampled copies
                            row["id"] += f"-c{c}"
                        rows.append(row)
                write_jsonl(out / f"{split}.{rep}.jsonl", rows)
                ts = token_stats(tok, rows)
                metrics["tokens"][f"{split}.{rep}"] = ts
                if ts["max"] > conf["max_tokens"]:
                    raise ValueError(f"{split}.{rep}: {ts['max']} tokens > {conf['max_tokens']}")
            metrics["splits"][split] = m
            run.log(f"{split}: {json.dumps(m)}")
            run.log(
                f"{split}: {m['n_records']} records / {m['n_levels']} levels, "
                f"danger {m['danger_rate_visited']:.3f}, tiers "
                + " ".join(f"{t}={v:.3f}" for t, v in m["tier_records"].items()),
                True,
            )
    run.save_metrics(metrics)
    run.log(f"run dir: {run.dir.relative_to(REPO_ROOT)}", echo=True)
    run.close()


if __name__ == "__main__":
    main()
