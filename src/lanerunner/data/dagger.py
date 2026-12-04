"""Stage 5b: one DAgger round (dataset aggregation).

The fine-tuned model drives; the H-step planner labels every state the model visits. Training on
these states teaches the model to recover from its own mistakes (covariate shift: Stage 2 data came
from planner play, so states reached by model errors were rare).

- Levels use the reserved `dagger` seed block (never train/val/test/OOD/closed-loop seeds).
- The model sees only `observe(...)` (the visible window). The planner and the respawn oracle
  see the level, but they only label states and pick a respawn pose (rule 7).
- On death the runner respawns as in Stage 2, so a level yields states along its whole length.
- Levels advance in lockstep, `batch_levels` at a time, so the model scores one batch per tick.
- Output: `dagger.records.jsonl` (Stage 2 record format) and `train.<rep>.jsonl` = the Stage 2 train
  rows + the DAgger rows (same oversampling, options shuffled), plus a copy of `val.<rep>.jsonl`,
  so `train/finetune.py --data-dir <run>/data` trains on the aggregate unchanged.
"""

from __future__ import annotations

import argparse
import random
import shutil
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from lanerunner.data.build import game_for, write_jsonl
from lanerunner.data.items import build_row
from lanerunner.data.rollout import TIERS, respawn, state_record, tier
from lanerunner.eval.policies import make_policy
from lanerunner.game.engine import RunnerState, initial_state, is_done, step
from lanerunner.game.levels import Level, generate_level
from lanerunner.game.rules import ACTIONS, REPO_ROOT, GameConfig
from lanerunner.obs.window import observe
from lanerunner.planner.search import FullLevelPolicy, plan
from lanerunner.runlog import Run, load_yaml


@dataclass
class _Game:
    level: Level
    oracle: FullLevelPolicy
    rng: random.Random
    s: RunnerState
    respawned: bool = False
    first_death_row: int | None = None
    deaths: int = 0
    decisions: int = 0
    nonopt: int = 0  # model picked an action the planner does not rate best
    fatal: int = 0  # model picked a fatal action while a safe one existed
    visited: Counter = field(default_factory=Counter)
    records: list[dict[str, Any]] = field(default_factory=list)


def _pick(p: np.ndarray, rng: random.Random) -> int:
    top = np.flatnonzero(p == p.max())
    return int(rng.choice(list(top)))


def model_rollouts(
    policy, seeds: list[int], cfg: GameConfig, keep_prob: float, policy_seed: int,
    batch_levels: int, split: str = "dagger", log=None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:  # fmt: skip
    """Model-driven play on `seeds`; returns (stored planner-labelled records, per-level stats).

    `policy.probs_batch(windows)` is the only model call, and it gets only visible windows.
    """
    records, stats = [], []
    for c0 in range(0, len(seeds), batch_levels):
        games = {}
        for seed in seeds[c0 : c0 + batch_levels]:
            level = generate_level(seed, cfg)
            rng = random.Random(f"{policy_seed}/{seed}")
            games[seed] = _Game(level, FullLevelPolicy(level, cfg), rng, initial_state(cfg))
        while active := [(k, g) for k, g in games.items() if not is_done(g.level, g.s)]:
            probs = policy.probs_batch([observe(g.level, g.s, cfg) for _, g in active])
            for (seed, g), p in zip(active, probs, strict=True):
                pl = plan(g.level, g.s, cfg)
                tr = tier(pl)
                g.visited[tr] += 1
                if g.rng.random() < keep_prob:
                    g.records.append(
                        state_record(g.level, g.s, pl, cfg, split, seed, tr, False, g.respawned)
                    )
                a = _pick(np.asarray(p), g.rng)
                g.decisions += 1
                g.nonopt += pl.probs[a] == 0
                g.fatal += bool(pl.fatal[a]) and not all(pl.fatal)
                nxt = step(g.level, g.s, ACTIONS[a], cfg)
                g.respawned = not nxt.alive
                if g.respawned:
                    g.deaths += 1
                    if g.first_death_row is None:
                        g.first_death_row = nxt.tick
                    nxt = respawn(g.level, g.oracle, nxt, g.rng, cfg)
                g.s = nxt
        for seed, g in games.items():
            records += g.records
            stats.append(
                {
                    "seed": seed,
                    "rows": g.level.length,
                    "deaths": g.deaths,
                    "first_death_row": g.first_death_row,
                    "decisions": g.decisions,
                    "nonopt": g.nonopt,
                    "fatal": g.fatal,
                    "visited": dict(g.visited),
                    "stored": len(g.records),
                }
            )
        if log is not None:
            log(f"levels {c0 + len(games)}/{len(seeds)}: {len(records)} records", True)
    return records, stats


def summarize(records: list[dict], stats: list[dict]) -> dict[str, Any]:
    vis = Counter()
    for st in stats:
        vis.update(st["visited"])
    n_vis = sum(vis[t] for t in TIERS)
    dec = sum(st["decisions"] for st in stats)
    rec_t = Counter(r["tier"] for r in records)
    return {
        "n_levels": len(stats),
        "n_records": len(records),
        "decisions": dec,
        "model_nonopt_rate": sum(st["nonopt"] for st in stats) / dec,
        "model_fatal_rate": sum(st["fatal"] for st in stats) / dec,
        "deaths_per_level": sum(st["deaths"] for st in stats) / len(stats),
        "levels_without_death": sum(st["deaths"] == 0 for st in stats) / len(stats),
        "respawned_share": sum(r["respawned"] for r in records) / max(1, len(records)),
        "tier_visited": {t: vis[t] / n_vis for t in TIERS},
        "tier_records": {t: rec_t[t] / max(1, len(records)) for t in TIERS},
    }


def main(argv: list[str] | None = None) -> Path:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    c = load_yaml(ap.parse_args(argv).config)
    random.seed(c["seed"])
    np.random.seed(c["seed"])
    data_conf = load_yaml(REPO_ROOT / c["data_config"])
    _, cfg = game_for(data_conf, c["game_split_like"])
    run = Run(c["name"], {**c, "resolved_game": asdict(cfg)})
    out = run.dir / "data"
    out.mkdir()
    start = data_conf["reserved_seed_starts"]["dagger"]
    seeds = list(range(start, start + c["n_levels"]))
    policy = make_policy(c["policy"], cfg)
    records, stats = model_rollouts(
        policy, seeds, cfg, c["keep_prob"], c["policy_seed"], c["batch_levels"], log=run.log
    )
    metrics: dict[str, Any] = {
        "seed_range": [seeds[0], seeds[-1]],
        "dagger": summarize(records, stats),
    }
    copies = {t: min(data_conf["oversample_cap"], data_conf["oversample"].get(t, 1)) for t in TIERS}
    for r in records:
        r["copies"] = copies[r["tier"]]
    write_jsonl(out / "dagger.records.jsonl", records)
    src = REPO_ROOT / c["data_run"] / "data"
    shuffle_rng = random.Random(c["shuffle_seed"])
    for rep in c["representations"]:
        rows = []
        for r in records:
            for k in range(r["copies"]):
                row = build_row(r, rep, cfg, shuffle_rng)
                if k:
                    row["id"] += f"-c{k}"
                rows.append(row)
        write_jsonl(out / f"dagger.{rep}.jsonl", rows)
        with (out / f"train.{rep}.jsonl").open("w") as f:  # aggregate = Stage 2 train + DAgger
            f.write((src / f"train.{rep}.jsonl").read_text())
            f.write((out / f"dagger.{rep}.jsonl").read_text())
        shutil.copy(src / f"val.{rep}.jsonl", out / f"val.{rep}.jsonl")
        metrics[f"rows.{rep}"] = {"dagger": len(rows)}
    run.save_metrics(metrics)
    d = metrics["dagger"]
    run.log(
        f"dagger: {d['n_records']} records / {d['n_levels']} levels; model nonopt "
        f"{d['model_nonopt_rate']:.4f} fatal {d['model_fatal_rate']:.4f}; deaths/level "
        f"{d['deaths_per_level']:.2f}; tiers "
        + " ".join(f"{t}={v:.3f}" for t, v in d["tier_records"].items()),
        True,
    )
    run.log(f"run dir: {run.dir.relative_to(REPO_ROOT)}", True)
    run.close()
    return run.dir


if __name__ == "__main__":
    main()
