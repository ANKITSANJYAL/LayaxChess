"""Stage-1 check: on N seeded levels, play the full-level oracle and the H-step labeller,
report survival, danger-state rates, label ties, the H-vs-full label gap, and render a GIF.

    uv run python -m lanerunner.planner.check --config configs/game/stage1_check.yaml
"""

from __future__ import annotations

import argparse
import json
import statistics
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

from lanerunner.game.episode import play
from lanerunner.game.levels import generate_level
from lanerunner.game.rules import REPO_ROOT, GameConfig
from lanerunner.planner.search import FullLevelPolicy, PlannerPolicy
from lanerunner.render.frames import render_frame, save_gif
from lanerunner.runlog import Run, load_yaml


def check_level(args: tuple[int, str, int]) -> dict:
    seed, cfg_path, policy_seed = args
    cfg = GameConfig.from_yaml(REPO_ROOT / cfg_path)
    level = generate_level(seed, cfg)
    oracle = FullLevelPolicy(level, cfg)
    full = play(level, oracle, cfg)
    ep = play(level, PlannerPolicy(cfg, seed=policy_seed + seed), cfg)
    danger = gap_surv = gap_label = 0
    for s, d in zip(ep.states, ep.decisions, strict=True):
        danger += any(d.fatal)
        o = oracle.decide(level, s)
        h_best = {a for a, p in enumerate(d.probs) if p > 0}
        o_best = {a for a, p in enumerate(o.probs) if p > 0}
        gap_label += h_best != o_best
        # survival gap: an H-optimal action that is not survival-optimal on the full level
        o_surv = {a for a in range(len(o.probs)) if not o.fatal[a]}
        gap_surv += not h_best <= o_surv
    n_best = [sum(p > 0 for p in d.probs) for d in ep.decisions]
    return {
        "seed": seed,
        "full_alive": full.survived,
        "h_alive": ep.survived,
        "h_distance": ep.final.tick,
        "h_coins": ep.final.coins,
        "full_coins": full.final.coins,
        "states": len(ep.states),
        "danger_states": danger,
        "single_best_states": sum(n == 1 for n in n_best),
        "gap_label": gap_label,
        "gap_survival": gap_surv,
        "plan_ms": 1e3 * statistics.fmean(d.latency_s for d in ep.decisions),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    conf = load_yaml(ap.parse_args().config)
    cfg = GameConfig.from_yaml(REPO_ROOT / conf["game_config"])
    run = Run(conf["name"], {**conf, "game": asdict(cfg)})  # snapshot the resolved rules
    seeds = range(conf["seeds_start"], conf["seeds_start"] + conf["n_seeds"])
    jobs = [(s, conf["game_config"], conf["policy_seed"]) for s in seeds]
    rows = []
    with ProcessPoolExecutor(conf["workers"]) as pool:
        for i, r in enumerate(pool.map(check_level, jobs, chunksize=8), 1):
            rows.append(r)
            if not (r["full_alive"] and r["h_alive"]):
                run.log(f"DEATH {json.dumps(r)}", echo=True)
            if i % conf["log_every"] == 0:
                run.log(f"{i}/{len(jobs)} levels, h_alive={sum(x['h_alive'] for x in rows)}", True)
    n_states = sum(r["states"] for r in rows)
    metrics = {
        "n_levels": len(rows),
        "full_survival_rate": sum(r["full_alive"] for r in rows) / len(rows),
        "h_survival_rate": sum(r["h_alive"] for r in rows) / len(rows),
        "h_states": n_states,
        "danger_state_rate": sum(r["danger_states"] for r in rows) / n_states,
        "single_best_rate": sum(r["single_best_states"] for r in rows) / n_states,
        "label_gap_rate": sum(r["gap_label"] for r in rows) / n_states,
        "survival_gap_rate": sum(r["gap_survival"] for r in rows) / n_states,
        "h_coins_mean": statistics.fmean(r["h_coins"] for r in rows),
        "full_coins_mean": statistics.fmean(r["full_coins"] for r in rows),
        "plan_ms_mean": statistics.fmean(r["plan_ms"] for r in rows),
        "horizon": cfg.horizon,
        "level_rows": cfg.level_rows,
    }
    g = conf["gif"]
    level = generate_level(g["seed"], cfg)
    ep = play(level, PlannerPolicy(cfg, seed=conf["policy_seed"] + g["seed"]), cfg)
    frames = [
        render_frame(level, s, d, cfg, g["cell_px"])
        for s, d in list(zip(ep.states, ep.decisions, strict=True))[: g["max_frames"]]
    ]
    gif = Path(run.dir) / f"planner_seed{g['seed']}.gif"
    save_gif(frames, gif, g["fps"])
    (Path(run.dir) / f"replay_seed{g['seed']}.json").write_text(json.dumps(ep.to_records()))
    metrics["gif"] = str(gif.relative_to(REPO_ROOT))
    run.save_metrics(metrics)
    for k, v in metrics.items():
        run.log(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}", echo=True)
    run.log(f"run dir: {run.dir.relative_to(REPO_ROOT)}", echo=True)
    run.close()


if __name__ == "__main__":
    main()
