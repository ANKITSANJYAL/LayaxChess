"""Worst confident errors: `python -m lanerunner.eval.worst --config <yaml>`.

An error = the model's top move is not one of the planner's best moves. Errors are ranked by the
model's confidence in that move (fatal moves first on equal confidence). For each split: counts,
the top-K list (metrics.json) and a tile grid (figures/worst_<split>.png), one rendered window per
error with the model's bars; the planner's fatal moves are marked "x".
"""

from __future__ import annotations

import argparse
import random

import numpy as np
from PIL import Image, ImageDraw

from lanerunner.data.build import game_for
from lanerunner.eval.offline import load_records
from lanerunner.eval.policies import make_policy
from lanerunner.game.rules import ACTION_NAMES, REPO_ROOT, Action, GameConfig
from lanerunner.obs.window import Window, level_from_window
from lanerunner.planner.search import Decision
from lanerunner.render.frames import BG, TEXT, render_frame
from lanerunner.runlog import Run, load_yaml


def find_errors(records: list[dict], probs: np.ndarray, k: int) -> tuple[list[dict], dict]:
    pick = probs.argmax(axis=1)
    errs = []
    for r, p, a in zip(records, probs, pick, strict=True):
        name = ACTION_NAMES[a]
        if name in r["best"]:
            continue
        errs.append(
            {
                "id": r["id"],
                "tier": r["tier"],
                "pick": name,
                "confidence": float(p[a]),
                "fatal": bool(r["fatal"][a]),
                "best": r["best"],
                "probs": [round(float(x), 4) for x in p],
                "planner_values": r["values"],
            }
        )
    errs.sort(key=lambda e: (-e["confidence"], not e["fatal"]))
    counts = {
        "n_states": len(records),
        "n_errors": len(errs),
        "n_fatal_errors": sum(e["fatal"] for e in errs),
        "n_errors_conf_ge_0.9": sum(e["confidence"] >= 0.9 for e in errs),
    }
    return errs[:k], counts


def tile(rec: dict, err: dict, cfg: GameConfig, cell: int) -> Image.Image:
    level, s = level_from_window(Window.from_dict(rec["window"]), rec["tick"])
    dec = Decision(
        Action(ACTION_NAMES.index(err["pick"])),
        tuple(err["probs"]),
        tuple(rec["fatal"]),
        latency_s=None,  # offline: no latency line on the tile
    )
    frame = render_frame(level, s, dec, cfg, cell)
    cap_h = cell
    out = Image.new("RGB", (frame.width, frame.height + cap_h), BG)
    out.paste(frame, (0, 0))
    d = ImageDraw.Draw(out)
    tag = "FATAL" if err["fatal"] else "suboptimal"
    d.text((4, frame.height + 2), f"{err['id']} [{err['tier']}] {tag}", fill=TEXT)
    d.text((4, frame.height + cap_h // 2), f"planner best: {','.join(err['best'])}", fill=TEXT)
    return out


def grid(tiles: list[Image.Image], cols: int) -> Image.Image:
    w, h = tiles[0].size
    rows = (len(tiles) + cols - 1) // cols
    img = Image.new("RGB", (cols * w, rows * h), (0, 0, 0))
    for i, t in enumerate(tiles):
        img.paste(t, ((i % cols) * w, (i // cols) * h))
    return img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    conf = load_yaml(ap.parse_args().config)
    random.seed(conf["seed"])
    np.random.seed(conf["seed"])
    run = Run(conf["name"], conf)
    data_conf = load_yaml(REPO_ROOT / conf["data_config"])
    data_dir = REPO_ROOT / conf["data_run"] / "data"
    fig_dir = run.dir / "figures"
    fig_dir.mkdir()
    metrics: dict = {}
    for split in conf["splits"]:
        _, cfg = game_for(data_conf, split)
        pol = make_policy(conf["policy"], cfg)
        recs = load_records(data_dir, split, conf.get("limit"))
        probs = pol.probs_batch([Window.from_dict(r["window"]) for r in recs])
        np.save(run.dir / f"probs_{split}.npy", probs)  # rows in records order (report figures)
        top, counts = find_errors(recs, probs, conf["top_k"])
        metrics[split] = {"counts": counts, "worst": top}
        by_id = {r["id"]: r for r in recs}
        if top:
            tiles = [tile(by_id[e["id"]], e, cfg, conf["cell_px"]) for e in top]
            grid(tiles, conf["grid_cols"]).save(fig_dir / f"worst_{split}.png")
        run.log(f"{split}: {counts}", True)
        run.save_metrics(metrics)
    run.log(f"run dir: {run.dir.relative_to(REPO_ROOT)}", True)
    run.close()


if __name__ == "__main__":
    main()
