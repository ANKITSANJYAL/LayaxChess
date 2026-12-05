"""REPORT.md figures: `python -m lanerunner.eval.report_figs --config <yaml>`.

Reads finished runs (no model calls) and writes PNGs to the configured docs folder:
- calibration_<split>.png: the deployed model's reliability in both views (opt event, acc event),
  recomputed from the probabilities the worst-errors run saved;
- race_latency.png: closed-loop distance vs the thinking time the game applied, in-dist and OOD,
  with the planner and heuristic as reference lines.
Palette: dataviz reference slots 1-2 (blue, orange), recessive gray axes; light mode only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from lanerunner.eval.metrics import offline_metrics  # noqa: E402
from lanerunner.eval.offline import load_records  # noqa: E402
from lanerunner.game.rules import REPO_ROOT  # noqa: E402
from lanerunner.runlog import load_yaml  # noqa: E402

S1, S2 = "#257de0", "#f47230"  # categorical slots 1, 2 (validated all-pairs)
TEXT, TEXT2, GRID = "#191919", "#666666", "#d9d9d9"


def _style(ax) -> None:
    ax.tick_params(labelsize=7, colors=TEXT2)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def calibration_figure(m: dict, split: str, path: Path) -> None:
    views = [
        ("reliability", "ece", "P(move is one of the best)", "opt event"),
        ("reliability_acc", "ece_acc", "planner prob. of the move", "acc event"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 3.0), sharey=True)
    for ax, (key, ece_key, ylab, title) in zip(axes, views, strict=True):
        bins = [b for b in m[key] if b["n"]]
        width = (bins[0]["hi"] - bins[0]["lo"]) * 0.85
        ax.bar([(b["lo"] + b["hi"]) / 2 for b in bins], [b["acc"] for b in bins], width, color=S1)
        ax.plot([0, 1], [0, 1], ls="--", lw=1, color=TEXT2)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title(f"{title}: ECE {m[ece_key]:.3f}", fontsize=9, color=TEXT)
        ax.set_xlabel("confidence (max p)", fontsize=8, color=TEXT2)
        ax.set_ylabel(ylab, fontsize=8, color=TEXT2)
        _style(ax)
    fig.suptitle(f"Deployed model (DAgger, T applied), {split}, n={m['n']}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def race_figure(race: dict, conf: dict, path: Path) -> None:
    pols = race["policies"]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for game, color in (("in_dist", S1), ("ood", S2)):
        pts = sorted(
            (pols[n]["realtime"][game]["summary"]["latency_ms_p50"] / 1000, n)
            for n in conf["race_model_policies"]
        )
        xs = [x for x, _ in pts]
        ys = [pols[n]["realtime"][game]["summary"]["distance_mean"] for _, n in pts]
        label = "in-distribution" if game == "in_dist" else "OOD (faster)"
        ax.plot(xs, ys, color=color, lw=2, marker="o", ms=5, label=label)
        dy = 8 if game == "in_dist" else -12  # label the first (measured) point
        ax.annotate(label, (xs[0], ys[0]), xytext=(4, dy), textcoords="offset points",
                    fontsize=7, color=TEXT, va="center")  # fmt: skip
    for ref in conf["race_reference_policies"]:
        y = pols[ref]["realtime"]["in_dist"]["summary"]["distance_mean"]
        ax.axhline(y, color=TEXT2, lw=1, ls=":")
        ax.text(1.0, y, f" {ref} (in-dist)", fontsize=7, color=TEXT2, va="bottom", ha="right",
                transform=ax.get_yaxis_transform())  # fmt: skip
    ax.set_xscale("log")
    ax.set_xlabel("thinking time per decision, s (log; first two = measured MPS, CPU)", fontsize=8,
                  color=TEXT2)  # fmt: skip
    ax.set_ylabel("mean distance (rows, max 300)", fontsize=8, color=TEXT2)
    ax.set_ylim(0, 310)
    ax.legend(fontsize=7, frameon=False, loc="center right")
    ax.set_title("Real-time race: fine-tuned Laya vs thinking time", fontsize=10, color=TEXT)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    conf = load_yaml(ap.parse_args().config)
    out = REPO_ROOT / conf["out_dir"]
    out.mkdir(parents=True, exist_ok=True)
    data_dir = REPO_ROOT / conf["data_run"] / "data"
    worst = REPO_ROOT / conf["worst_run"]
    for split in conf["splits"]:
        recs = load_records(data_dir, split)
        p = np.load(worst / f"probs_{split}.npy")
        gold = np.array([r["probs"] for r in recs], dtype=float)
        fatal = np.array([r["fatal"] for r in recs], dtype=bool)
        m = offline_metrics(p, gold, fatal, None, **conf["metrics"])
        calibration_figure(m, split, out / f"calibration_{split}.png")
        print(
            f"calibration_{split}: ece={m['ece']:.4f} ece_acc={m['ece_acc']:.4f} opt={m['opt']:.4f}"
        )
    race = json.loads((REPO_ROOT / conf["race_run"] / "metrics.json").read_text())
    race_figure(race, conf, out / "race_latency.png")
    print(f"figures -> {conf['out_dir']}")


if __name__ == "__main__":
    main()
