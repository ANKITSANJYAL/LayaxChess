"""Reliability diagrams: one small panel per policy (single series each, so no legend box; the
panel title names it). Bars = accuracy (opt-rate) per confidence bin; dashed gray = perfect
calibration. The same bins are in metrics.json (the table view)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = "#257de0"  # categorical slot 1 (dataviz reference palette)
TEXT, TEXT2, GRID = "#191919", "#666666", "#d9d9d9"


def reliability_figure(per_policy: dict[str, dict], split: str, path: Path) -> Path:
    n = len(per_policy)
    fig, axes = plt.subplots(1, n, figsize=(2.6 * n, 2.9), sharey=True, squeeze=False)
    for ax, (name, m) in zip(axes[0], per_policy.items(), strict=True):
        bins = [b for b in m["reliability"] if b["n"]]
        width = (bins[0]["hi"] - bins[0]["lo"]) * 0.85 if bins else 0.05
        ax.bar(
            [(b["lo"] + b["hi"]) / 2 for b in bins],
            [b["acc"] for b in bins],
            width=width,
            color=SERIES,
        )
        ax.plot([0, 1], [0, 1], ls="--", lw=1, color=TEXT2)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title(f"{name}\nECE {m['ece']:.3f}, n={m['n']}", fontsize=9, color=TEXT)
        ax.set_xlabel("confidence (max p)", fontsize=8, color=TEXT2)
        ax.tick_params(labelsize=7, colors=TEXT2)
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0][0].set_ylabel("opt-rate in bin", fontsize=8, color=TEXT2)
    fig.suptitle(f"Reliability, {split} split", fontsize=10, color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
