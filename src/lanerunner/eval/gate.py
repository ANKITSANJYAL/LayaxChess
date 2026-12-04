"""Stage 5c: confidence-gated fallback. The model acts when its top probability is >= tau;
otherwise the hand-written heuristic acts. Sweeping tau traces automation rate (share of decisions
the model makes) against survival, offline (per state) and closed loop (per game).

Model decisions are cached per visible window and shared across tau values: games with
different tau follow the same path until their first differing decision, so most of the model
calls repeat. A cached decision keeps its first tie-break and its measured latency
(closed loop here is not real-time, so latency does not affect play).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from lanerunner.data.build import game_for  # noqa: E402
from lanerunner.eval.closed_loop import evaluate_closed_loop  # noqa: E402
from lanerunner.eval.metrics import predictions  # noqa: E402
from lanerunner.eval.offline import load_records  # noqa: E402
from lanerunner.eval.policies import make_policy  # noqa: E402
from lanerunner.game.rules import REPO_ROOT  # noqa: E402
from lanerunner.obs.window import Window  # noqa: E402
from lanerunner.planner.search import Decision  # noqa: E402
from lanerunner.runlog import Run, load_yaml  # noqa: E402


class GatedPolicy:
    """`act(window)`: the model's decision if max p >= tau, else the fallback's."""

    def __init__(self, model, fallback, tau: float, cache: dict[Window, Decision] | None = None):
        self.model, self.fallback, self.tau = model, fallback, tau
        self.cache = {} if cache is None else cache
        self.n_model = self.n_fallback = 0

    def model_decision(self, w: Window) -> Decision:
        d = self.cache.get(w)
        if d is None:
            d = self.cache[w] = self.model.act(w)
        return d

    def act(self, w: Window) -> Decision:
        if self.tau > 1.0:  # pure fallback: no model call needed
            self.n_fallback += 1
            return self.fallback.act(w)
        d = self.model_decision(w)
        assert d.probs is not None, "the gated model must report probabilities"
        if max(d.probs) >= self.tau:
            self.n_model += 1
            return d
        self.n_fallback += 1
        f = self.fallback.act(w)
        return Decision(f.action, f.probs, None, d.latency_s + f.latency_s)

    @property
    def automation(self) -> float:
        return self.n_model / max(1, self.n_model + self.n_fallback)


def offline_gate(p_model, p_fb, gold, fatal, taus, seed) -> list[dict[str, float]]:
    """Per tau on stored states: automation, opt and fatal rate of the gated choice."""
    rows = np.arange(len(gold))
    a_m, a_f = predictions(p_model, seed), predictions(p_fb, seed)
    conf = p_model.max(axis=1)
    out = []
    for t in taus:
        use = conf >= t
        a = np.where(use, a_m, a_f)
        out.append(
            {
                "tau": float(t),
                "automation": float(use.mean()),
                "opt": float((gold[rows, a] > 0).mean()),
                "fatal": float(fatal[rows, a].mean()),
            }
        )
    return out


def sweep_figure(results: dict[str, list[dict]], path: Path) -> Path:
    """One panel per game: survival (1 - death rate) vs automation; points labelled with tau."""
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.2), squeeze=False)
    for ax, (game, rows) in zip(axes[0], results.items(), strict=True):
        xs = [r["automation"] for r in rows]
        ys = [1 - r["death_rate"] for r in rows]
        ax.plot(xs, ys, marker="o", color="#257de0", lw=1.5)
        for r, x, y in zip(rows, xs, ys, strict=True):
            lab = "heur." if r["tau"] > 1 else f"{r['tau']:g}"
            ax.annotate(lab, (x, y), textcoords="offset points", xytext=(4, 4), fontsize=7)
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(0, 1)
        ax.set_title(f"{game}: survival vs automation (labels = tau)", fontsize=9)
        ax.set_xlabel("automation rate (share of model decisions)", fontsize=8)
        ax.set_ylabel("survival (share of levels finished)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(color="#d9d9d9", lw=0.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> Path:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    c = load_yaml(ap.parse_args(argv).config)
    np.random.seed(c["seed"])
    data_conf = load_yaml(REPO_ROOT / c["data_config"])
    run = Run(c["name"], c)
    data_dir = REPO_ROOT / c["data_run"] / "data"
    metrics: dict[str, Any] = {"offline": {}, "closed_loop": {}}
    for split in c["offline"]["splits"]:
        _, cfg = game_for(data_conf, split)
        model, fb = make_policy(c["model"], cfg), make_policy(c["fallback"], cfg)
        recs = load_records(data_dir, split, c["offline"].get("limit"))
        windows = [Window.from_dict(r["window"]) for r in recs]
        gold = np.array([r["probs"] for r in recs], dtype=float)
        fatal = np.array([r["fatal"] for r in recs], dtype=bool)
        p_m = np.asarray(model.probs_batch(windows), dtype=float)
        p_f = np.asarray(fb.probs_batch(windows), dtype=float)
        rows = offline_gate(p_m, p_f, gold, fatal, c["taus"], c["tie_seed"])
        metrics["offline"][split] = rows
        for r in rows:
            run.log(f"offline/{split} " + " ".join(f"{k}={v:.4f}" for k, v in r.items()), True)
        run.save_metrics(metrics)
    for gname, game in c["closed_loop"]["games"].items():
        _, cfg = game_for(data_conf, game["split_like"])
        model, fb = make_policy(c["model"], cfg), make_policy(c["fallback"], cfg)
        seeds = list(range(game["seed_start"], game["seed_start"] + game["n_levels"]))
        cache: dict[Window, Decision] = {}
        rows = []
        for tau in c["taus"]:
            t0 = time.perf_counter()
            g = GatedPolicy(model, fb, tau, cache)
            s = evaluate_closed_loop(g, cfg, seeds, realtime=False, log=run.log)["summary"]
            row = {"tau": float(tau), "automation": g.automation, **s}
            rows.append(row)
            run.log(
                f"closed/{gname} tau={tau:g} auto={g.automation:.3f} death={s['death_rate']:.2f}"
                f" dist={s['distance_mean']:.1f}±{s['distance_sd']:.1f}"
                f" cache={len(cache)} ({time.perf_counter() - t0:.0f}s)",
                True,
            )
            metrics["closed_loop"][gname] = rows
            run.save_metrics(metrics)
    fig_dir = run.dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    if metrics["closed_loop"]:
        p = sweep_figure(metrics["closed_loop"], fig_dir / "gate_sweep.png")
        run.log(f"figure: {p.relative_to(REPO_ROOT)}", True)
    run.log(f"run dir: {run.dir.relative_to(REPO_ROOT)}", True)
    run.close()
    return run.dir


if __name__ == "__main__":
    main()
