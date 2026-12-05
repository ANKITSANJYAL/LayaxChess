"""Stage 6 demo: `python -m lanerunner.render.demo --config configs/render/demo.yaml`.

Plays the configured policies on the same unseen levels in real-time mode (the world keeps moving
while a policy thinks) and writes into runs/<id>/:
- demo.gif: one level, chase-camera 3D panels side by side (render/scene3d.py), `subframes`
  interpolated frames per tick; a finished player freezes;
- replay.html: a static, self-contained page (no network, no libraries) that replays every
  configured level in the same 3D view, smoothly, at the game's real tick rate.
Frames on which a policy is still thinking (a stale tick: the runner gets no new input) are marked.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import replace

import numpy as np
from PIL import Image

from lanerunner.data.build import game_for
from lanerunner.eval.policies import make_policy
from lanerunner.eval.realtime import PlayResult, play_level
from lanerunner.game.engine import apply_action
from lanerunner.game.levels import generate_level
from lanerunner.game.rules import ACTION_NAMES, REPO_ROOT, Action, GameConfig
from lanerunner.obs.window import SYMBOLS, WindowPolicy
from lanerunner.planner.search import Decision
from lanerunner.render.frames import save_gif
from lanerunner.render.scene3d import render_scene
from lanerunner.runlog import Run, load_yaml


def timeline(res: PlayResult, cfg: GameConfig) -> list[tuple]:
    """Per frame: (state, decision shown, stale). Decision i owns its stale steps (made while it
    was being computed) and the fresh step that applies it; the last frame is the final state.

    Frame states carry the pose the runner had *while on that row* (after its action, before the
    end-of-row timer update), so a 2-row duck is still drawn ducking on its second row."""
    out, i = [], 0
    for st, stale in res.steps:
        lat = res.latencies_s[i]  # the latency the game applied (measured or simulated)
        if stale:
            out.append((st, Decision(Action.STAY, None, None, lat), True))
        else:
            out.append((st, replace(res.decisions[i], latency_s=lat), False))
            i += 1
    out.append((res.final, None, False))
    shown = [out[0]]
    for (prev, dec, stale), (st, d, s2) in zip(out, out[1:], strict=False):
        applied = Action.STAY if stale or dec is None else dec.action
        _, mode, timer = apply_action(prev.pose, applied, cfg)
        shown.append((replace(st, mode=mode, timer=timer), d, s2))
    return shown


def scene(tl: list[tuple], j: int, frac: float, title: str, level, cfg, size) -> Image.Image:
    """Frame `j` of a timeline, `frac` of the way to frame j+1 (frozen once the timeline ends)."""
    j = min(j, len(tl) - 1)
    st, dec, stale = tl[j]
    nxt = tl[j + 1][0] if j + 1 < len(tl) else None
    probs = dec.probs if dec is not None else None
    action = ACTION_NAMES[int(dec.action)] if probs is not None else None
    lat = 1000 * dec.latency_s if dec is not None else None
    hud = {"title": title, "stale": stale, "latency_ms": lat, "n_lanes": cfg.n_lanes}
    return render_scene(level, st, nxt, frac, probs, action, hud, cfg, size)


def side_by_side(level, results: dict[str, PlayResult], cfg: GameConfig, conf: dict) -> list:
    """3D panels side by side; `subframes` interpolated frames per tick for smooth motion."""
    lines = {name: timeline(r, cfg) for name, r in results.items()}
    n = min(conf["max_ticks"], max(len(t) for t in lines.values()))
    size, sub = tuple(conf["panel_px"]), conf["subframes"]
    frames = []
    for j in range(n):
        for k in range(sub):
            tiles = [
                scene(t, j, k / sub, conf["labels"].get(name, name), level, cfg, size)
                for name, t in lines.items()
            ]
            img = Image.new("RGB", (size[0] * len(tiles) + 4 * (len(tiles) - 1), size[1]))
            for i, t in enumerate(tiles):
                img.paste(t, (i * (size[0] + 4), 0))
            frames.append(img)
    return frames


def replay_record(level, res: PlayResult, cfg: GameConfig) -> dict:
    """Compact JSON for the HTML page: the rows the runner could see, then one entry per frame."""
    last = min(level.length, res.final.tick + cfg.view)
    rows = [
        "".join(SYMBOLS[level.cell(r, lane)] for lane in range(cfg.n_lanes))
        for r in range(last + 1)
    ]
    frames = []
    for st, dec, stale in timeline(res, cfg):
        f = {"t": st.tick, "lane": st.lane, "mode": st.mode.name.lower(), "alive": st.alive}
        f["r"] = round(cfg.tick_rate(st.tick), 3)  # real-time playback speed (ticks/s)
        f["coins"], f["stale"] = st.coins, stale
        if dec is not None:
            f["lat"] = round(1000 * dec.latency_s, 2)
            if dec.probs is not None:
                f["p"] = [round(float(x), 3) for x in dec.probs]
                f["a"] = ACTION_NAMES[int(dec.action)]
        frames.append(f)
    return {"rows": rows, "frames": frames, "summary": res.summary(level, cfg)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    conf = load_yaml(ap.parse_args().config)
    random.seed(conf["seed"])
    np.random.seed(conf["seed"])
    run = Run(conf["name"], conf)
    data_conf = load_yaml(REPO_ROOT / conf["data_config"])
    _, cfg = game_for(data_conf, conf["split_like"])
    seeds = conf["html_level_seeds"]
    replay: dict = {
        "actions": ACTION_NAMES,
        "view": cfg.view,
        "n_lanes": cfg.n_lanes,
        "length": cfg.level_rows,
        "labels": conf["labels"],
        "level_notes": {str(k): v for k, v in conf["level_notes"].items()},
        "level_order": [str(x) for x in seeds],  # JS objects reorder number-like keys
        "levels": {},
    }
    for spec in conf["policies"]:
        pol = WindowPolicy(make_policy(spec, cfg), cfg)
        for seed in seeds:
            level = generate_level(seed, cfg)
            res = play_level(level, pol, cfg, True, spec.get("latency_override_s"))
            replay["levels"].setdefault(str(seed), {})[spec["name"]] = (level, res)
            run.log(f"{spec['name']} seed={seed} {res.summary(level, cfg)}", True)
    gif_seed = str(conf["gif_level_seed"])
    gif_runs = replay["levels"][gif_seed]
    level = next(iter(gif_runs.values()))[0]
    gif_pols = {n: r for n, (_, r) in gif_runs.items() if n in conf["gif_policies"]}
    frames = side_by_side(level, gif_pols, cfg, conf)
    save_gif(frames, run.dir / "demo.gif", conf["fps"])  # fps = subframes x ticks/s
    frames[0].save(  # same frames as animated WebP: a fraction of the GIF's size
        run.dir / "demo.webp",
        save_all=True,
        append_images=frames[1:],
        duration=int(1000 / conf["fps"]),
        loop=0,
        quality=conf["webp_quality"],
    )
    run.log(f"demo.gif: {len(frames)} frames, level {gif_seed}", True)
    for seed, by_pol in replay["levels"].items():
        replay["levels"][seed] = {n: replay_record(lv, r, cfg) for n, (lv, r) in by_pol.items()}
    page = (REPO_ROOT / conf["html_template"]).read_text()
    page = page.replace("/*REPLAY_DATA*/null", json.dumps(replay, separators=(",", ":")))
    (run.dir / "replay.html").write_text(page)
    run.save_metrics(
        {s: {n: r["summary"] for n, r in by.items()} for s, by in replay["levels"].items()}
    )
    run.log(f"run dir: {run.dir.relative_to(REPO_ROOT)}", True)
    run.close()


if __name__ == "__main__":
    main()
