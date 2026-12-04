"""Stage 6 demo: `python -m lanerunner.render.demo --config configs/render/demo.yaml`.

Plays the configured policies on the same unseen levels in real-time mode (the world keeps moving
while a policy thinks) and writes into runs/<id>/:
- demo.gif: one level, the policies side by side, one frame per tick (a finished player freezes);
- replay.html: a static, self-contained page (no network) that replays every configured level.
Frames on which a policy is still thinking (a stale tick: the runner gets no new input) are marked.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import replace

import numpy as np
from PIL import Image, ImageDraw

from lanerunner.data.build import game_for
from lanerunner.eval.policies import make_policy
from lanerunner.eval.realtime import PlayResult, play_level
from lanerunner.game.levels import generate_level
from lanerunner.game.rules import ACTION_NAMES, REPO_ROOT, Action, GameConfig
from lanerunner.obs.window import SYMBOLS, WindowPolicy
from lanerunner.planner.search import Decision
from lanerunner.render.frames import BG, TEXT, render_frame, save_gif
from lanerunner.runlog import Run, load_yaml

STALE_RGB = (240, 180, 60)


def timeline(res: PlayResult) -> list[tuple]:
    """Per frame: (state, decision shown, stale). Decision i owns its stale steps (made while it
    was being computed) and the fresh step that applies it; the last frame is the final state."""
    out, i = [], 0
    for st, stale in res.steps:
        lat = res.latencies_s[i]  # the latency the game applied (measured or simulated)
        if stale:
            out.append((st, Decision(Action.STAY, None, None, lat), True))
        else:
            out.append((st, replace(res.decisions[i], latency_s=lat), False))
            i += 1
    out.append((res.final, None, False))
    return out


def panel(frame: tuple, title: str, level, cfg: GameConfig, cell: int) -> Image.Image:
    st, dec, stale = frame
    img = render_frame(level, st, dec, cfg, cell)
    out = Image.new("RGB", (img.width, img.height + cell // 2), BG)
    out.paste(img, (0, cell // 2))
    d = ImageDraw.Draw(out)
    d.text((4, 4), title, fill=TEXT)
    if stale:
        d.text((img.width // 2, 4), "thinking... (no input)", fill=STALE_RGB)
    return out


def side_by_side(level, results: dict[str, PlayResult], cfg: GameConfig, conf: dict) -> list:
    lines = {name: timeline(r) for name, r in results.items()}
    n = min(conf["max_frames"], max(len(t) for t in lines.values()))
    frames = []
    for j in range(n):
        tiles = [
            panel(t[min(j, len(t) - 1)], name, level, cfg, conf["cell_px"])
            for name, t in lines.items()
        ]
        w, h = tiles[0].size
        img = Image.new("RGB", (w * len(tiles), h), (0, 0, 0))
        for k, t in enumerate(tiles):
            img.paste(t, (k * w, 0))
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
    for st, dec, stale in timeline(res):
        f = {"t": st.tick, "lane": st.lane, "mode": st.mode.name.lower(), "alive": st.alive}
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
    replay: dict = {"actions": ACTION_NAMES, "view": cfg.view, "levels": {}}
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
    frames = side_by_side(level, {n: r for n, (_, r) in gif_runs.items()}, cfg, conf)
    save_gif(frames, run.dir / "demo.gif", conf["fps"])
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
