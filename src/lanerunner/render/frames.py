"""PIL frames: the view window (runner row + V rows ahead) and an overlay with action-probability
bars, fatal flags, confidence and per-decision latency. Frames -> GIF."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from lanerunner.game.engine import RunnerState
from lanerunner.game.levels import Level
from lanerunner.game.rules import ACTION_NAMES, Cell, GameConfig, Mode

# presentation-only palette (not tunable game/ML numbers)
BG, GRID, TEXT = (24, 26, 33), (48, 52, 64), (230, 232, 240)
CELL_RGB = {
    Cell.EMPTY: (36, 39, 48),
    Cell.COIN: (36, 39, 48),
    Cell.LOW: (230, 160, 40),
    Cell.HIGH: (80, 170, 240),
    Cell.WALL: (150, 150, 160),
    Cell.TRAIN: (200, 70, 70),
}
COIN_RGB, RUNNER_RGB, DEAD_RGB = (250, 215, 60), (90, 220, 120), (240, 60, 60)
BAR_RGB, BEST_RGB, FATAL_RGB = (110, 120, 150), (90, 220, 120), (240, 60, 60)


def render_frame(level: Level, s: RunnerState, decision, cfg: GameConfig, cell: int) -> Image.Image:
    rows = cfg.view + 1
    board_w, panel_w, h = cfg.n_lanes * cell, 9 * cell // 2, rows * cell
    img = Image.new("RGB", (board_w + panel_w, h), BG)
    d = ImageDraw.Draw(img)
    for i in range(rows):  # i = 0 is the runner's row, drawn at the bottom
        y0 = h - (i + 1) * cell
        for lane in range(cfg.n_lanes):
            c = level.cell(s.tick + i, lane)
            x0 = lane * cell
            box = (x0 + 1, y0 + 1, x0 + cell - 2, y0 + cell - 2)
            solid = c in (Cell.WALL, Cell.TRAIN)
            d.rectangle(box, fill=CELL_RGB[c if solid else Cell.EMPTY], outline=GRID)
            if c == Cell.LOW:  # hurdle: a thin solid bar (jump over it)
                d.rectangle(
                    (x0 + 2, y0 + cell * 3 // 8, x0 + cell - 3, y0 + cell * 5 // 8),
                    fill=CELL_RGB[c],
                )
            elif c == Cell.HIGH:  # overhead gate: an open frame (duck under it)
                d.rectangle(
                    (x0 + 3, y0 + 3, x0 + cell - 4, y0 + cell - 4),
                    outline=CELL_RGB[c],
                    width=max(2, cell // 10),
                )
            elif c == Cell.COIN:
                r = cell // 6
                cx, cy = x0 + cell // 2, y0 + cell // 2
                d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=COIN_RGB)
    _draw_runner(d, s, cell, h)
    _draw_panel(d, s, decision, cfg, board_w + cell // 4, cell)
    return img


def _draw_runner(d: ImageDraw.ImageDraw, s: RunnerState, cell: int, h: int) -> None:
    x0, y0 = s.lane * cell, h - cell
    m = cell // 5
    col = RUNNER_RGB if s.alive else DEAD_RGB
    if s.mode == Mode.AIR:  # raised body + shadow
        d.ellipse((x0 + m, y0 + cell - m, x0 + cell - m, y0 + cell - 2), fill=GRID)
        d.ellipse((x0 + m, y0 - m, x0 + cell - m, y0 + cell - 3 * m), fill=col)
    elif s.mode == Mode.DUCK:  # flattened body
        d.rectangle((x0 + m // 2, y0 + cell // 2, x0 + cell - m // 2, y0 + cell - m), fill=col)
    else:
        d.ellipse((x0 + m, y0 + m, x0 + cell - m, y0 + cell - m), fill=col)
    if not s.alive:
        d.line((x0 + 2, y0 + 2, x0 + cell - 2, y0 + cell - 2), fill=TEXT, width=3)
        d.line((x0 + cell - 2, y0 + 2, x0 + 2, y0 + cell - 2), fill=TEXT, width=3)


def _draw_panel(d, s: RunnerState, decision, cfg: GameConfig, x: int, cell: int) -> None:
    lh = cell // 2
    status = "DEAD" if not s.alive else s.mode.name.lower()
    lines = [
        f"tick {s.tick}  coins {s.coins}",
        f"speed {cfg.tick_rate(s.tick):.1f} t/s  {status}",
    ]
    if decision is not None and decision.latency_s is not None:
        lines.append(f"latency {decision.latency_s * 1e3:.2f} ms")
    for i, t in enumerate(lines):
        d.text((x, lh // 2 + i * lh), t, fill=TEXT)
    if decision is None or decision.probs is None:
        return
    probs = decision.probs
    conf = max(probs)
    y = lh // 2 + (len(lines) + 1) * lh
    d.text((x, y), f"confidence {conf:.2f}", fill=TEXT)
    bar_w = 2 * cell
    for i, name in enumerate(ACTION_NAMES):
        yy = y + (i + 1) * lh + lh // 2
        chosen = i == int(decision.action)
        d.text((x, yy), ("> " if chosen else "  ") + name, fill=TEXT)
        bx = x + 3 * cell // 2
        d.rectangle((bx, yy + 2, bx + bar_w, yy + lh - 6), outline=GRID)
        fill = BEST_RGB if chosen else BAR_RGB
        d.rectangle((bx, yy + 2, bx + int(bar_w * probs[i]), yy + lh - 6), fill=fill)
        if decision.fatal is not None and decision.fatal[i]:
            d.text((bx + bar_w + 4, yy), "x", fill=FATAL_RGB)


def save_gif(frames: list[Image.Image], path: Path, fps: float) -> None:
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0)
