"""Pseudo-3D (perspective) renderer for the demo: a chase camera behind the runner, lanes receding
to a horizon, obstacles as shaded boxes, distance fog. Pure PIL, no 3D dependency. The HTML replay
(replay_template.html) implements the same projection and geometry in canvas JS; keep them in step.

World: x = lanes (centre lane at 0, LANE_W apart), y = up, z = rows ahead of the runner (0 = its
row). Smooth motion: `frac` in [0, 1) scrolls the world between two ticks; the runner's lane and
height are interpolated by the caller-supplied `prev`/`next` states.
Everything here is presentation-only (no game or ML numbers).
"""

from __future__ import annotations

import math

from PIL import Image, ImageDraw, ImageFont

from lanerunner.game.engine import RunnerState
from lanerunner.game.levels import Level
from lanerunner.game.rules import ACTION_NAMES, Cell, GameConfig, Mode

# camera + geometry (world units: one lane = one row = 1)
CAM_H, CAM_BACK, PITCH, FOCAL, HORIZON = 3.0, 4.75, 0.20, 1.20, 0.275  # runner at ~82% height
LANE_W, SS = 1.0, 2  # SS = supersampling factor (anti-aliasing)
# palette
SKY_TOP, SKY_BOT = (40, 52, 88), (120, 132, 170)
GROUND_A, GROUND_B, LINE = (58, 62, 74), (66, 70, 84), (150, 156, 175)
COL = {
    Cell.TRAIN: (205, 70, 70),
    Cell.WALL: (150, 150, 162),
    Cell.LOW: (235, 160, 40),
    Cell.HIGH: (80, 170, 240),
    Cell.COIN: (250, 215, 60),
}
MARK, MARK_ROWS = (205, 210, 225), 6  # row-distance numbers (far ones would be unreadable)
RUNNER, DEAD, TEXT, STALE = (90, 225, 120), (240, 60, 60), (236, 238, 245), (240, 180, 60)
BAR_BG, BAR, BAR_PICK = (40, 44, 56), (110, 120, 150), (90, 225, 120)
ARROWS = {
    "left": "◀ left",
    "right": "right ▶",
    "jump": "▲ jump",
    "duck": "▼ duck",
    "stay": "● stay",
}


def _mix(c, d, t):
    return tuple(int(a + (b - a) * t) for a, b in zip(c, d, strict=True))


def _shade(c, k):
    return tuple(max(0, min(255, int(v * k))) for v in c)


class Camera:
    def __init__(self, w: int, h: int, depth: float):
        self.w, self.h, self.f = w, h, FOCAL * w
        self.cp, self.sp, self.depth = math.cos(PITCH), math.sin(PITCH), depth

    def project(self, x: float, y: float, z: float) -> tuple[float, float]:
        dy, dz = y - CAM_H, z + CAM_BACK
        yr = dy * self.cp + dz * self.sp
        zr = max(0.05, dz * self.cp - dy * self.sp)
        return self.w / 2 + self.f * x / zr, self.h * HORIZON - self.f * yr / zr

    def fog(self, c, z: float):
        t = min(1.0, max(0.0, z / self.depth)) ** 1.4 * 0.75
        return _mix(c, SKY_BOT, t)


def _quad(d, cam, pts, color):
    d.polygon([cam.project(*p) for p in pts], fill=color)


def _box(d, cam, x0, x1, y0, y1, z0, z1, color):
    """Visible faces from a camera at x = 0 above the box: side, top, then front (painter)."""
    zc = (z0 + z1) / 2
    if x0 > 0:  # box right of camera: its left face shows
        _quad(d, cam, [(x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)],
              cam.fog(_shade(color, 0.62), zc))  # fmt: skip
    elif x1 < 0:
        _quad(d, cam, [(x1, y0, z0), (x1, y0, z1), (x1, y1, z1), (x1, y1, z0)],
              cam.fog(_shade(color, 0.62), zc))  # fmt: skip
    if y1 < CAM_H:
        _quad(d, cam, [(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)],
              cam.fog(_shade(color, 1.25), zc))  # fmt: skip
    _quad(d, cam, [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)], cam.fog(color, z0))


def _object(d, cam, cell: Cell, xc: float, z: float) -> None:
    c = COL[cell]
    if cell == Cell.TRAIN:
        _box(d, cam, xc - 0.42, xc + 0.42, 0, 1.45, z - 0.5, z + 0.5, c)
        # windscreen on the front face
        _quad(d, cam, [(xc - 0.3, 0.85, z - 0.5), (xc + 0.3, 0.85, z - 0.5),
                       (xc + 0.3, 1.25, z - 0.5), (xc - 0.3, 1.25, z - 0.5)],
              cam.fog((40, 50, 70), z))  # fmt: skip
    elif cell == Cell.WALL:
        _box(d, cam, xc - 0.45, xc + 0.45, 0, 0.95, z - 0.3, z + 0.3, c)
    elif cell == Cell.LOW:  # hurdle: two posts and a low bar -> jump
        for px in (xc - 0.42, xc + 0.36):
            _box(d, cam, px, px + 0.06, 0, 0.36, z - 0.05, z + 0.05, _shade(c, 0.8))
        _box(d, cam, xc - 0.42, xc + 0.42, 0.2, 0.36, z - 0.07, z + 0.07, c)
    elif cell == Cell.HIGH:  # gate: posts and an overhead beam -> duck
        for px in (xc - 0.45, xc + 0.38):
            _box(d, cam, px, px + 0.07, 0, 1.15, z - 0.06, z + 0.06, _shade(c, 0.8))
        _box(d, cam, xc - 0.45, xc + 0.45, 0.62, 1.0, z - 0.08, z + 0.08, c)
    elif cell == Cell.COIN:
        x, y = cam.project(xc, 0.45, z)
        r = cam.f * 0.14 / (z + CAM_BACK)
        d.ellipse((x - r * 0.7, y - r, x + r * 0.7, y + r), fill=cam.fog(c, z),
                  outline=cam.fog(_shade(c, 0.7), z), width=max(1, int(r / 5)))  # fmt: skip


def _height(s: RunnerState) -> float:
    return 0.55 if s.mode == Mode.AIR else 0.0


PANTS, SKIN, HAIR, SHOE = (45, 55, 85), (236, 196, 160), (55, 38, 28), (235, 235, 240)
FIG = 1.15  # figure size (crouched head top 0.60 stays under the gate beam at 0.62)


def runner_pose(duck: bool, air: float, phase: float) -> dict:
    """Joint offsets (dx, dy) in world units from the runner's foot point, seen from behind.
    `air` in [0, 1] tucks the legs; `phase` (ticks) drives a stride per tick. Same in the JS."""
    if duck:  # crouch: knees out, torso low
        j = {"hip": (0, 0.20), "neck": (0, 0.36), "head": (0, 0.45), "head_r": 0.075,
             "knee_l": (-0.17, 0.14), "knee_r": (0.17, 0.14),
             "foot_l": (-0.12, 0.0), "foot_r": (0.12, 0.0),
             "sh_l": (-0.11, 0.34), "sh_r": (0.11, 0.34), "hip_w": 0.08,
             "elb_l": (-0.19, 0.27), "elb_r": (0.19, 0.27),
             "hand_l": (-0.15, 0.19), "hand_r": (0.15, 0.19)}  # fmt: skip
        return j
    a = math.sin(math.pi * phase) * (1 - air)  # stride: +1 left foot up, -1 right foot up
    lift_l = 0.14 * max(0.0, a) + 0.16 * air
    lift_r = 0.14 * max(0.0, -a) + 0.16 * air
    hand_up = 0.12 * air
    return {
        "hip": (0, 0.40), "neck": (0, 0.66), "head": (0, 0.76), "head_r": 0.085,
        "knee_l": (-0.085, 0.21 + 0.5 * lift_l + 0.06 * air),
        "knee_r": (0.085, 0.21 + 0.5 * lift_r + 0.06 * air),
        "foot_l": (-0.075, lift_l), "foot_r": (0.075, lift_r),
        "sh_l": (-0.12, 0.63), "sh_r": (0.12, 0.63), "hip_w": 0.085,
        "elb_l": (-0.17, 0.54 - 0.04 * a + hand_up), "elb_r": (0.17, 0.54 + 0.04 * a + hand_up),
        "hand_l": (-0.16, 0.45 - 0.10 * a + hand_up), "hand_r": (0.16, 0.45 + 0.10 * a + hand_up),
    }  # fmt: skip


def _runner(d, cam, x: float, lift: float, duck: bool, alive: bool, phase: float) -> None:
    sx, sy = cam.project(x, 0, 0)
    r = cam.f * 0.3 * LANE_W / math.hypot(CAM_BACK, CAM_H)
    d.ellipse((sx - r, sy - r * 0.25, sx + r, sy + r * 0.25), fill=(30, 32, 40))  # shadow
    j = runner_pose(duck, min(1.0, lift / 0.55), phase)
    scale = FIG * abs(cam.project(x, lift, 0)[1] - cam.project(x, lift + 1, 0)[1])  # px/unit

    def P(k):  # joint -> screen
        dx, dy = j[k]
        return cam.project(x + FIG * dx, lift + FIG * dy, 0)

    def limb(pts, col, w):
        wpx = max(2, int(w * scale))
        d.line([P(k) for k in pts], fill=col, width=wpx, joint="curve")
        for k in pts:  # round caps and joints
            px, py = P(k)
            d.ellipse((px - wpx / 2, py - wpx / 2, px + wpx / 2, py + wpx / 2), fill=col)

    shirt = RUNNER if alive else DEAD
    for side in ("l", "r"):  # legs, then shoes
        limb(["hip", f"knee_{side}", f"foot_{side}"], PANTS, 0.07)
        fx, fy = P(f"foot_{side}")
        sw = 0.05 * scale
        d.ellipse((fx - sw, fy - sw * 0.6, fx + sw, fy + sw * 0.6), fill=SHOE)
    hw = j["hip_w"]
    hy0 = lift + FIG * j["hip"][1]
    torso = [P("sh_l"), P("sh_r"), cam.project(x + FIG * hw, hy0, 0),
             cam.project(x - FIG * hw, hy0, 0)]  # fmt: skip
    d.polygon(torso, fill=shirt, outline=_shade(shirt, 0.6))
    for side in ("l", "r"):
        limb([f"sh_{side}", f"elb_{side}"], shirt, 0.055)  # sleeve
        limb([f"elb_{side}", f"hand_{side}"], SKIN, 0.045)
    hx, hy = P("head")
    hr = j["head_r"] * scale
    d.ellipse((hx - hr * 0.35, hy + hr * 0.75, hx + hr * 0.35, hy + hr * 1.25), fill=SKIN)  # neck
    d.ellipse((hx - hr, hy - hr, hx + hr, hy + hr), fill=HAIR)  # back of the head: hair
    if not alive:
        top, bot = P("head")[1] - hr, sy
        w = r * 0.6
        d.line((sx - w, top, sx + w, bot), fill=TEXT, width=max(2, int(r / 5)))
        d.line((sx + w, top, sx - w, bot), fill=TEXT, width=max(2, int(r / 5)))


def _font(px: int):
    return ImageFont.load_default(size=px)


def render_scene(
    level: Level,
    s: RunnerState,
    nxt: RunnerState | None,
    frac: float,
    probs: tuple[float, ...] | None,
    action: str | None,
    hud: dict,
    cfg: GameConfig,
    size: tuple[int, int],
) -> Image.Image:
    """One frame between tick `s.tick` and `nxt` (None = frozen); hud: title, stale, latency_ms."""
    w, h = size[0] * SS, size[1] * SS
    img = Image.new("RGB", (w, h))
    d = ImageDraw.Draw(img)
    hor = int(h * HORIZON)
    for yy in range(hor + 1):  # sky gradient
        d.line((0, yy, w, yy), fill=_mix(SKY_TOP, SKY_BOT, yy / max(1, hor)))
    d.rectangle((0, hor, w, h), fill=SKY_BOT)
    if nxt is None or not (nxt.alive and s.alive):
        nxt = None  # frozen: no scrolling, no interpolation
    f = 0.0 if nxt is None else frac
    cam = Camera(w, h, cfg.view + 1)
    half = cfg.n_lanes * LANE_W / 2
    xs = [(lane - (cfg.n_lanes - 1) / 2) * LANE_W for lane in range(cfg.n_lanes)]
    for k in range(cfg.view + 1, -2, -1):  # ground tiles, far -> near (stripes scroll)
        z0, z1 = k - 0.5 - f, k + 0.5 - f
        col = GROUND_A if (s.tick + k) % 2 else GROUND_B
        _quad(d, cam, [(-half, 0, z0), (half, 0, z0), (half, 0, z1), (-half, 0, z1)],
              cam.fog(col, max(0.0, z0)))  # fmt: skip
    for lx in [-half + i * LANE_W for i in range(cfg.n_lanes + 1)]:
        a, b = cam.project(lx, 0, -1.2), cam.project(lx, 0, cfg.view + 1)
        d.line((*a, *b), fill=LINE, width=SS)
    for k in range(1, min(cfg.view, MARK_ROWS) + 1):  # row-distance markers, left road edge
        z = k - f
        x, y = cam.project(-half - 0.08, 0, z)
        px = max(6, int(cam.f * 0.22 / (z + CAM_BACK)))
        d.text((x, y), str(k), font=_font(px), fill=cam.fog(MARK, z), anchor="rm")
    # runner pose (interpolated)
    t = f * f * (3 - 2 * f)  # smoothstep
    lane_x, lift = xs[s.lane], _height(s)
    if nxt is not None:
        lane_x += (xs[nxt.lane] - xs[s.lane]) * t
        lift += (_height(nxt) - lift) * t
    duck = s.mode == Mode.DUCK
    drawn_runner = False
    for k in range(cfg.view + 1, -1, -1):  # objects far -> near; outer lanes before centre
        z = k - f
        if not drawn_runner and z < 0.0:
            _runner(d, cam, lane_x, lift, duck, s.alive, s.tick + f)
            drawn_runner = True
        for lane in sorted(range(cfg.n_lanes), key=lambda i: -abs(xs[i])):
            cell = level.cell(s.tick + k, lane)
            taken = cell == Cell.COIN and lane == s.lane and z < 0.5  # collected
            if cell != Cell.EMPTY and z > -0.6 and not taken:
                _object(d, cam, cell, xs[lane], z)
    if not drawn_runner:
        _runner(d, cam, lane_x, lift, duck, s.alive, s.tick + f)
    _hud(d, w, h, s, probs, action, hud)
    return img.resize(size, Image.Resampling.LANCZOS)


def _hud(d, w, h, s: RunnerState, probs, action, hud: dict) -> None:
    fs = int(h * 0.045)
    big, small = _font(int(fs * 1.25)), _font(fs)
    pad = fs // 2
    d.rectangle((0, 0, w, int(fs * 2.9)), fill=(20, 22, 30))
    d.text((pad, pad // 2), hud["title"], font=big, fill=TEXT)
    status = "DEAD" if not s.alive else f"row {s.tick}  coins {s.coins}"
    d.text((pad, int(fs * 1.6)), status, font=small, fill=DEAD if not s.alive else TEXT)
    if hud.get("latency_ms") is not None:
        lt = f"{hud['latency_ms']:.1f} ms / decision"
        d.text((w - pad, int(fs * 1.6)), lt, font=small, fill=TEXT, anchor="ra")
    if hud.get("stale") and s.alive:
        d.text((w - pad, pad // 2), "THINKING… no input", font=small, fill=STALE, anchor="ra")
    if probs is None:
        return
    n = len(ACTION_NAMES)
    bw, bh = (w - 2 * pad) / n, int(fs * 2.4)
    y0 = h - bh - pad
    for i, name in enumerate(ACTION_NAMES):
        x0 = pad + i * bw
        d.rectangle((x0 + 2, y0, x0 + bw - 2, y0 + bh), fill=BAR_BG)
        fill = BAR_PICK if name == action else BAR
        top = y0 + bh - int((bh - fs) * probs[i])
        d.rectangle((x0 + 2, top, x0 + bw - 2, y0 + bh), fill=fill)
        edge = (name == "left" and s.lane == 0) or (
            name == "right" and s.lane == hud["n_lanes"] - 1
        )
        label = f"{name} (no-op)" if edge and name == action else name  # moving into the edge
        d.text((x0 + bw / 2, y0 + 2), label, font=small, fill=TEXT, anchor="ma")
