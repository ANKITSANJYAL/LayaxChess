"""runs/<YYYYmmdd-HHMMSS>_<name>/{config.yaml,log.txt,metrics.json,git_hash} for every run."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

import yaml

from lanerunner.game.rules import REPO_ROOT


def load_yaml(path: str | Path) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text())


class Run:
    def __init__(self, name: str, config: dict[str, Any], root: Path = REPO_ROOT / "runs"):
        self.id = f"{time.strftime('%Y%m%d-%H%M%S')}_{name}"
        self.dir = root / self.id
        self.dir.mkdir(parents=True, exist_ok=False)
        (self.dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        (self.dir / "git_hash").write_text(_git_hash() + "\n")
        self._log = (self.dir / "log.txt").open("a")

    def log(self, msg: str, echo: bool = False) -> None:
        self._log.write(f"{time.strftime('%H:%M:%S')} {msg}\n")
        self._log.flush()
        if echo:
            print(msg)

    def save_metrics(self, metrics: dict[str, Any]) -> None:
        (self.dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    def close(self) -> None:
        self._log.close()


def _git_hash() -> str:
    r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True)
    dirty = subprocess.run(
        ["git", "status", "--porcelain"], cwd=REPO_ROOT, capture_output=True, text=True
    )
    h = r.stdout.strip() or "unknown"
    return h + ("-dirty" if dirty.stdout.strip() else "")
