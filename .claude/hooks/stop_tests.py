#!/usr/bin/env python3
"""Stop hook: run the fast test suite (<30 s). On failure: exit 2 + short summary on stderr,
which Claude Code feeds back to Claude so it must fix the failure before finishing."""

import json
import os
import subprocess
import sys
from pathlib import Path

root = Path(os.environ.get("CLAUDE_PROJECT_DIR", "."))
try:
    payload = json.load(sys.stdin)
except Exception:
    payload = {}

# Loop guard: if this Stop was already blocked once in this turn, let Claude stop.
if payload.get("stop_hook_active"):
    sys.exit(0)

py = root / ".venv" / "bin" / "python"
if not (root / "tests").is_dir() or not py.exists():
    sys.exit(0)

# Skip turns where no .py file changed since the last commit (e.g. docs-only turns).
st = subprocess.run(
    ["git", "status", "--porcelain", "--untracked-files=all", "--", "*.py"],
    cwd=root,
    capture_output=True,
    text=True,
)
if st.returncode == 0 and not st.stdout.strip():
    sys.exit(0)

cmd = [str(py), "-m", "pytest", "-q", "-m", "not slow", "-x", "--no-header", "-p", "no:warnings"]
try:
    r = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=30)
except subprocess.TimeoutExpired:
    print("Fast tests exceeded 30 s. Mark slow tests with @pytest.mark.slow.", file=sys.stderr)
    sys.exit(2)

if r.returncode in (0, 5):  # 5 = no tests collected
    sys.exit(0)

lines = r.stdout.splitlines()
keep = [ln for ln in lines if ln.startswith(("FAILED", "ERROR", "E   "))][:12]
tail = lines[-1:] if lines else [r.stderr.strip()[-300:]]
print("Fast tests failed:\n" + "\n".join(keep + tail), file=sys.stderr)
sys.exit(2)
