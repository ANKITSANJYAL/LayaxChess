#!/usr/bin/env bash
# PostToolUse(Edit|Write): run ruff format + ruff check --fix on the edited .py file.
# Silent and never blocks: lint errors that can't be fixed show up in `ruff check` and in tests.
f=$(jq -r '.tool_input.file_path // empty')
[[ "$f" == *.py && -f "$f" ]] || exit 0
cd "${CLAUDE_PROJECT_DIR:-.}" || exit 0
RUFF=.venv/bin/ruff
[ -x "$RUFF" ] || RUFF=$(command -v ruff) || exit 0
"$RUFF" format -q "$f" >/dev/null 2>&1
"$RUFF" check --fix -q "$f" >/dev/null 2>&1
exit 0
