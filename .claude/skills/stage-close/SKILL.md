---
name: stage-close
description: Close the current project stage. Verify that tests pass, update PROGRESS.md, write docs/NN_<stage>.md, run the reviewer subagent, ask the user 3 check questions, then tell them to /clear. Use it when a stage's deliverables are done.
---
# Closing a stage

1. **Gate.** Run `uv run ruff check . -q` and `uv run pytest -q -m "not slow" -x`, plus the stage's slow tests if it has any.
   If anything is red, stop and report it. Don't close a red stage.
2. **Write docs/NN_<stage>.md** (NN = two-digit stage number, ≤120 lines), written as a teacher would:
   - What we built and why (the ML idea behind it, in plain language)
   - Key decisions and the alternatives we rejected (one line each)
   - Numbers, each with its run id (`runs/<id>/metrics.json`); include negative results
   - How to reproduce (exact commands and configs)
   - Known gaps
   - At the bottom, a `## Check answers` section answering the questions from step 5
3. **Review.**
   - Diff base: the tag `stage-<NN-1>-done` if it exists, otherwise the empty tree `4b825dc642cb6eb9a060e54bf8d69288fbee4904`.
   - Run `mkdir -p .review && git add -A -N && git diff <base> > .review/stage-NN.diff && wc -l .review/stage-NN.diff`.
   - Invoke the `reviewer` subagent with the stage number and that diff path.
   - Fix high-severity findings now (then repeat step 1). List the rest under Known gaps.
4. **Overwrite PROGRESS.md** (≤40 lines): stage, done, next, open questions, latest key numbers, budget ledger, pointers.
5. **Print exactly 3 check questions** for the user. Test understanding (why, what would break, what a number means), not trivia. Don't print the answers.
6. **Offer:** "Commit and tag `stage-NN-done`?" Do it only if the user says yes.
7. **End with:** "Stage NN closed. Run `/clear`, then say **continue**." Then STOP.
