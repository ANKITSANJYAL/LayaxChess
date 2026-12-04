---
name: runpod-run
description: Plan and run a GPU job on RunPod with a cost estimate, pod setup, artifact sync and a STOP-THE-POD checklist.
disable-model-invocation: true
argument-hint: configs/train/<name>.yaml
---
# RunPod GPU run: $ARGUMENTS

Budget: $15 total, target ≤$6. The spent amount is in the PROGRESS.md budget ledger.
Commands and prices come from `docs/notes/runpod.md`. If that note is missing or more than 30 days old, send `researcher` first.

## 0. Preconditions (all must be true)
- A CPU/MPS smoke run of this exact config passed: cite its run id and measured samples/s.
- The config is committed (clean `git status`). Note the commit hash.
- No secrets in the repo. The HF token is passed as an environment variable, never written to a file.

## 1. Cost estimate (show this table, then ask "Start pod? yes/no")
| GPU | $/h (from notes) | est. samples/s | est. hours (+30% setup/overhead) | est. $ |
- Estimate throughput from the smoke run, scaled by known GPU ratios. State the assumption.
- Recommend one GPU. It must fit: est. $ ≤ remaining budget, and ideally ≤ $6.
- Also state the cap: a hard wall-clock limit = 1.5 × est. hours.

## 2. Pod setup (after "yes")
```bash
# on the pod
cd /workspace && git clone <repo-url> lr && cd lr && git checkout <hash>   # /workspace survives a stop; container disk doesn't
pip install -q uv && uv sync -q --extra dev   # plus the train extras, if defined
export HF_TOKEN=...                           # typed by the user, not by Claude
# dead-man switch: in-pod runpodctl (1.14) cannot stop the pod (no `pod` cmd, injected key Unauthorized;
# see docs/notes/runpod.md "Verified on our pods"). So run it LOCALLY as a background timer that wakes
# Claude at pod-create-time + CAP_SECONDS, which then calls MCP pod-action stop.
CAP_SECONDS=<integer, = 1.5 × est. hours × 3600>     # set explicitly; never fractional
export HF_HUB_DISABLE_XET=1   # hf_xet stalls on pods
# put the pod on a network volume (mounts.network at /workspace), not a host-local volume
tmux new -s train 'uv run python -m lanerunner.train.finetune --config $ARGUMENTS'
```
- Monitor with `tail -n 5 runs/<id>/log.txt`. For anything longer, use `log-digester`.

## 3. Artifact sync (to local)
- `rsync -avz --partial -e "ssh -p <port>" root@<ip>:/workspace/lr/runs/<id>/ runs/<id>/`
- Check: `shasum -a 256` of the checkpoints matches on both sides; metrics.json, log.txt, config.yaml and git_hash are present locally.

## 4. STOP-THE-POD checklist (print it and tick each item)
- [ ] Artifacts synced and checksums match
- [ ] metrics.json read and key numbers copied into PROGRESS.md
- [ ] `runpodctl pod stop <id>` → then `runpodctl pod delete <id>` (a stopped pod still bills for its disk)
- [ ] `runpodctl pod list` shows no pods (or the console shows $0/h)
- [ ] Actual cost (from the console) recorded in the PROGRESS.md budget ledger
