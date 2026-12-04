# RunPod for one short Laya fine-tune

Sources (all read 2026-12-04):
- https://www.runpod.io/pricing (GPU + storage prices, FAQ)
- https://docs.runpod.io/pods/pricing (billing rules, min balance)
- https://docs.runpod.io/pods/manage-pods (stop/terminate, disks)
- https://docs.runpod.io/pods/references/environment-variables
- https://docs.runpod.io/pods/configuration/use-ssh
- https://docs.runpod.io/runpodctl/overview ; https://docs.runpod.io/runpodctl/reference/runpodctl-ssh
- https://github.com/runpod/runpodctl @ dd4e9a61c64257d3e5a680b357d0d9aa84619873 (vendor/runpodctl)
- https://lambda.com/gpu-benchmarks (tried; table did not load, so no numbers)

## TL;DR
- Pods are on-demand only on the pricing page, billed **per second**, with no ingress/egress fees (docs/pods/pricing).
- Cheapest bf16-capable (Ampere+) options in Community Cloud: A5000 $0.16, 3090 $0.22, A6000 $0.33, 4090 $0.34 per hour.
- You need **at least 1 hour of credits** for the chosen configuration to deploy. Pods are auto-stopped at a $0 balance; pods without a network volume are terminated and their data lost.
- Stopping a pod wipes the container disk. Volume disk (`/workspace`) is kept and bills $0.20/GB/mo while stopped. For a one-off run, **delete** the pod.
- runpodctl is preinstalled in every pod with a pod-scoped key, and `RUNPOD_POD_ID` is set. To stop from inside: `runpodctl pod stop $RUNPOD_POD_ID`.
- rsync/scp need "full SSH" (public IP plus exposed 22/tcp). Community Cloud does not guarantee a public IP, so prefer Secure Cloud or use `runpodctl send/receive`.
- Recommendation: RTX 4090. Community $0.34/h if you can live without guaranteed SSH, otherwise Secure $0.89/h. Expect under $1.5 per training run.

## 1. Prices, on-demand $/h (read 2026-12-04, runpod.io/pricing)
| GPU | VRAM | Community | Secure |
|---|---|---|---|
| RTX A5000 | 24 GB | 0.16 | 0.27 |
| RTX 3090 | 24 GB | 0.22 | 0.50 |
| RTX 4090 | 24 GB | 0.34 | 0.89 |
| RTX 5090 | 32 GB | 0.69 | 1.39 |
| L4 | 24 GB | 0.44 | 0.69 |
| RTX A6000 | 48 GB | 0.33 | 0.69 |
| A40 | 48 GB | 0.35 | 0.59 |
| L40 / L40S | 48 GB | 0.69 / 0.79 | 0.82 / 1.09 |
| RTX 6000 Ada | 48 GB | 0.74 | 1.09 |
| A100 PCIe / SXM 80GB | 80 GB | 1.19 / 1.39 | 2.09 / 2.19 |
| H100 PCIe / SXM / NVL | 80/80/94 | 1.99 / 2.69 / 2.59 | 2.89 / 4.39 / 3.19 |
- The visible table shows a single price, which matches Secure. The Community column comes from the page's structured data and FAQ, so check it in the console before you rent.
- Spot/interruptible: none listed on the pricing page, and the FAQ says "on-demand pods, billed per second".
- Savings plans: "deprecated and can no longer be purchased" (docs/pods/pricing).

## 2. bf16 support and relative throughput
- All GPUs listed are Ampere (A5000, A6000, A40, 3090, A100), Ada (4090, L4, L40, L40S, 6000 Ada), Hopper (H100) or Blackwell (5090). All of them support bf16 tensor cores. I did not find a RunPod source for this; it rests on NVIDIA architecture facts (UNVERIFIED in a fetched source).
- Relative training speed. **ESTIMATE, UNVERIFIED** (the Lambda benchmark table did not load). This is my rough guess for an encoder at short sequences, with A100 = 1.0:
  - H100 SXM 2.0–2.5, H100 PCIe about 1.6
  - L40S about 0.9, RTX 4090 about 0.7, RTX 5090 about 0.9
  - A6000, A40 and 3090 about 0.4–0.45, A5000 about 0.35, L4 about 0.25
- Memory: 421M params with full fine-tuning and AdamW (fp32 master weights, grads and two moments) is about 6.7 GB before activations. Short sequences (≤300 tokens) should fit 24 GB at a moderate batch size. This is an estimate.

## 3. Billing rules (docs.runpod.io/pods/pricing, /pods/manage-pods)
- "Pods are billed by the second for compute and storage". Container and volume disks bill per second; network volumes bill hourly.
- Container disk: $0.10/GB/mo, temporary, "erased when the Pod stops"; no charge while stopped.
- Volume disk (`/workspace`): $0.10/GB/mo while running and $0.20/GB/mo while stopped.
- Network volume: $0.07/GB/mo under 1 TB, $0.05 over 1 TB. High-performance is $0.14/GB/mo (pricing page). It bills the same whether running or stopped.
- Stop: "releases the GPU and preserves data in /workspace … Container disk data is cleared". Restarting after a stop "may [allocate] zero GPUs if capacity has changed".
- Terminate "permanently deletes all data not stored in a network volume".
- Minimum v2 persistent volume is 10 GB (vendor/runpodctl/CLAUDE.md, pitfalls, bullet on deprecated pod commands).

## 4. runpodctl (vendor/runpodctl, dd4e9a61)
- Install: `brew install runpod/runpodctl/runpodctl`, or `curl -fsSL https://cli.runpod.net | sudo bash`, or `conda install conda-forge::runpodctl` (README.md:42-87).
- Auth: `runpodctl doctor` (interactive; also syncs SSH keys) or `RUNPOD_API_KEY`. Config is stored in `~/.runpod/config.toml` (README.md:100-108, 559-567).
- Commands (README.md:129-140; legacy `create pod`/`stop pod` and similar are deprecated, README.md:627-631):
```
runpodctl gpu list
runpodctl pod create --image runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404 \
  --gpu-id "NVIDIA GeForce RTX 4090" --cloud-type SECURE --container-disk-in-gb 30 \
  --volume-in-gb 20 --ports "22/tcp" --wait   # --wait returns when sshd answers
runpodctl pod get <id>        # includes ssh.ssh_command
runpodctl pod stop <id> ; runpodctl pod delete <id>
runpodctl pod logs <id> --follow
```
- `pod create` flags and defaults (cmd/pod/create.go:86-109):
  - `--cloud-type` defaults to SECURE; `--container-disk-in-gb` to 20; `--volume-in-gb` to 0; `--volume-mount-path` to /workspace; `--ssh` to true; `--gpu-count` to 1
  - also `--template-id`, `--env '<json>'`, `--min-cuda-version`, `--docker-args`, `--network-volume-id`, `--wait-timeout 10m`
- `pod stop <pod-id>` takes exactly one argument; there is no implicit self-ID (cmd/pod/stop.go:13-16).
- File transfer via croc, with no API key needed: `runpodctl send <file>` prints a code, and `runpodctl receive <code>` writes only into the current directory (README.md:327-338).
- Network volume S3 transfer: `runpodctl network-volume upload|download`, which needs separate S3 keys (README.md:371-386).
- Inside a pod (docs/pods/references/environment-variables and README.md:7):
  - set: `RUNPOD_POD_ID`, `RUNPOD_API_KEY` (pod-scoped), `RUNPOD_PUBLIC_IP`, `RUNPOD_TCP_PORT_22`, `PUBLIC_KEY`
  - runpodctl is preinstalled
- Self-stop (docs/pods/manage-pods): `runpodctl pod stop $RUNPOD_POD_ID`. For a timer: `sleep 2h; runpodctl pod stop $RUNPOD_POD_ID &`. Self-delete: `runpodctl pod delete $RUNPOD_POD_ID`.

## 5. SSH and rsync, and images
- Add your public key at console Credentials, or with `runpodctl ssh add-key --key-file ~/.ssh/id_ed25519.pub`. For a per-pod key, set the `SSH_PUBLIC_KEY` env var (docs use-ssh; runpodctl-ssh reference).
- "Basic SSH" goes through the `ssh.runpod.io` proxy and does **not** support SCP/SFTP. "Full SSH" needs a public IP, exposed TCP 22 and sshd: `ssh root@<IP> -p <PORT> -i <key>` (docs use-ssh). rsync therefore needs full SSH, for example `rsync -avz -e "ssh -p <PORT> -i ~/.ssh/id_ed25519" ./data root@<IP>:/workspace/`.
- `runpodctl ssh info <pod-id>` prints the ssh command or the reason it is unreachable. `runpodctl ssh forget <pod-id>` clears a stale host key after a stop/start, since host keys are regenerated at boot (vendor/runpodctl/CLAUDE.md, pitfalls).
- Community Cloud "only maps a public ssh port on machines with a public ip, which the api cannot request" (cmd/pod/create.go:258-264).
- Images: `runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404` (cmd/pod/create.go:34), `runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04` (README.md:117), and template `runpod-torch-v21` (cmd/pod/create.go:31). Official templates come with sshd preconfigured (docs use-ssh). UNVERIFIED: which tag is "recommended"; the templates docs page lists none.

## 6. Gotchas / contradictions
- A Community Cloud pod with no public IP means no rsync and `--wait` may time out. Plan to use `runpodctl send/receive` or Secure Cloud.
- `--ports` on `pod update` **replaces** the whole port list, and it can recreate the container and lose container-disk state (vendor/runpodctl/CLAUDE.md).
- `pod create --wait` on timeout or Ctrl-C does **not** delete the pod, so it keeps billing; the error carries the `id` (README.md:293-296).
- `desiredStatus: RUNNING` appears while the image is still pulling. Use `runtimeStatus`/`--wait` instead (README.md:446-456).
- The pricing page shows no spot option, but runpodctl still has graphql spot code (`start pod --bid`, `get cloud` spot prices; vendor/runpodctl/CLAUDE.md). I treat spot as unavailable for our purposes (UNVERIFIED).
- Docs disagree on command order: older examples use `runpodctl stop pod`, current ones use `runpodctl pod stop` (the legacy form is deprecated, README.md:627-631).
- SPEC rule 3: ask before starting RunPod; budget $15, target ≤$6. Account top-up must cover at least 1 hour of the chosen GPU.

## 7. Recommendation (estimates)
Assumptions:
- The reference 56 min was on an A100-class GPU (UNVERIFIED; if it was a T4/L4 class GPU, all times below are about 3–4x shorter).
- 0.3 h overhead per run (image pull, pip install, model download, eval).
- Relative speeds from §2 (ESTIMATE).
- Cost = hours × $/h; storage is negligible if the pod is deleted.

| GPU (cloud) | $/h | est. h/run | est. $/run | note |
|---|---|---|---|---|
| RTX A5000 (Community) | 0.16 | 3.0 | 0.48 | cheapest; slow |
| RTX 3090 (Community) | 0.22 | 2.6 | 0.57 | |
| RTX 4090 (Community) | 0.34 | 1.6 | 0.56 | best value; SSH not guaranteed |
| RTX A6000 (Community) | 0.33 | 2.4 | 0.79 | 48 GB |
| RTX 4090 (Secure) | 0.89 | 1.6 | 1.42 | **pick if rsync/SSH needed** |
| L40S (Community) | 0.79 | 1.3 | 1.03 | |
| L4 (Community) | 0.44 | 4.0 | 1.76 | poor value |
| A100 PCIe (Community) | 1.19 | 1.2 | 1.47 | |
| H100 PCIe (Community) | 1.99 | 0.9 | 1.75 | fastest wall clock |
Even three runs (R2, DAgger, R1 ablation) on Secure 4090 cost about $4.3, which is within the $6 target.

## Open questions
- Which GPU did the frogger 56-min run use? This sets every estimate above by a factor of 3–4.
- Measured tokens/s on our real data: time 200 steps on the pod first, then extrapolate.
- Is a community 4090 with a public IP available at rent time (`runpodctl gpu list`)?
- Exact current recommended official PyTorch template ID/tag (`runpodctl template list --type official`).

## Verified on our pods (2026-12-04, pod nm4k65xv5x3qk8, image runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404)
- In-pod `runpodctl` is 1.14.15: no `pod` subcommand (`runpodctl pod stop` errors), and the injected `RUNPOD_API_KEY` is
  rejected by it ("Unauthorized"). So an in-pod dead-man switch cannot stop the pod. We use a local timer + MCP `pod-action stop`.
- A stopped pod with a host-local volume can be refused a restart ("not enough free GPUs on the host"); pod 8h8joxnt6nor95 was lost this way.
  Use a network volume (`mounts.network`, $0.07/GB/mo) mounted at /workspace for anything you need after a stop.
- HF downloads through `hf_xet` (huggingface_hub 2.5.0, hf_xet 1.8.0) stalled at 0 B/s on the pod; `HF_HUB_DISABLE_XET=1` fixed it (1.1 GB in 12 s).
- `vendor/` is gitignored: fetch `tokenizer/tokenizer.json` from convaiinnovations/laya @ ed6524f (sha256 6c8aaa9a…) before the data build.
- Throughput, R2 recipe (micro_batch 16, bf16, grad ckpt): 104 samples/s on an RTX 4090, 9 GB VRAM; setup (clone + uv sync) 31 s; data build ~50 s.
- `exec-pod` (MCP) runs one command without SSH; `pkill -f <pattern>` inside it kills its own shell, so use `pkill -f '[p]attern'`.
