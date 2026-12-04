"""Stage 4 fine-tune: laya's notebook loop (`laya.train.train_model`, 0.5.12) adapted into a script.

The maths is laya's own: items, option permutation, batching, `rlcd_loss` / `soft_ce_loss`, the
sigma schedule, AdamW with encoder/head LR groups, cosine to `min_lr`, clip, and `save_checkpoint`.
Changes from `train_model`, each for a reason in docs/00_plan.md:
  - selectable autocast dtype (frogger used bf16; laya hard-codes fp16 + GradScaler);
  - run-dir logging, `max_steps` for smoke tests, and an abort if the measured throughput
    extrapolates past `abort_factor x expected_minutes` (RunPod budget);
  - a val NLL / optimal-rate check after each epoch, on rows the model never trains on;
  - the saved config resets temperatures to 1 (raw logits; plan risk 4, Stage 5 refits).
No calibration slice is cut from train: Stage 5 fits temperatures on the val split.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from laya.common import QTYPE_NAMES, collate_items
from laya.train import (
    draw_option_order,
    encode_item,
    items_from_rows,
    load_checkpoint,
    optimizer_updates,
    read_jsonl,
    resolve_device,
    rlcd_loss,
    save_checkpoint,
    sigma_at,
    soft_ce_loss,
)

from lanerunner.game.rules import REPO_ROOT
from lanerunner.runlog import Run, load_yaml

MASKED = -1e4  # logit for padded option slots, as laya.train._MASKED
AMP_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "none": None}


class AbortRun(RuntimeError):
    """Raised when measured throughput says the run would blow the time budget."""


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_items(
    tok,
    path: Path,
    max_len: int,
    head_max_len: int,
    limit: int | None = None,
    sample_seed: int | None = None,
) -> list[dict[str, Any]]:
    """laya items from one of our `{id, state, questions, gold}` JSONL files.

    `sample_seed` given -> a seeded random subset of `limit` rows; else the first `limit` rows.
    Any row laya cannot train on is an error: Stage 2 guarantees every row fits.
    """
    rows = read_jsonl(str(path))
    if limit is not None and sample_seed is not None:
        rows = random.Random(sample_seed).sample(rows, min(limit, len(rows)))
    elif limit is not None:
        rows = rows[:limit]
    items, skipped = items_from_rows(tok, rows, max_len, head_max_len)
    if skipped or len(items) != len(rows):
        raise ValueError(f"{path}: laya skipped items {skipped} ({len(items)}/{len(rows)} kept)")
    return items


def resolve_base(model: str, revision: str | None) -> str:
    """Local dir of the base checkpoint, pinned to a Hub commit (laya's resolver has no revision).

    Same file set as `laya.train.resolve_checkpoint_dir`. A local path is used as-is.
    """
    local = REPO_ROOT / model
    if (local / "rl_agent_config.json").exists():
        return str(local)
    from huggingface_hub import snapshot_download

    files = ["rl_agent_config.json", "model.safetensors", "tokenizer/*", "encoder/*"]
    return snapshot_download(model, revision=revision, allow_patterns=files)


def finetuned_config(
    base_cfg: dict[str, Any], max_len: int, head_max_len: int, training: dict[str, Any]
) -> dict[str, Any]:
    """Checkpoint config: our budgets, T = 1 everywhere (no bucket override), training record."""
    cfg = copy.deepcopy(base_cfg)
    cfg["max_len"], cfg["head_max_len"] = max_len, head_max_len
    cfg["temperature"] = [1.0] * len(QTYPE_NAMES)
    cfg.pop("temperature_by_options", None)
    cfg["training"] = training
    return cfg


def _autocast(device: torch.device, dtype: torch.dtype | None):
    if dtype is None or device.type != "cuda":
        return torch.autocast(device.type, enabled=False)
    return torch.autocast("cuda", dtype=dtype)


def _forward(model, batch, device, dtype) -> torch.Tensor:
    args = [
        batch[k].to(device)
        for k in ("input_ids", "attention_mask", "marker_pos", "marker_mask", "qtype")
    ]
    with _autocast(device, dtype):
        logits, _act = model(*args)
    return logits.float()


@torch.no_grad()
def evaluate(model, tok, items, device, max_len, head_max_len, batch_size) -> dict[str, float]:
    """Soft-CE NLL vs the planner's soft label, and P(argmax is a planner-optimal action).

    Planner labels are uniform over tied-best actions, so "optimal" = target > 0.
    """
    model.eval()
    nll, opt = 0.0, 0
    for s in range(0, len(items), batch_size):
        chunk = items[s : s + batch_size]
        batch = collate_items(
            [[encode_item(tok, it, max_len, head_max_len) for it in chunk]], tok.pad_token_id
        )
        logits = _forward(model, batch, device, None)  # fp32 eval
        mask, target = batch["marker_mask"].to(device), batch["target"].to(device)
        nll += soft_ce_loss(logits, target, mask).item() * len(chunk)
        top = logits.masked_fill(~mask, MASKED).argmax(-1)
        opt += int((target.gather(1, top[:, None]).squeeze(1) > 0).sum())
    model.train()
    return {"nll": nll / len(items), "opt": opt / len(items)}


def train(
    model,
    tok,
    items,
    val_items,
    c: dict[str, Any],
    device: torch.device,
    log=print,
    on_epoch_end=None,
) -> dict[str, Any]:
    """Train `model` in place (laya `train_model` semantics); returns a metrics dict."""
    seed_everything(c["seed"])
    dtype = AMP_DTYPES[c["amp_dtype"]]
    if c["gradient_checkpointing"] and hasattr(model.encoder, "gradient_checkpointing_enable"):
        model.encoder.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        model.head_checkpointing = True
    model.to(device).train()

    enc = [p for n, p in model.named_parameters() if n.startswith("encoder.")]
    head = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    groups = [{"params": enc, "lr": c["encoder_lr"]}, {"params": head, "lr": c["head_lr"]}]
    opt = torch.optim.AdamW(groups, weight_decay=c["weight_decay"])
    updates = optimizer_updates(len(items), c["micro_batch"], c["grad_accum"], c["epochs"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=updates, eta_min=c["min_lr"])
    scaler = (
        torch.amp.GradScaler("cuda") if dtype is torch.float16 and device.type == "cuda" else None
    )
    order_rng = random.Random(c["seed"])
    shuffle = tuple(c["shuffle_options"])
    steps_per_epoch = math.ceil(len(items) / c["micro_batch"])
    total_steps = steps_per_epoch * c["epochs"]
    if c["max_steps"] is not None:
        total_steps = min(total_steps, c["max_steps"])
    log(
        f"items train={len(items)} val={len(val_items)} updates={updates} "
        f"micro_steps={total_steps} device={device} amp={c['amp_dtype']}"
    )

    metrics: dict[str, Any] = {"epochs": [], "updates_planned": updates}
    step, n_updates, t0 = 0, 0, time.perf_counter()
    for epoch in range(c["epochs"]):
        epoch_items = list(items)
        random.Random(c["seed"] + epoch).shuffle(epoch_items)
        sigma = sigma_at(epoch, c["epochs"], c["sigma_start"], c["sigma_end"])
        ep_loss, ep_steps = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for s in range(0, len(epoch_items), c["micro_batch"]):
            if step >= total_steps:
                break
            chunk = [
                encode_item(
                    tok,
                    it,
                    c["max_len"],
                    c["head_max_len"],
                    draw_option_order(it, order_rng, shuffle),
                )
                for it in epoch_items[s : s + c["micro_batch"]]
            ]
            batch = collate_items([chunk], tok.pad_token_id)
            logits = _forward(model, batch, device, dtype)
            mask, target = batch["marker_mask"].to(device), batch["target"].to(device)
            if c["loss"] == "rlcd":
                loss = rlcd_loss(
                    logits,
                    target,
                    mask,
                    batch["qtype"].to(device),
                    sigma,
                    c["rl_samples"],
                    c["w_sph"],
                    c["w_rps"],
                )
            else:
                loss = soft_ce_loss(logits, target, mask)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step}: {loss.item()}")
            win_start = (ep_steps // c["grad_accum"]) * c["grad_accum"]
            win = min(c["grad_accum"], steps_per_epoch - win_start)
            scaled = loss / win
            (scaler.scale(scaled) if scaler else scaled).backward()
            ep_steps += 1
            step += 1
            last = s + c["micro_batch"] >= len(epoch_items) or step >= total_steps
            if ep_steps % c["grad_accum"] == 0 or last:
                if scaler:
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(enc + head, c["grad_clip"])
                if scaler:
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                n_updates += 1
            ep_loss += loss.item()
            elapsed = time.perf_counter() - t0
            if c["log_every"] and step % c["log_every"] == 0:
                rate = step * c["micro_batch"] / elapsed
                log(
                    f"ep {epoch + 1} step {step}/{total_steps} loss {loss.item():.4f} "
                    f"sigma {sigma:.2f} {rate:.1f} samples/s "
                    f"eta {(total_steps - step) * elapsed / step / 60:.1f} min"
                )
            if c["abort_check_step"] and step == c["abort_check_step"] and c["expected_minutes"]:
                projected = total_steps * elapsed / step / 60
                log(
                    f"throughput check: projected {projected:.1f} min vs expected "
                    f"{c['expected_minutes']} min (abort above x{c['abort_factor']})"
                )
                if projected > c["abort_factor"] * c["expected_minutes"]:
                    raise AbortRun(f"projected {projected:.1f} min > budget")
        ev = evaluate(
            model, tok, val_items, device, c["max_len"], c["head_max_len"], c["val_batch_size"]
        )
        row = {
            "epoch": epoch + 1,
            "train_loss": ep_loss / max(1, ep_steps),
            "sigma": sigma,
            "val_nll": ev["nll"],
            "val_opt": ev["opt"],
            "minutes": (time.perf_counter() - t0) / 60,
        }
        metrics["epochs"].append(row)
        log(
            " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items())
        )
        if on_epoch_end:
            on_epoch_end(epoch)
        if step >= total_steps:
            break
    wall = time.perf_counter() - t0
    model.eval()
    metrics.update(
        micro_steps=step,
        updates=n_updates,
        minutes=wall / 60,
        samples_per_s=step * c["micro_batch"] / wall,
    )
    return metrics


def file_sha256(path: Path) -> str:
    """Hex sha256 of a file, so a run records exactly which data it trained on."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def hardware_info(device: str) -> dict[str, Any]:
    """Device name and peak memory, recorded in metrics.json (CUDA only reports memory)."""
    if str(device).startswith("cuda"):
        return {
            "device": torch.cuda.get_device_name(),
            "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
        }
    return {"device": str(device), "peak_mem_gb": None}


def main(argv: list[str] | None = None) -> Path:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data-dir", help="override data_dir (e.g. Stage 2 data rebuilt on a pod)")
    args = ap.parse_args(argv)
    c = load_yaml(args.config)
    if args.data_dir:
        c["data_dir"] = args.data_dir
    run = Run(c["name"], c)
    log = lambda m: run.log(m, echo=True)  # noqa: E731
    seed_everything(c["seed"])
    device = resolve_device(c["device"])

    model, tok, base_cfg = load_checkpoint(resolve_base(c["base_model"], c["base_revision"]))
    data = REPO_ROOT / c["data_dir"]
    items = load_items(
        tok, data / f"train.{c['rep']}.jsonl", c["max_len"], c["head_max_len"], c["train_limit"]
    )
    val = load_items(
        tok,
        data / f"val.{c['rep']}.jsonl",
        c["max_len"],
        c["head_max_len"],
        c["val_n"],
        c["val_seed"],
    )
    ckpt = run.dir / "checkpoint"

    def training_record(m: dict[str, Any] | None) -> dict[str, Any]:
        return {
            "base_model": c["base_model"],
            "base_revision": c["base_revision"],
            "data_dir": c["data_dir"],
            "rep": c["rep"],
            "run_id": run.id,
            "epochs_completed": len((m or {}).get("epochs", [])),
            "updates": (m or {}).get("updates"),
            "fine_tuned_from_checkpoint": True,
        }

    def save(path: Path, m: dict[str, Any] | None = None) -> None:
        cfg = finetuned_config(base_cfg, c["max_len"], c["head_max_len"], training_record(m))
        save_checkpoint(model, tok, cfg, str(path))

    on_epoch = (lambda e: save(run.dir / "checkpoint_latest")) if c["save_every_epoch"] else None
    ev0 = evaluate(
        model.to(device), tok, val, device, c["max_len"], c["head_max_len"], c["val_batch_size"]
    )
    log(f"before training (base T=1): val_nll={ev0['nll']:.4f} val_opt={ev0['opt']:.4f}")
    try:
        m = train(model, tok, items, val, c, device, log, on_epoch)
    except AbortRun as e:
        log(f"ABORTED: {e}")
        run.save_metrics({"aborted": str(e)})
        run.close()
        raise
    m["val_before"] = ev0
    m["data_sha256"] = {
        f: file_sha256(data / f) for f in (f"train.{c['rep']}.jsonl", f"val.{c['rep']}.jsonl")
    }
    m["hardware"] = hardware_info(device)
    save(ckpt, m)
    m["checkpoint"] = str(ckpt.relative_to(REPO_ROOT))
    run.save_metrics(m)
    log(
        f"done: {m['micro_steps']} steps, {m['minutes']:.1f} min, "
        f"{m['samples_per_s']:.1f} samples/s -> {m['checkpoint']}"
    )
    run.close()
    return ckpt


if __name__ == "__main__":
    main()
