"""Stage 5a: fit laya's temperature on the val split, from raw logits.

Why raw logits: `laya.Agent` rounds each probability to 4 decimals (agent.py:1514), which loses
information for fitting. So we call the model directly (`finetune._forward`, fp32), then hand
`(qtype, logits, soft target, k)` records to laya's own fitter
(`laya.calibrate.fit_temperature_map`, LBFGS on soft-target NLL) and write the result in
laya's calibration format, so that `laya.Agent(..., calibration=path)` applies it.

What it does not fix (docs/04_finetune.md): on tied states the planner label is uniform over
the best actions, so a model that matches its labels has a low top probability although its pick
is optimal. A single temperature cannot fix that "opt-event" ECE without harming the soft NLL.
The T sweep in metrics.json shows the trade-off.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from laya.calibrate import calibration_payload, fit_temperature_map
from laya.common import collate_items
from laya.train import encode_item, load_checkpoint, resolve_device

from lanerunner.eval.metrics import offline_metrics
from lanerunner.game.rules import REPO_ROOT
from lanerunner.runlog import Run, load_yaml
from lanerunner.train.finetune import _forward, load_items, seed_everything


@torch.no_grad()
def raw_logits(model, tok, items, device, max_len, head_max_len, batch_size):
    """Per item: (qtype, logits[:k], target[:k]) as float32 numpy, in the item's option order."""
    model.eval()
    out = []
    for s in range(0, len(items), batch_size):
        chunk = items[s : s + batch_size]
        batch = collate_items(
            [[encode_item(tok, it, max_len, head_max_len) for it in chunk]], tok.pad_token_id
        )
        z = _forward(model, batch, device, None).cpu().numpy()
        mask = batch["marker_mask"].numpy()
        tgt = batch["target"].float().numpy()
        qt = batch["qtype"].numpy()
        for i in range(len(chunk)):
            k = int(mask[i].sum())
            out.append((int(qt[i]), z[i, :k].astype(np.float32), tgt[i, :k].astype(np.float32)))
    return out


def softmax_t(z: np.ndarray, t: float) -> np.ndarray:
    x = z / t
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def temperature_sweep(z, gold, temps, n_bins, prob_floor, seed) -> list[dict[str, float]]:
    """NLL (soft target), ECE on the opt event and on the acc event, mean top prob, per T."""
    fatal = np.zeros_like(gold, dtype=bool)  # not reported here; offline_metrics needs it
    rows = []
    for t in temps:
        m = offline_metrics(
            softmax_t(z, t),
            gold,
            fatal,
            None,
            n_bins=n_bins,
            thresholds=[],
            prob_floor=prob_floor,
            seed=seed,
        )
        rows.append(
            {
                "T": float(t),
                **{k: m[k] for k in ("nll", "ece", "ece_acc", "mean_conf", "opt")},
            }
        )
    return rows


def main(argv: list[str] | None = None) -> Path:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    c = load_yaml(ap.parse_args(argv).config)
    seed_everything(c["seed"])
    run = Run(c["name"], c)
    device = resolve_device(c["device"])
    ckpt = str(REPO_ROOT / c["checkpoint"])
    model, tok, ckpt_cfg = load_checkpoint(ckpt)
    model.to(device)
    data_dir = REPO_ROOT / c["data_dir"]
    metrics: dict[str, Any] = {"device": str(device), "checkpoint": c["checkpoint"], "splits": {}}
    fitted = None
    for split in c["splits"]:  # fit split first (config order), then report splits
        items = load_items(
            tok,
            data_dir / f"{split}.{c['rep']}.jsonl",
            c["max_len"],
            c["head_max_len"],
            limit=c.get("limit"),
            sample_seed=c["seed"] if c.get("limit") else None,
        )
        recs = raw_logits(
            model, tok, items, device, c["max_len"], c["head_max_len"], c["batch_size"]
        )
        ks = {len(z) for _, z, _ in recs}
        if len(ks) != 1:
            raise ValueError(f"{split}: expected one option count, got {ks}")
        z = np.stack([r[1] for r in recs]).astype(float)
        gold = np.stack([r[2] for r in recs]).astype(float)
        run.log(f"{split}: {len(recs)} rows, logits mean |z| {np.abs(z).mean():.2f}", True)
        if split == c["fit_split"]:
            fit = fit_temperature_map([(q, lz, t, len(lz)) for q, lz, t in recs])
            fitted = fit
            payload = calibration_payload(
                fit["temperature"],
                fit["temperature_by_options"],
                model_id_or_path=c["checkpoint"],
                config=ckpt_cfg,  # identity check at load (laya warns if it differs)
            )
            (run.dir / "calibration.json").write_text(json.dumps(payload, indent=2))
            metrics["fit"] = {
                "split": split,
                "n": len(recs),
                "temperature": fit["temperature"],
                "temperature_by_options": fit["temperature_by_options"],
                "temperature_clamped": fit.get("temperature_clamped"),
            }
            run.log(f"fit on {split}: {metrics['fit']}", True)
        t_fit = _applied_t(fitted, recs[0][0], z.shape[1]) if fitted else None
        temps = sorted(set(c["sweep_temperatures"]) | ({t_fit} if t_fit else set()))
        sweep = temperature_sweep(z, gold, temps, c["ece_bins"], c["prob_floor"], c["tie_seed"])
        metrics["splits"][split] = {"n": len(recs), "T_applied": t_fit, "sweep": sweep}
        for r in sweep:
            if r["T"] in (1.0, t_fit):
                run.log(f"  {split} T={r['T']:.3f} " + _fmt(r), True)
        run.save_metrics(metrics)
    run.log(f"run dir: {run.dir.relative_to(REPO_ROOT)}", True)
    run.close()
    return run.dir


def _applied_t(fit: dict, qtype: int, k: int) -> float:
    """The T laya applies for this (type, option count): bucket override, else the type scalar."""
    from laya.common import temp_bucket

    return float(
        fit["temperature_by_options"].get(temp_bucket(qtype, k), fit["temperature"][qtype])
    )


def _fmt(r: dict) -> str:
    return " ".join(f"{k}={r[k]:.4f}" for k in ("nll", "ece", "ece_acc", "mean_conf"))


if __name__ == "__main__":
    main()
