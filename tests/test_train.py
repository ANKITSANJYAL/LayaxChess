"""Stage 4 trainer: checkpoint config, option permutation, and a tiny-model end-to-end check."""

import json
import random

import pytest
import torch

from lanerunner.data.items import build_row
from lanerunner.game.rules import ACTION_NAMES, REPO_ROOT
from lanerunner.obs.encode import QUESTION_ID
from lanerunner.train.finetune import finetuned_config, train

BASE = REPO_ROOT / "vendor/laya-hf"
needs_base = pytest.mark.skipif(not BASE.exists(), reason="vendor laya checkpoint not downloaded")
DATA = REPO_ROOT / "runs/20261204-145413_stage2_data/data"


def test_finetuned_config_drops_bucket_temperature():
    base = (
        json.loads((BASE / "rl_agent_config.json").read_text())
        if BASE.exists()
        else {"temperature": [1.6, 1.2, 1.9], "temperature_by_options": {"choice:3-5": 1.76}}
    )
    cfg = finetuned_config(base, 512, 192, {"run_id": "x"})
    assert cfg["temperature"] == [1.0, 1.0, 1.0]
    assert "temperature_by_options" not in cfg  # else choice:3-5 (T=1.76) overrides our 5 options
    assert "temperature_by_options" in base or not BASE.exists()  # base untouched


def _tok():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(BASE / "tokenizer"))


def _rows(n: int, cfg):
    path = DATA / "train.records.jsonl"
    with path.open() as f:
        recs = [json.loads(next(f)) for _ in range(n)]
    rng = random.Random(0)
    return [build_row(r, "r2", cfg, rng) for r in recs]


@needs_base
@pytest.mark.skipif(not DATA.exists(), reason="stage 2 data not built")
def test_label_mass_follows_option_under_laya_permutation(cfg):
    """encode_item permutes slots; each slot's target must belong to the option in that slot."""
    from laya.train import encode_item, items_from_rows

    tok = _tok()
    rows = _rows(20, cfg)
    items, skipped = items_from_rows(tok, rows, 512, 192)
    assert not skipped and len(items) == len(rows)
    rng = random.Random(1)
    for row, it in zip(rows, items, strict=True):
        keys = list(row["questions"][QUESTION_ID]["criteria"])
        gold = row["gold"][QUESTION_ID]["probabilities"]
        order = list(range(5))
        rng.shuffle(order)
        enc = encode_item(tok, it, 512, 192, order)
        for slot, m in enumerate(enc["markers"]):
            text = tok.decode(enc["ids"][m + 1 : m + 4]).strip()
            key = keys[order[slot]]
            assert text.startswith(key), (text, key)
            assert enc["target"][slot] == pytest.approx(gold[key])


def test_option_shuffle_is_active_for_our_items(cfg):
    """Training's draw_option_order must really permute our items (else shuffling is a no-op)."""
    from laya.train import draw_option_order, items_from_rows

    items, _ = items_from_rows(_tok(), _rows(20, cfg), 512, 192)
    rng = random.Random(0)
    orders = [draw_option_order(it, rng, ("choice",)) for it in items]
    assert all(o is not None and sorted(o) == list(range(5)) for o in orders)
    assert any(list(o) != list(range(5)) for o in orders)  # not always the identity


@pytest.mark.slow
@needs_base
@pytest.mark.skipif(not DATA.exists(), reason="stage 2 data not built")
def test_tiny_model_trains_saves_and_loads_with_laya(cfg, tmp_path):
    """Spike without the 1.6 GB model: train a 2-layer encoder, save it in laya's layout, reload
    with laya.load, and check the agent's probabilities equal softmax(raw logits) (T = 1)."""
    import laya
    from laya.common import DecisionModel
    from laya.train import items_from_rows, save_checkpoint
    from transformers import AutoModel, ModernBertConfig

    tok = _tok()
    torch.manual_seed(0)
    ecfg = ModernBertConfig(
        vocab_size=len(tok),
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=128,
        pad_token_id=tok.pad_token_id,
        cls_token_id=tok.cls_token_id,
        sep_token_id=tok.sep_token_id,
    )
    model = DecisionModel(AutoModel.from_config(ecfg, attn_implementation="sdpa"), 1, 2)
    rows = _rows(16, cfg)
    items, _ = items_from_rows(tok, rows, 512, 192)
    c = dict(
        seed=0,
        amp_dtype="none",
        gradient_checkpointing=False,
        encoder_lr=1e-3,
        head_lr=1e-3,
        min_lr=1e-5,
        weight_decay=0.0,
        grad_clip=1.0,
        epochs=3,
        micro_batch=8,
        val_batch_size=16,
        grad_accum=1,
        loss="rlcd",
        rl_samples=4,
        sigma_start=0.4,
        sigma_end=0.1,
        w_sph=0.75,
        w_rps=1.0,
        shuffle_options=["choice"],
        max_len=512,
        head_max_len=192,
        log_every=0,
        abort_check_step=None,
        expected_minutes=None,
        abort_factor=1.5,
        max_steps=None,
    )
    m = train(model, tok, items, items[:8], c, torch.device("cpu"), log=lambda _: None)
    assert m["micro_steps"] == 6 and m["updates"] == 6
    assert m["epochs"][-1]["val_nll"] < m["epochs"][0]["val_nll"] + 0.5  # finite, not exploding

    base = json.loads((BASE / "rl_agent_config.json").read_text())
    base["head_layers"] = 1
    ckpt = tmp_path / "ckpt"
    save_checkpoint(model, tok, finetuned_config(base, 512, 192, {}), str(ckpt))

    agent = laya.load(str(ckpt), device="cpu", vegaml=False)
    row = build_row(json.loads((DATA / "val.records.jsonl").open().readline()), "r2", cfg)
    got = agent.predict(row["state"], row["questions"])["answers"][QUESTION_ID]["probabilities"]
    from laya.common import collate_items
    from laya.train import encode_item

    it, _ = items_from_rows(tok, [row], 512, 192)
    batch = collate_items([[encode_item(tok, it[0], 512, 192)]], tok.pad_token_id)
    model.half().float().eval()  # checkpoint is stored in fp16
    with torch.no_grad():
        logits, _ = model(
            *[
                batch[k]
                for k in ("input_ids", "attention_mask", "marker_pos", "marker_mask", "qtype")
            ]
        )
    want = torch.softmax(logits[0, :5], -1).tolist()
    for k, p in zip(ACTION_NAMES, want, strict=True):
        assert got[k] == pytest.approx(p, abs=2e-4)  # laya rounds to 1e-4
