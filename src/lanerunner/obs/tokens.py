"""Token count of one Laya sequence, reproduced with the `tokenizers` library (no torch needed).

Layout copied from vendor/laya/laya/common.py (build_head / build_sequence, laya 0.5.12):
[CLS] "<type> question: <instructions>" [SEP] ([MASK] " key: desc")* [SEP] <json state> [SEP].
The state is serialized as `json.dumps(state, ensure_ascii=False)` (common.py:95-98).
Per-option 48-token cap and head truncation are ignored: our head is far below head_max_len.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer


@lru_cache(maxsize=2)
def load_tokenizer(path: str) -> Tokenizer:
    return Tokenizer.from_file(str(Path(path)))


def _n(tok: Tokenizer, text: str) -> int:
    return len(tok.encode(text, add_special_tokens=False).ids)


def head_tokens(tok: Tokenizer, q: dict[str, Any]) -> int:
    n = 1 + _n(tok, f"{q['type']} question: {q['instructions']}") + 1  # [CLS] ... [SEP]
    for k, v in q["criteria"].items():
        n += 1 + _n(tok, f" {k}: {v}")  # [MASK] + option text
    return n + 1  # [SEP]


def sequence_tokens(tok: Tokenizer, state: dict[str, Any], q: dict[str, Any]) -> int:
    return head_tokens(tok, q) + _n(tok, json.dumps(state, ensure_ascii=False)) + 1
