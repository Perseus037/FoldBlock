# SPDX-License-Identifier: Apache-2.0
# See NOTICE for upstream attribution.
"""Corpus loading and model-aware document tokenization."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

DEFAULT_INSTRUCTIONS = {
    "Biography": "Write a short biography.",
    "LongBioBench": "Write a short biography.",
    "SynthLang": "Write a short language profile.",
    "SynthWorldsNonperson": "Write a short encyclopedia entry.",
}


def load_corpus(path: str | Path) -> dict[str, Any]:
    """Load a benchmark JSON file containing `documents`, `questions`, and `fixed` splits."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("documents", "questions", "fixed"):
        if key not in data:
            raise ValueError(f"Corpus {path} is missing required key '{key}'")
    return data


def format_user_prompt(tokenizer: Any, model_type: str, user_text: str) -> list[int]:
    """Encode a single user turn ending at the assistant generation boundary."""
    msgs = [{"role": "user", "content": user_text}]
    kwargs: dict[str, Any] = {"tokenize": True, "add_generation_prompt": True}
    if model_type == "sdar":
        kwargs["enable_thinking"] = False
    try:
        out = tokenizer.apply_chat_template(msgs, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking", None)
        out = tokenizer.apply_chat_template(msgs, **kwargs)
    if hasattr(out, "input_ids"):
        return list(out.input_ids)
    return list(out)


def get_eos_tail(tokenizer: Any, model_type: str) -> list[int]:
    if model_type == "llada":
        role_end = tokenizer.convert_tokens_to_ids("<|role_end|>")
        unk_id = getattr(tokenizer, "unk_token_id", None)
        if role_end is not None and role_end >= 0 and role_end != unk_id:
            return [int(role_end)]
    eos = tokenizer.eos_token_id
    if isinstance(eos, list):
        return [int(eos[0])]
    return [int(eos)] if eos is not None else []


def encode_documents(
    corpus: dict[str, Any],
    tokenizer: Any,
    model_type: str,
    instruction: str | None = None,
) -> tuple[list[dict[str, Any]], dict[Any, list[int]]]:
    """Tokenize documents for view construction and index them by entity."""
    dataset_name = str(corpus.get("dataset", "Biography"))
    inst = instruction or DEFAULT_INSTRUCTIONS.get(dataset_name, "Write a short biography.")
    pre = format_user_prompt(tokenizer, model_type, inst)
    tail = get_eos_tail(tokenizer, model_type)

    docs: list[dict[str, Any]] = []
    by_entity: dict[Any, list[int]] = defaultdict(list)
    for row in corpus["documents"]:
        text = str(row["text"])
        body = list(tokenizer.encode(text, add_special_tokens=False))
        fwd_clean = pre + body + tail
        doc = {
            "idx": len(docs),
            "person": row["person"],
            "text": text,
            "instruction": inst,
            "pre": pre,
            "body": body,
            "tail": tail,
            "fwd_clean": fwd_clean,
            "body_start": len(pre),
            "body_end": len(pre) + len(body),
        }
        by_entity[row["person"]].append(doc["idx"])
        docs.append(doc)
    return docs, dict(by_entity)
