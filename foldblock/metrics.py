# SPDX-License-Identifier: Apache-2.0
# See NOTICE for upstream attribution.
"""Case-sensitive ROUGE-1 word recall and substring containment."""
from __future__ import annotations

import string

try:
    from nltk import word_tokenize
except Exception:
    word_tokenize = None

try:
    from rouge import Rouge
    _ROUGE = Rouge()
except Exception:
    _ROUGE = None

STOP_WORDS = frozenset({
    "a", "of", "the", "and", "is", "are", "be", "to", "new", "on", "in", "at", "an", "for",
})


def _tokenize(text: str) -> list[str]:
    if word_tokenize is not None:
        try:
            return word_tokenize(text)
        except LookupError:
            pass
    return text.split()


def normalize_text(text: str) -> str:
    """Remove punctuation and stop words while preserving case."""
    cleaned = "".join(ch for ch in text.strip() if ch not in string.punctuation)
    return " ".join(w for w in _tokenize(cleaned) if w.lower() not in STOP_WORDS)


def _fallback_rouge1_recall(hyp: str, ref: str) -> float:
    ref_set = set(ref.split())
    if not ref_set:
        return 0.0
    hyp_set = set(hyp.split())
    return len(ref_set & hyp_set) / len(ref_set)


def word_recall_score(pred: str, gold: str) -> dict[str, float | bool]:
    """Score ROUGE-1 recall and case-insensitive answer containment."""
    p = normalize_text(pred)
    g = normalize_text(gold)
    if p and g:
        if _ROUGE is not None:
            recall = float(_ROUGE.get_scores(hyps=[p], refs=[g])[0]["rouge-1"]["r"])
        else:
            recall = _fallback_rouge1_recall(p, g)
    else:
        recall = 0.0
    gold_clean = gold.strip().lower()
    contains = bool(gold_clean) and (gold_clean in pred.strip().lower())
    return {"rouge1_recall": recall, "contains_answer": contains}
