# SPDX-License-Identifier: Apache-2.0
# See NOTICE for upstream attribution.
"""Training view construction for FoldBlock, Standard FT, and SPT (Algorithm 1)."""
from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass
from typing import Any

BLOCK_SIZE = 32

_STOP_WORDS = frozenset({
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "and", "or",
    "is", "was", "are", "were", "be", "been", "by", "with", "from", "as",
    "that", "this", "it", "its", "his", "her", "she", "he", "they", "their",
    "has", "have", "had", "into", "about", "also", "part", "series", "episode",
    "below", "self", "introduction", "work", "born", "date", "life", "world",
    "city", "university", "major", "company",
})


@dataclass(frozen=True)
class FoldedViewConfig:
    """Sampling and masking settings for reverse views."""

    block_size: int = BLOCK_SIZE
    block0_prob: float = 0.75
    clue_keep_prob: float = 0.65
    min_keep_clues: int = 2
    full_mask_prob: float = 0.50
    beta_alpha: float = 3.0
    echo_filter: str = "drop_sent"  # "drop_sent" | "rewrite" | "none"
    whole_span_mask: bool = True


def split_sentences(text: str) -> list[str]:
    """Split text into sentence-level clue units."""
    s = text.strip()
    if not s:
        return []
    parts = [u.strip() for u in re.split(r"(?<=[.!?])\s+|\n+", s) if u.strip()]
    if len(parts) >= 2:
        return parts
    clauses = [u.strip() for u in re.split(r"[;]\s+|\s+--\s+", s) if u.strip()]
    return clauses if len(clauses) >= 2 else [s]


def build_spt_text(text: str, rng: random.Random) -> str:
    """Shuffle sentence units for the SPT baseline."""
    units = split_sentences(text)
    if len(units) < 2:
        return text
    perm = list(units)
    for _ in range(6):
        rng.shuffle(perm)
        if perm != units:
            break
    if perm == units:
        perm = perm[1:] + perm[:1]
    return " ".join(perm)


def extract_subject_phrases(target_text: str) -> list[str]:
    """Extract leading subject/title phrases from target block A."""
    first_sent = re.split(r"(?<=[.!?])\s+|\n+", target_text.strip())[0]
    phrases: set[str] = set()

    m_intro = re.search(r"self-introduction of\s+([A-Z][A-Za-z0-9\-' ]{2,50}?)(?:[.!,;]|$)", first_sent)
    if m_intro:
        phrases.add(m_intro.group(1).strip())

    m_lead = re.match(
        r"^([A-Z][^.!?,;]{1,65}?)(?:'s\b|\s+(?:is|was|are|were|has|had|serves|served|follows|"
        r"represents|forms|refers|appeared|debuted|began|started|entered|completed|graduated|was\s+born)\b)",
        first_sent,
    )
    if m_lead:
        cand = m_lead.group(1).strip().strip("\"' ")
        if len(cand) >= 3 and len(cand.split()) <= 8:
            phrases.add(cand)

    head = first_sent[:90]
    for m in re.finditer(
        r"\b([A-Z][A-Za-z0-9'\-]*(?:\s+(?:of|the|and|in|on|for|to|a|an|de|van|von|[A-Z][A-Za-z0-9'\-]*)){1,6})\b",
        head,
    ):
        phrase = m.group(1).strip()
        words = [w.lower().strip("'\".:,;") for w in phrase.split()]
        while words and words[-1] in _STOP_WORDS:
            words.pop()
            phrase = " ".join(phrase.split()[:-1])
        non_stop = [w for w in words if w not in _STOP_WORDS and len(w) >= 2]
        if len(non_stop) >= 2 and len(phrase) >= 5:
            phrases.add(phrase)

    return sorted(phrases, key=len, reverse=True)


def scrub_textual_echo(target_text: str, suffix_text: str) -> tuple[str, list[str]]:
    """Replace verbatim repetitions of opening subject phrases in suffix_text."""
    phrases = extract_subject_phrases(target_text)
    out = suffix_text
    for ph in phrases:
        pat = re.compile(r"(?<!\w)" + re.escape(ph) + r"(?!\w)", flags=re.IGNORECASE)
        out = pat.sub("the subject", out)
    return out, phrases


def _find_phrase_token_spans(tokenizer: Any, target_ids: list[int], phrases: list[str]) -> list[list[int]]:
    spans: list[list[int]] = []
    n = len(target_ids)
    for ph in phrases:
        for variant in (ph, " " + ph):
            sub = tokenizer.encode(variant, add_special_tokens=False)
            m = len(sub)
            if m < 2 or m > n:
                continue
            for i in range(n - m + 1):
                if target_ids[i : i + m] == sub:
                    spans.append(list(range(i, i + m)))
    return spans


def _tokenize_clue_units(tokenizer: Any, text: str, fallback_ids: list[int], block_size: int) -> list[list[int]]:
    units = split_sentences(text)
    if len(units) >= 2:
        toks = [tokenizer.encode(u, add_special_tokens=False) for u in units]
        toks = [x for x in toks if x]
        if len(toks) >= 2:
            return toks
    ids = tokenizer.encode(text, add_special_tokens=False) if text.strip() else list(fallback_ids)
    if len(ids) <= block_size // 2:
        return [ids] if ids else []
    return [ids[i : i + block_size] for i in range(0, len(ids), block_size) if ids[i : i + block_size]]


def build_forward_view(
    doc: dict[str, Any],
    mask_id: int,
    banned_ids: set[int],
    rng: random.Random,
    pad_to_block: bool = False,
    pad_id: int = 0,
    block_size: int = BLOCK_SIZE,
) -> dict[str, Any]:
    """Construct a native two-stream forward view with per-block U(0,1) masking (Eq. 1)."""
    clean = list(doc["fwd_clean"])
    valid_len = len(clean)
    if pad_to_block and len(clean) % block_size != 0:
        clean = clean + [pad_id] * (block_size - len(clean) % block_size)

    body_start = int(doc["body_start"])
    body_end = int(doc["body_end"])
    noisy = list(clean)
    targets: list[int] = []

    n_blocks = math.ceil(valid_len / block_size)
    for blk in range(n_blocks):
        lo = max(body_start, blk * block_size)
        hi = min(body_end, (blk + 1) * block_size)
        if lo >= hi:
            continue
        eligible = [p for p in range(lo, hi) if clean[p] not in banned_ids]
        if not eligible:
            continue
        t = rng.random()
        picked = [p for p in eligible if rng.random() < t]
        if not picked:
            picked = [rng.choice(eligible)]
        for p in picked:
            noisy[p] = mask_id
            targets.append(p)

    targets.sort()
    if not targets:
        fallback = [p for p in range(body_start, body_end) if clean[p] not in banned_ids]
        if not fallback:
            raise ValueError(f"Document idx={doc.get('idx')} has no maskable non-special body tokens.")
        p0 = rng.choice(fallback)
        noisy[p0] = mask_id
        targets = [p0]

    return {
        "ids": noisy,
        "clean_ids": clean,
        "targets": targets,
        "gold": [clean[p] for p in targets],
        "valid_len": valid_len,
    }


def build_folded_reverse_view(
    doc: dict[str, Any],
    tokenizer: Any,
    mask_id: int,
    banned_ids: set[int],
    rng: random.Random,
    cfg: FoldedViewConfig = FoldedViewConfig(),
    sep_ids: list[int] | None = None,
    pad_to_block: bool = False,
    pad_id: int = 0,
) -> dict[str, Any] | None:
    """Construct a FoldBlock 1L single-stream folded reverse view (no clean stream)."""
    body: list[int] = doc["body"]
    n_body = len(body)
    if n_body < 6:
        return None

    b = cfg.block_size
    if n_body < int(1.5 * b):
        t_lo = 0
        t_hi = max(6, min(b, int(round(n_body * 0.45))))
    else:
        max_blks = (n_body - 1) // b
        if max_blks == 1 or rng.random() < cfg.block0_prob:
            t_lo, t_hi = 0, b
        else:
            blk_idx = rng.randint(1, max_blks - 1)
            t_lo = blk_idx * b
            t_hi = min(n_body, t_lo + b)

    target_ids = body[t_lo:t_hi]
    suffix_ids = body[t_hi:]
    if not target_ids or not suffix_ids:
        return None

    # Reuse tokenized clues and subject spans across views of the same slice.
    cache_key = ("_fb_cache", t_lo, t_hi, cfg.echo_filter, cfg.whole_span_mask)
    cached = doc.get(cache_key)
    if cached is None:
        target_text = tokenizer.decode(target_ids, clean_up_tokenization_spaces=False)
        suffix_text = tokenizer.decode(suffix_ids, clean_up_tokenization_spaces=False)
        phrases = extract_subject_phrases(target_text) if (t_lo == 0 and (cfg.echo_filter != "none" or cfg.whole_span_mask)) else []

        if cfg.echo_filter == "drop_sent" and phrases:
            raw_units = split_sentences(suffix_text)
            kept_units = [
                u for u in raw_units
                if not any(re.search(r"(?<!\w)" + re.escape(ph) + r"(?!\w)", u, flags=re.IGNORECASE) for ph in phrases)
            ]
            if kept_units:
                if len(kept_units) >= 2:
                    chunks = [x for x in (tokenizer.encode(u, add_special_tokens=False) for u in kept_units) if x]
                else:
                    chunks = _tokenize_clue_units(tokenizer, " ".join(kept_units), suffix_ids, b)
            else:
                # Scrub repeated names if filtering would remove every clue.
                scrubbed, _ = scrub_textual_echo(target_text, suffix_text)
                chunks = _tokenize_clue_units(tokenizer, scrubbed, suffix_ids, b)
        elif cfg.echo_filter == "rewrite" and phrases:
            scrubbed, _ = scrub_textual_echo(target_text, suffix_text)
            chunks = _tokenize_clue_units(tokenizer, scrubbed, suffix_ids, b)
        else:
            chunks = _tokenize_clue_units(tokenizer, suffix_text, suffix_ids, b)

        subj_spans = _find_phrase_token_spans(tokenizer, target_ids, phrases) if (cfg.whole_span_mask and phrases) else []
        cached = (chunks, subj_spans)
        doc[cache_key] = cached
    else:
        chunks, subj_spans = cached

    if not chunks:
        return None

    if len(chunks) > 1:
        n_ch = len(chunks)
        kept_idx = [i for i in range(n_ch) if rng.random() < cfg.clue_keep_prob]
        min_k = min(max(1, cfg.min_keep_clues), n_ch)
        if len(kept_idx) < min_k:
            rem = [i for i in range(n_ch) if i not in set(kept_idx)]
            rng.shuffle(rem)
            kept_idx.extend(rem[: min_k - len(kept_idx)])
        rng.shuffle(kept_idx)
        kept_chunks = [chunks[i] for i in kept_idx]
    else:
        kept_chunks = list(chunks)

    sep = list(sep_ids) if sep_ids is not None else tokenizer.encode(" ", add_special_tokens=False)
    clue_ids: list[int] = []
    for idx_c, ch in enumerate(kept_chunks):
        if idx_c > 0 and sep:
            clue_ids.extend(sep)
        clue_ids.extend(ch)

    pre = list(doc["pre"])
    tail = list(doc["tail"])
    prefix_body = clue_ids + (sep if sep else [])
    t_start = len(pre) + len(prefix_body)
    t_end = t_start + len(target_ids)
    rev_clean = pre + prefix_body + list(target_ids) + tail
    valid_len = len(rev_clean)

    if pad_to_block and len(rev_clean) % b != 0:
        rev_clean = rev_clean + [pad_id] * (b - len(rev_clean) % b)

    cand = [p for p in range(t_start, t_end) if rev_clean[p] not in banned_ids]
    if not cand:
        return None

    # Full masking matches the start of block diffusion decoding.
    if rng.random() < cfg.full_mask_prob:
        rev_targets = list(cand)
    else:
        r = rng.betavariate(cfg.beta_alpha, 1.0)
        picked = {p for p in cand if rng.random() < r}
        if not picked:
            picked.add(rng.choice(cand))
        if cfg.whole_span_mask and subj_spans:
            for sp in subj_spans:
                abs_sp = [t_start + rel for rel in sp if (t_start + rel) in cand]
                if abs_sp and any(p in picked for p in abs_sp):
                    picked.update(abs_sp)
        rev_targets = sorted(picked)

    rev_ids = list(rev_clean)
    for p in rev_targets:
        rev_ids[p] = mask_id

    return {
        "ids": rev_ids,
        "targets": rev_targets,
        "gold": [rev_clean[p] for p in rev_targets],
        "t_start": t_start,
        "t_end": t_end,
        "valid_len": valid_len,
    }


def make_view_schedule(
    by_entity: dict[Any, list[int]],
    views_per_entity: int = 240,
    seed: int = 3407,
) -> list[int]:
    """Build a balanced document-index schedule with an exact per-entity view budget."""
    rng = random.Random(seed)
    entities = sorted(by_entity.keys())
    per_ent_draws: dict[Any, list[int]] = {}
    for ent in entities:
        dlist = list(by_entity[ent])
        draws: list[int] = []
        while len(draws) < views_per_entity:
            shuffled = list(dlist)
            rng.shuffle(shuffled)
            draws.extend(shuffled)
        per_ent_draws[ent] = draws[:views_per_entity]

    schedule: list[int] = []
    for round_idx in range(views_per_entity):
        order = list(entities)
        rng.shuffle(order)
        for ent in order:
            schedule.append(per_ent_draws[ent][round_idx])
    return schedule
