# SPDX-License-Identifier: Apache-2.0
"""Unit tests for FoldBlock views, masks, per-view loss, metrics, and diagnostics."""
from __future__ import annotations

import json
import random
import tempfile
from pathlib import Path

import torch

from foldblock.data import load_corpus
from foldblock.masks import (
    build_single_stream_reverse_mask,
    build_two_stream_forward_mask,
    per_view_ce_loss,
)
from foldblock.metrics import word_recall_score
from foldblock.models import _unwrap_core
from foldblock.views import (
    BLOCK_SIZE,
    FoldedViewConfig,
    build_folded_reverse_view,
    build_forward_view,
    build_spt_text,
    extract_subject_phrases,
    make_view_schedule,
    scrub_textual_echo,
)
from scripts.eval_diagnostics import (
    build_paraphrase_suite,
    load_and_verify_frozen_suite,
    select_clue_swap_pairs,
)
from scripts.train import build_spt_doc

REPO_ROOT = Path(__file__).resolve().parent.parent


class _DummyTokenizer:
    """Deterministic whitespace tokenizer for fast CPU unit tests."""

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {"<pad>": 0, "<eos>": 1, "<mask>": 2}
        self._inv: dict[int, str] = {0: "<pad>", 1: "<eos>", 2: "<mask>"}
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.all_special_ids = [0, 1, 2]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text == " ":
            return [self._get(" ")]
        ids = []
        for tok in text.split():
            ids.append(self._get(tok))
        return ids

    def decode(self, ids: list[int], clean_up_tokenization_spaces: bool = False, skip_special_tokens: bool = False) -> str:
        out = []
        for i in ids:
            if skip_special_tokens and i in self.all_special_ids:
                continue
            out.append(self._inv.get(i, ""))
        return " ".join(x for x in out if x != " ")

    def _get(self, tok: str) -> int:
        if tok not in self._vocab:
            idx = len(self._vocab)
            self._vocab[tok] = idx
            self._inv[idx] = tok
        return self._vocab[tok]


def test_single_stream_reverse_mask_topology_and_zero_shift1_leakage():
    """Prefix is blind to target block A; A is bidirectional and reads the prefix."""
    t_start, t_end, valid_len, max_len = 45, 77, 82, 96
    mask = build_single_stream_reverse_mask([t_start], [t_end], [valid_len], max_len, block_size=32)[0, 0]

    # Prefix [0, t_start) cannot attend to target [t_start, t_end) or beyond (Fast-dLLM shift-1 safety).
    assert not mask[:t_start, t_start:].any(), "prefix leaked into target block"
    assert not mask[t_start - 1, t_start:t_end].any(), "shift-1 boundary h[t_start-1] saw target"

    # Target block [t_start, t_end) attends to prefix + self, blind to tail and padding.
    assert mask[t_start:t_end, :t_end].all(), "target block missing prefix or self attention"
    assert not mask[t_start:t_end, t_end:].any(), "target block leaked into tail or padding"

    # Right-padding [valid_len, max_len) stays isolated to diagonal self-attention.
    pad_rows = mask[valid_len:, :]
    expected_eye = torch.zeros_like(pad_rows)
    for r in range(max_len - valid_len):
        expected_eye[r, valid_len + r] = True
    assert torch.equal(pad_rows, expected_eye), "right-padding not isolated"


def test_two_stream_forward_mask_blocks_future_cross_block_attention():
    """In native 2L block-causal mask, noisy block 0 cannot see clean block 1 (Observation 1)."""
    mask = build_two_stream_forward_mask([70], max_len=96, block_size=32)[0, 0]
    n = 96
    # Noisy block 0 (0..31) -> noisy block 0 allowed, noisy block 1 blocked
    assert mask[:32, :32].all()
    assert not mask[:32, 32:64].any()
    # Noisy block 0 (0..31) -> clean block 0 (n..n+31) and clean block 1 (n+32..n+63) BOTH blocked
    assert not mask[:32, n : n + 64].any()
    # Noisy block 1 (32..63) -> clean block 0 (n..n+31) allowed, clean block 1 (n+32..n+63) blocked
    assert mask[32:64, n : n + 32].all()
    assert not mask[32:64, n + 32 : n + 64].any()


def test_folded_view_construction_echo_drop_and_heavy_masking():
    """Verify FoldBlock view builds intact single-stream sequence with zero clean stream & echo filtering."""
    tk = _DummyTokenizer()
    text = (
        "Mara Louise Ellison was born on April 12, 2041 in Tulsa, OK and grew up near the river valley with her family. "
        "Mara Louise Ellison later visited Berlin for a conference. "
        "She completed her studies at Rice University. "
        "She majored in Civil Engineering. "
        "She worked for Horizon Grid Systems. "
        "She pursued her career in Austin, TX."
    )
    pre = tk.encode("Write a short biography.")
    body = tk.encode(text)
    tail = [tk.eos_token_id]
    doc = {
        "idx": 0, "person": 0, "text": text,
        "pre": pre, "body": body, "tail": tail,
        "fwd_clean": pre + body + tail,
        "body_start": len(pre), "body_end": len(pre) + len(body),
    }

    # Verify echo extraction & scrubbing
    phrases = extract_subject_phrases(text)
    assert any("Mara Louise Ellison" in p for p in phrases)
    scrubbed, _ = scrub_textual_echo(text, "Mara Louise Ellison later visited Berlin.")
    assert "Mara Louise Ellison" not in scrubbed and "the subject" in scrubbed

    rng = random.Random(3407)
    cfg = FoldedViewConfig(block_size=16, full_mask_prob=0.5, echo_filter="drop_sent")
    full_masked = 0
    trials = 100
    for _ in range(trials):
        rv = build_folded_reverse_view(doc, tk, mask_id=2, banned_ids={0, 1, 2}, rng=rng, cfg=cfg, sep_ids=[])
        assert rv is not None
        assert "clean_ids" not in rv, "single-stream reverse view should not carry clean_ids"
        assert all(rv["ids"][p] == 2 for p in rv["targets"]), "every supervised position should be masked"
        prefix_text = tk.decode(rv["ids"][len(pre) : rv["t_start"]])
        # Echo sentence repeating the name verbatim should have been dropped
        assert "Berlin" not in prefix_text
        if len(rv["targets"]) == (rv["t_end"] - rv["t_start"]):
            full_masked += 1

    # With 50% full-block masking + Beta(3,1), full-masked rate must clearly exceed 50%
    assert full_masked >= 40

    # Verify all-echo suffix falls back to scrubbing instead of re-introducing verbatim subject echoes
    all_echo_text = (
        "Ada Example was born in Rome in 2040 and grew up by the coast. "
        "Ada Example studied physics in Zurich. "
        "Ada Example worked at Solar Labs in Milan."
    )
    ae_body = tk.encode(all_echo_text)
    ae_doc = {
        "idx": 1, "person": 1, "text": all_echo_text,
        "pre": pre, "body": ae_body, "tail": tail,
        "fwd_clean": pre + ae_body + tail,
        "body_start": len(pre), "body_end": len(pre) + len(ae_body),
    }
    rv_ae = build_folded_reverse_view(
        ae_doc, tk, mask_id=2, banned_ids={0, 1, 2}, rng=random.Random(7),
        cfg=FoldedViewConfig(block_size=12, full_mask_prob=0.5, echo_filter="drop_sent"),
        sep_ids=[],
    )
    assert rv_ae is not None
    ae_prefix = tk.decode(rv_ae["ids"][len(pre) : rv_ae["t_start"]])
    assert "Ada Example" not in ae_prefix, f"All-echo suffix leaked raw subject: {ae_prefix!r}"

    # Verify forward view builds both noisy and clean streams
    fv = build_forward_view(doc, mask_id=2, banned_ids={0, 1, 2}, rng=rng, block_size=16)
    assert len(fv["ids"]) == len(fv["clean_ids"]) and len(fv["targets"]) >= 1


def test_spt_schedule_and_per_view_loss():
    rng = random.Random(42)
    text = "Sentence one. Sentence two. Sentence three. Sentence four."
    perm = build_spt_text(text, rng)
    assert perm != text and set(perm.split()) == set(text.split())

    # Verify SPT 3-way mixture (original / reversed / randomly shuffled)
    tk = _DummyTokenizer()
    doc = {"text": text, "pre": [0], "body": tk.encode(text), "tail": [1], "fwd_clean": [0] + tk.encode(text) + [1]}
    rev_expected = "Sentence four. Sentence three. Sentence two. Sentence one."
    seen_orig = seen_rev = seen_other = 0
    for _ in range(90):
        out_t = build_spt_doc(doc, tk, rng)["text"]
        if out_t == text:
            seen_orig += 1
        elif out_t == rev_expected:
            seen_rev += 1
        else:
            seen_other += 1
    assert seen_orig > 10 and seen_rev > 10 and seen_other > 10

    sched = make_view_schedule({0: [0, 1], 1: [2, 3]}, views_per_entity=120, seed=3407)
    assert len(sched) == 240
    assert sum(1 for x in sched if x in (0, 1)) == 120
    assert sum(1 for x in sched if x in (2, 3)) == 120

    logits = torch.randn(5, 11, requires_grad=True)
    gold = torch.tensor([1, 2, 3, 4, 5])
    owners = torch.tensor([0, 0, 0, 1, 1])
    loss = per_view_ce_loss(logits, gold, owners, num_views=2)
    loss.backward()
    assert torch.isfinite(loss) and logits.grad is not None


def test_peft_unwrap_and_microbatch_gradient_equivalence():
    """Ensure `_unwrap_core` peels PeftModel proxy layers and 3+1 microbatching matches full-batch gradients."""

    class _DummyDecoder:
        pass

    class _DummyCausalLM:
        def __init__(self) -> None:
            self.model = _DummyDecoder()
            self.lm_head = object()

    class _DummyPeftProxy:
        """Simulates PeftModel: defines `.model` (LoraModel) AND proxies `.lm_head` via __getattr__."""

        def __init__(self, base_lm: _DummyCausalLM) -> None:
            self.model = base_lm  # Mirrors PeftModel -> LoraModel -> base CausalLM
            self._base = base_lm

        def get_base_model(self) -> _DummyCausalLM:
            return self._base

        def __getattr__(self, item: str):
            return getattr(self._base, item)

    real_lm = _DummyCausalLM()
    wrapped = _DummyPeftProxy(real_lm)
    assert _unwrap_core(wrapped) is real_lm
    assert _unwrap_core(real_lm) is real_lm

    # Gradient parity: full 4-view loss vs (3-view + 1-view) weighted microbatching
    torch.manual_seed(0)
    w_full = torch.randn(8, 11, requires_grad=True)
    w_micro = w_full.detach().clone().requires_grad_(True)
    gold = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8])
    owners = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
    per_view_ce_loss(w_full, gold, owners, num_views=4).backward()
    (per_view_ce_loss(w_micro[:6], gold[:6], owners[:6], num_views=3) * (3 / 4)).backward()
    (per_view_ce_loss(w_micro[6:], gold[6:], torch.zeros(2, dtype=torch.long), num_views=1) * (1 / 4)).backward()
    assert torch.allclose(w_full.grad, w_micro.grad, atol=1e-6)


def test_metrics_case_sensitivity_and_diagnostics_invariants():
    # Official scorer preserves case so wrong generic word 'city' does not match capitalized 'City'
    assert word_recall_score("The person was born in the city of Cape Coral.", "Kansas City, KS")["rouge1_recall"] == 0.0
    assert word_recall_score("Mara Louise Ellison worked at Horizon.", "Mara Louise Ellison")["rouge1_recall"] == 1.0
    assert word_recall_score("Any text here", "") == {"rouge1_recall": 0.0, "contains_answer": False}

    corpus = load_corpus(REPO_ROOT / "data" / "example_bio.json")
    s1 = build_paraphrase_suite(corpus, max_items=4)
    s2 = build_paraphrase_suite(corpus, max_items=4)
    assert s1["md5"] == s2["md5"]
    assert len(s1["conditions"]["orig"]) == 4
    assert len(s1["conditions"]["paraphrase"]) == 12
    assert len(s1["conditions"]["clue_reword"]) == 4
    assert len(s1["conditions"]["n_clues_1"]) == 4
    assert len(s1["conditions"]["attr_to_attr"]) == 4

    # Frozen suite MD5 verification must pass intact files and reject tampering
    with tempfile.TemporaryDirectory() as tmp:
        fp = Path(tmp) / "frozen.json"
        fp.write_text(json.dumps(s1, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        verified = load_and_verify_frozen_suite(fp, expected_dataset="Biography")
        assert verified["md5"] == s1["md5"]

        tampered = json.loads(fp.read_text(encoding="utf-8"))
        tampered["conditions"]["orig"][0]["question"] += " tampered"
        fp.write_text(json.dumps(tampered, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        failed = False
        try:
            load_and_verify_frozen_suite(fp, expected_dataset="Biography")
        except ValueError:
            failed = True
        assert failed, "tampered frozen suite should raise ValueError"

    pairs_1 = select_clue_swap_pairs(corpus, max_items=1)
    assert len(pairs_1) == 1 and pairs_1[0][0]["person"] != pairs_1[0][1]["person"]
    pairs_4 = select_clue_swap_pairs(corpus, max_items=4)
    assert len(pairs_4) == 4 and all(q["person"] != oq["person"] for q, oq in pairs_4)
