# SPDX-License-Identifier: Apache-2.0
# See NOTICE for upstream attribution.
"""FoldBlock single-stream training views and masks for block diffusion models."""

from foldblock.masks import (
    build_single_stream_reverse_mask,
    build_two_stream_forward_mask,
    per_view_ce_loss,
)
from foldblock.metrics import normalize_text, word_recall_score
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

__all__ = [
    "BLOCK_SIZE",
    "FoldedViewConfig",
    "build_folded_reverse_view",
    "build_forward_view",
    "build_single_stream_reverse_mask",
    "build_spt_text",
    "build_two_stream_forward_mask",
    "extract_subject_phrases",
    "make_view_schedule",
    "normalize_text",
    "per_view_ce_loss",
    "scrub_textual_echo",
    "word_recall_score",
]
