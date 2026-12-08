# SPDX-License-Identifier: Apache-2.0
# See NOTICE for upstream attribution.
"""Block-causal attention masks and per-view cross-entropy."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from foldblock.views import BLOCK_SIZE


def build_two_stream_forward_mask(
    valid_lens: list[int],
    max_len: int,
    block_size: int = BLOCK_SIZE,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Build boolean mask of shape (B, 1, 2*max_len, 2*max_len) for [noisy; clean] streams.

    - Noisy block k attends bidirectionally within noisy block k and to strictly earlier clean blocks < k.
    - Clean block k attends to clean blocks <= k (block-causal).
    - Padding positions (>= valid_len in either stream) attend only to themselves.
    """
    bsz = len(valid_lens)
    n = max_len
    idx = torch.arange(n, device=device)
    q_blk = idx[:, None] // block_size
    k_blk = idx[None, :] // block_size
    same_blk = q_blk == k_blk
    strictly_earlier = q_blk > k_blk
    causal_blk = q_blk >= k_blk

    mask = torch.zeros((bsz, 1, 2 * n, 2 * n), dtype=torch.bool, device=device)
    eye = torch.eye(2 * n, dtype=torch.bool, device=device)
    for i, vlen in enumerate(valid_lens):
        valid = (idx[:, None] < vlen) & (idx[None, :] < vlen)
        mask[i, 0, :n, :n] = valid & same_blk
        mask[i, 0, :n, n:] = valid & strictly_earlier
        mask[i, 0, n:, n:] = valid & causal_blk
        mask[i, 0] |= eye
    return mask


def build_single_stream_reverse_mask(
    t_starts: list[int],
    t_ends: list[int],
    valid_lens: list[int],
    max_len: int,
    block_size: int = BLOCK_SIZE,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Let the target read the prefix and itself. Isolate padding on the diagonal.

    Keep the prefix blind to the target so that the last prefix state can
    predict the first target token without leakage in Fast-dLLM v2.
    """
    bsz = len(valid_lens)
    idx = torch.arange(max_len, device=device)
    blk = idx // block_size
    bc_base = blk[:, None] >= blk[None, :]
    eye = torch.eye(max_len, dtype=torch.bool, device=device)

    mask = torch.zeros((bsz, 1, max_len, max_len), dtype=torch.bool, device=device)
    for i, (ts, te, vlen) in enumerate(zip(t_starts, t_ends, valid_lens)):
        vis = torch.zeros((max_len, max_len), dtype=torch.bool, device=device)
        if ts > 0:
            vis[:ts, :ts] = bc_base[:ts, :ts]
        if te > ts:
            vis[ts:te, :te] = True
        if vlen > te:
            vis[te:vlen, :vlen] = bc_base[te:vlen, :vlen]
        mask[i, 0] = vis | eye
    return mask


def bool_mask_to_additive(mask: torch.Tensor, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Convert boolean visibility mask (True=attend) into additive SDPA mask (0.0 / -inf)."""
    out = torch.zeros(mask.shape, dtype=dtype, device=mask.device)
    return out.masked_fill(~mask, float("-inf"))


def per_view_ce_loss(
    logits: torch.Tensor,
    gold: torch.Tensor,
    owners: torch.Tensor,
    num_views: int,
) -> torch.Tensor:
    """Average token cross-entropy within each view first, then average over views (Eq. 2).
    """
    if logits.numel() == 0:
        return logits.sum() * 0.0
    ce = F.cross_entropy(logits.float(), gold, reduction="none")
    counts = torch.bincount(owners, minlength=num_views).clamp(min=1).to(ce.dtype)
    per_view = torch.zeros(num_views, dtype=ce.dtype, device=ce.device)
    per_view.scatter_add_(0, owners, ce)
    return (per_view / counts).sum() / max(1, num_views)
