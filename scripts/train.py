#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# See NOTICE for upstream attribution.
"""Train FoldBlock, Standard FT, or SPT."""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from foldblock.data import encode_documents, load_corpus
from foldblock.models import BlockDiffusionWrapper
from foldblock.views import (
    BLOCK_SIZE,
    FoldedViewConfig,
    build_folded_reverse_view,
    build_forward_view,
    build_spt_text,
    make_view_schedule,
    split_sentences,
)


def cosine_lr(step: int, total_steps: int, peak_lr: float, warmup_ratio: float = 0.05) -> float:
    warm = max(1, math.ceil(warmup_ratio * total_steps))
    if step <= warm:
        return peak_lr * (step / warm)
    progress = min(1.0, (step - warm) / max(1, total_steps - warm))
    return peak_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def build_spt_doc(doc: dict, tokenizer, rng: random.Random) -> dict:
    """Sample original, reversed, or shuffled sentence order for SPT."""
    r = rng.random()
    if r < 1.0 / 3.0:
        return doc
    if r < 2.0 / 3.0:
        units = split_sentences(doc["text"])
        perm_text = " ".join(reversed(units)) if len(units) >= 2 else doc["text"]
    else:
        perm_text = build_spt_text(doc["text"], rng)
    body = list(tokenizer.encode(perm_text, add_special_tokens=False))
    pre = list(doc["pre"])
    tail = list(doc["tail"])
    return {
        **doc,
        "text": perm_text,
        "body": body,
        "fwd_clean": pre + body + tail,
        "body_start": len(pre),
        "body_end": len(pre) + len(body),
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train block diffusion models with FoldBlock / Standard FT / SPT.")
    ap.add_argument("--model", choices=["fast", "sdar", "llada"], required=True)
    ap.add_argument("--model-path", default=None, help="Optional local path or custom HF repo ID.")
    ap.add_argument("--method", choices=["foldblock", "standard", "spt"], default="foldblock")
    ap.add_argument("--data", required=True, help="Path to benchmark JSON corpus.")
    ap.add_argument("--output", required=True, help="Output directory for LoRA adapter and logs.")
    ap.add_argument("--views-per-entity", type=int, default=240, help="Total training views per entity (default: 240).")
    ap.add_argument("--batch-size", type=int, default=8, help="Views per optimizer step (default: 8 = 4 fwd-rev pairs).")
    ap.add_argument("--micro-batch", type=int, default=4, help="Max views per micro-forward pass.")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--max-steps", type=int, default=0, help="Optional cap on steps for quick smoke runs.")
    ap.add_argument("--block0-prob", type=float, default=0.75)
    ap.add_argument("--clue-keep-prob", type=float, default=0.65)
    ap.add_argument("--full-mask-prob", type=float, default=0.50)
    ap.add_argument("--beta-alpha", type=float, default=3.0)
    ap.add_argument("--echo-filter", choices=["drop_sent", "rewrite", "none"], default="drop_sent")
    ap.add_argument("--merge-and-save", action="store_true", help="Merge LoRA into base weights when saving.")
    ap.add_argument("--local-files-only", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.views_per_entity < 1 or args.batch_size < 1 or args.micro_batch < 1:
        raise ValueError("views_per_entity, batch_size, and micro_batch must be >= 1.")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    corpus = load_corpus(args.data)
    wrapper = BlockDiffusionWrapper(
        args.model,
        model_name_or_path=args.model_path,
        local_files_only=args.local_files_only,
    )
    wrapper.attach_lora(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        seed=args.seed,
    )
    docs, by_entity = encode_documents(corpus, wrapper.tokenizer, args.model)
    sep_ids = wrapper.tokenizer.encode(" ", add_special_tokens=False)

    # FoldBlock spends two views per draw. The baselines spend one.
    if args.method == "foldblock":
        pairs_per_entity = max(1, args.views_per_entity // 2)
        pairs_per_step = max(1, args.batch_size // 2)
        schedule = make_view_schedule(by_entity, views_per_entity=pairs_per_entity, seed=args.seed)
        total_steps = math.ceil(len(schedule) / pairs_per_step)
    else:
        schedule = make_view_schedule(by_entity, views_per_entity=args.views_per_entity, seed=args.seed)
        total_steps = math.ceil(len(schedule) / args.batch_size)

    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)

    fb_cfg = FoldedViewConfig(
        block_size=BLOCK_SIZE,
        block0_prob=args.block0_prob,
        clue_keep_prob=args.clue_keep_prob,
        min_keep_clues=2,
        full_mask_prob=args.full_mask_prob,
        beta_alpha=args.beta_alpha,
        echo_filter=args.echo_filter,
        whole_span_mask=True,
    )

    trainable = [p for p in wrapper.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.999), weight_decay=args.weight_decay)
    wrapper.set_train_mode()

    t0 = time.monotonic()
    history = []
    actual_fwd_views = 0
    actual_rev_views = 0
    print(
        f"[FoldBlock] model={args.model} method={args.method} entities={len(by_entity)} "
        f"docs={len(docs)} total_steps={total_steps} trainable_params={sum(p.numel() for p in trainable):,}",
        flush=True,
    )

    for step in range(1, total_steps + 1):
        lr_now = cosine_lr(step, total_steps, args.lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now
        optimizer.zero_grad(set_to_none=True)

        if args.method == "foldblock":
            lo = (step - 1) * pairs_per_step
            batch_doc_idxs = schedule[lo : lo + pairs_per_step]
            fwd_views = []
            rev_views = []
            for d_idx in batch_doc_idxs:
                doc = docs[d_idx]
                fwd_views.append(
                    build_forward_view(
                        doc, wrapper.mask_id, wrapper.banned_ids, rng,
                        pad_to_block=wrapper.spec.pad_to_block, pad_id=wrapper.pad_id,
                    )
                )
                rv = build_folded_reverse_view(
                    doc, wrapper.tokenizer, wrapper.mask_id, wrapper.banned_ids, rng,
                    cfg=fb_cfg, sep_ids=sep_ids,
                    pad_to_block=wrapper.spec.pad_to_block, pad_id=wrapper.pad_id,
                )
                if rv is not None:
                    rev_views.append(rv)

            fwd_weight = 0.5 if rev_views else 1.0
            loss_fwd_val = 0.0
            for j in range(0, len(fwd_views), args.micro_batch):
                chunk = fwd_views[j : j + args.micro_batch]
                scale = fwd_weight * (len(chunk) / max(1, len(fwd_views)))
                lf = wrapper.compute_forward_loss(chunk) * scale
                lf.backward()
                loss_fwd_val += float(lf.detach().item())
            actual_fwd_views += len(fwd_views)

            loss_rev_val = 0.0
            for j in range(0, len(rev_views), args.micro_batch):
                chunk = rev_views[j : j + args.micro_batch]
                scale = 0.5 * (len(chunk) / max(1, len(rev_views)))
                lr_loss = wrapper.compute_reverse_loss(chunk) * scale
                lr_loss.backward()
                loss_rev_val += float(lr_loss.detach().item())
            actual_rev_views += len(rev_views)
            total_loss = loss_fwd_val + loss_rev_val
        else:
            lo = (step - 1) * args.batch_size
            batch_doc_idxs = schedule[lo : lo + args.batch_size]
            fwd_views = []
            for d_idx in batch_doc_idxs:
                doc = docs[d_idx]
                if args.method == "spt":
                    doc = build_spt_doc(doc, wrapper.tokenizer, rng)
                fwd_views.append(
                    build_forward_view(
                        doc, wrapper.mask_id, wrapper.banned_ids, rng,
                        pad_to_block=wrapper.spec.pad_to_block, pad_id=wrapper.pad_id,
                    )
                )
            total_loss = 0.0
            for j in range(0, len(fwd_views), args.micro_batch):
                chunk = fwd_views[j : j + args.micro_batch]
                scale = len(chunk) / max(1, len(fwd_views))
                lf = wrapper.compute_forward_loss(chunk) * scale
                lf.backward()
                total_loss += float(lf.detach().item())
            actual_fwd_views += len(fwd_views)
            loss_fwd_val, loss_rev_val = total_loss, 0.0

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()

        if step == 1 or step % 50 == 0 or step == total_steps:
            elapsed = time.monotonic() - t0
            rec = {
                "step": step,
                "lr": lr_now,
                "loss": round(total_loss, 4),
                "loss_fwd": round(loss_fwd_val, 4),
                "loss_rev": round(loss_rev_val, 4),
                "elapsed_sec": round(elapsed, 1),
            }
            history.append(rec)
            print(
                f"  step {step:4d}/{total_steps} | lr={lr_now:.2e} | "
                f"loss={total_loss:.4f} (fwd={loss_fwd_val:.4f}, rev={loss_rev_val:.4f}) | {elapsed:.1f}s",
                flush=True,
            )

    ckpt_dir = out_dir / "checkpoint_final"
    wrapper.save_lora(ckpt_dir, merge_full=args.merge_and_save)
    meta = {
        "model": args.model,
        "model_id": wrapper.model_id,
        "method": args.method,
        "data": str(args.data),
        "views_per_entity": args.views_per_entity,
        "actual_fwd_views": actual_fwd_views,
        "actual_rev_views": actual_rev_views,
        "total_steps": total_steps,
        "seed": args.seed,
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "merged_weights": bool(args.merge_and_save),
        "history": history,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[DONE] Saved checkpoint to {ckpt_dir} in {meta['elapsed_sec']}s", flush=True)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
