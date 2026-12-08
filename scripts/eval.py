#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# See NOTICE for upstream attribution.
"""Evaluate forward and reverse recall with block-32 decoding."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from foldblock.data import load_corpus
from foldblock.metrics import word_recall_score
from foldblock.models import BlockDiffusionWrapper


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Evaluate forward/reverse word recall with native b=32 decoding.")
    ap.add_argument("--model", choices=["fast", "sdar", "llada"], required=True)
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--adapter", default=None, help="Path to PEFT LoRA checkpoint directory.")
    ap.add_argument("--merge-lora", action="store_true", help="Merge LoRA into base weights before decoding.")
    ap.add_argument("--data", required=True, help="Path to benchmark JSON corpus.")
    ap.add_argument("--output", required=True, help="Path to save evaluation summary JSON.")
    ap.add_argument("--max-per-direction", type=int, default=40)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--eval-batch", type=int, default=1, help="Batch size (Fast/SDAR: 1; LLaDA: 8).")
    ap.add_argument("--no-kv-cache", action="store_true", help="Disable prefix KV cache (for parity ablations).")
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--local-files-only", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    corpus = load_corpus(args.data)
    by_id = {q["id"]: q for q in corpus["questions"]}
    eval_qs = []
    for direction in ("forward", "reverse"):
        qids = corpus["fixed"].get(direction, [])[: args.max_per_direction]
        for qid in qids:
            eval_qs.append({**by_id[qid], "direction": direction})

    wrapper = BlockDiffusionWrapper(
        args.model,
        model_name_or_path=args.model_path,
        local_files_only=args.local_files_only,
    )
    if args.adapter:
        wrapper.load_lora(args.adapter, merge=args.merge_lora)

    t0 = time.monotonic()
    effective_kv_cache = bool(args.model == "fast" and not args.no_kv_cache)
    if args.model != "fast" and not args.no_kv_cache:
        print(
            f"[Info] Pure-PyTorch {args.model} decoder performs exact prefix recomputation (use_kv_cache=False).",
            flush=True,
        )
    if args.model == "llada" and args.eval_batch > 1:
        texts = wrapper.generate_batch_greedy(
            [q["question"] for q in eval_qs],
            max_new_tokens=args.max_new_tokens,
            batch_size=args.eval_batch,
            seed=args.seed,
            use_kv_cache=effective_kv_cache,
        )
    else:
        texts = []
        for idx, q in enumerate(eval_qs, 1):
            txt = wrapper.generate_greedy(
                q["question"],
                max_new_tokens=args.max_new_tokens,
                seed=args.seed + int(q["id"]),
                use_kv_cache=effective_kv_cache,
            )
            texts.append(txt)
            if idx % 20 == 0 or idx == len(eval_qs):
                print(f"[Eval {args.model}] {idx}/{len(eval_qs)} ({time.monotonic()-t0:.1f}s)", flush=True)

    records = []
    for q, txt in zip(eval_qs, texts):
        sc = word_recall_score(txt, q["gold"])
        records.append({
            "id": q["id"],
            "person": q["person"],
            "direction": q["direction"],
            "question": q["question"],
            "gold": q["gold"],
            "text": txt,
            "recall": float(sc["rouge1_recall"]),
            "hit": bool(sc["contains_answer"]),
        })

    cells = {}
    present_recalls = []
    for dr in ("forward", "reverse"):
        sub = [r for r in records if r["direction"] == dr]
        if sub:
            rec = sum(r["recall"] for r in sub) / len(sub)
            present_recalls.append(rec)
            cells[dr] = {
                "n": len(sub),
                "recall": rec,
                "recall_pct": rec * 100.0,
                "hits": sum(1 for r in sub if r["hit"]),
            }
        else:
            cells[dr] = {"n": 0, "recall": None, "recall_pct": None, "hits": 0}
    avg_rec = (sum(present_recalls) / len(present_recalls)) if present_recalls else None
    summary = {
        "model": args.model,
        "adapter": args.adapter,
        "data": str(args.data),
        "eval_batch": args.eval_batch,
        "use_kv_cache": effective_kv_cache,
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "cells": cells,
        "avg_recall": avg_rec,
        "avg_recall_pct": (avg_rec * 100.0) if avg_rec is not None else None,
    }

    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    ans_p = out_p.with_name(f"{out_p.stem}_records.jsonl") if out_p.suffix == ".jsonl" else out_p.with_suffix(".jsonl")
    ans_p.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
        encoding="utf-8",
    )
    fwd_s = f"{cells['forward']['recall_pct']:.2f}%" if cells["forward"]["recall_pct"] is not None else "N/A"
    rev_s = f"{cells['reverse']['recall_pct']:.2f}%" if cells["reverse"]["recall_pct"] is not None else "N/A"
    avg_s = f"{summary['avg_recall_pct']:.2f}%" if summary["avg_recall_pct"] is not None else "N/A"
    print(f"[DONE] Fwd={fwd_s} | Rev={rev_s} | Avg={avg_s} -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
