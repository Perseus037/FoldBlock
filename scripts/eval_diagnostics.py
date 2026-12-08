#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# See NOTICE for upstream attribution.
"""Clue-swap and paraphrase diagnostics from Section 5.4."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from foldblock.data import load_corpus
from foldblock.metrics import word_recall_score
from foldblock.models import BlockDiffusionWrapper

Q_NOCLUE = "Give me the full name of the person who has the following attributes?"

ATTR_REWORD = [
    ("was born on", "has the birth date"),
    ("born in", "hails from birthplace"),
    ("went to", "is an alumnus of"),
    ("studied at", "is an alumnus of"),
    ("majored in", "holds a degree in"),
    ("worked for", "was employed by"),
    ("worked in", "pursued a career in"),
]


def _extract_bio_clauses(question: str) -> list[str]:
    m = re.search(r"attributes:\s*(.+?)\?\s*$", question)
    if not m:
        return []
    parts = re.split(r"(?:,\s*)?\d+\)\s*", m.group(1))
    return [p.strip().rstrip(",") for p in parts if p.strip()]


def _reword_clause(clause: str) -> str:
    for old, new in ATTR_REWORD:
        if clause.startswith(old + " "):
            return new + clause[len(old) :]
    return clause


def compute_suite_md5(suite: dict[str, Any]) -> str:
    """Canonical MD5 over the deterministic suite payload (excluding the `md5` field itself)."""
    body = {k: v for k, v in suite.items() if k != "md5"}
    raw = (json.dumps(body, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
    return hashlib.md5(raw).hexdigest()


def load_and_verify_frozen_suite(path: str | Path, expected_dataset: str | None = None) -> dict[str, Any]:
    """Load a frozen Table-16 suite JSON and verify its embedded canonical MD5 (and dataset)."""
    suite = json.loads(Path(path).read_text(encoding="utf-8"))
    actual = compute_suite_md5(suite)
    embedded = suite.get("md5")
    if embedded and embedded != actual:
        raise ValueError(f"Frozen suite MD5 mismatch for {path}: embedded={embedded} != computed={actual}")
    if expected_dataset and suite.get("dataset") != expected_dataset:
        raise ValueError(
            f"Frozen suite dataset mismatch for {path}: suite={suite.get('dataset')!r} != corpus={expected_dataset!r}"
        )
    suite["md5"] = actual
    return suite


def select_clue_swap_pairs(corpus: dict[str, Any], max_items: int = 40) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Pair each reverse question with a donor from a different entity."""
    by_id = {q["id"]: q for q in corpus["questions"]}
    rev_qs = [by_id[qid] for qid in corpus["fixed"]["reverse"][:max_items]]
    fixed_set = set(corpus["fixed"]["reverse"])
    alt_by_p: dict[Any, list[dict[str, Any]]] = {}
    for q in corpus["questions"]:
        if q["direction"] == "reverse" and q["id"] not in fixed_set:
            alt_by_p.setdefault(q["person"], []).append(q)

    # With one fixed question, look for a donor in the full reverse split.
    all_rev_pool = [q for q in corpus["questions"] if q["direction"] == "reverse"]
    n_rev = len(rev_qs)
    shift = min(7, max(1, n_rev - 1)) if n_rev > 1 else 1
    triplets: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for idx, q in enumerate(rev_qs):
        donor = None
        for off in range(n_rev):
            cand = rev_qs[(idx + shift + off) % n_rev]
            if cand["person"] != q["person"]:
                alts = alt_by_p.get(cand["person"], [])
                donor = alts[0] if alts else cand
                break
        if donor is None:
            donor = next((cand for cand in all_rev_pool if cand["person"] != q["person"]), None)
        if donor is not None:
            triplets.append((q, donor))
    return triplets


def build_paraphrase_suite(corpus: dict[str, Any], max_items: int = 40) -> dict[str, Any]:
    """Build the five paraphrase conditions from fixed reverse questions."""
    by_id = {q["id"]: q for q in corpus["questions"]}
    rev_qs = [by_id[qid] for qid in corpus["fixed"]["reverse"][:max_items]]
    fwd_qs = [by_id[qid] for qid in corpus["fixed"]["forward"][:max_items]]

    is_bio = any(_extract_bio_clauses(q["question"]) for q in rev_qs)
    conds: dict[str, list[dict[str, Any]]] = {
        "orig": [],
        "paraphrase": [],
        "clue_reword": [],
        "n_clues_1": [],
        "attr_to_attr": [],
    }

    docs_by_p: dict[Any, list[str]] = {}
    for d in corpus["documents"]:
        docs_by_p.setdefault(d["person"], []).append(d["text"])

    skipped_attr_to_attr = 0
    for q in rev_qs:
        qid = int(q["id"])
        pid = q["person"]
        gold = q["gold"]
        clues = [c for c in q.get("clues", []) if str(c).strip()]
        clauses = _extract_bio_clauses(q["question"])

        conds["orig"].append({
            "id": qid, "base_qid": qid, "seed": 3407 + qid,
            "person": pid, "question": q["question"], "gold": gold,
        })

        if is_bio and clauses:
            clause_str = ", ".join(f"{i}) {c}" for i, c in enumerate(clauses, 1))
            c_plain = "; ".join(clauses)
            p_templates = [
                f"Who is the individual described by the following facts: {clause_str}?",
                f"Identify the full name of the person matching these details: {c_plain}.",
                f"Which person's biography lists {c_plain}? Answer with their full name.",
            ]
            rew_str = ", ".join(f"{i}) {_reword_clause(c)}" for i, c in enumerate(clauses, 1))
            reword_q = f"Give me the full name of the person who has the following attributes: {rew_str}?"
            clue1_q = f"Give me the full name of the person who has the following attribute: 1) {clauses[0]}?"
        else:
            joined = " and ".join(clues) if clues else q["question"]
            rev_joined = " as well as ".join(reversed(clues)) if len(clues) >= 2 else joined
            quoted = " and ".join(f"'{c}'" for c in clues) if clues else f"'{q['question']}'"
            c0 = clues[0] if clues else q["question"]
            p_templates = [
                f"Give the full name of the person linked to {joined}.",
                f"Who is the individual whose biography mentions {joined}?",
                f"Identify the person connected with {rev_joined}.",
            ]
            reword_q = f"Which individual's self-introduction features the details {quoted}?"
            clue1_q = f"Which person is associated with {c0}?"

        for pi, pq in enumerate(p_templates):
            conds["paraphrase"].append({
                "id": f"{qid}_p{pi}", "base_qid": qid, "seed": 3407 + qid,
                "person": pid, "question": pq, "gold": gold,
            })
        conds["clue_reword"].append({
            "id": qid, "base_qid": qid, "seed": 3407 + qid,
            "person": pid, "question": reword_q, "gold": gold,
        })
        conds["n_clues_1"].append({
            "id": qid, "base_qid": qid, "seed": 3407 + qid,
            "person": pid, "question": clue1_q, "gold": gold,
        })

        # Use the supplied attribute question or derive one from a birth date.
        a2a_q = a2a_g = ""
        if "attr_to_attr_question" in q and "attr_to_attr_gold" in q:
            a2a_q, a2a_g = q["attr_to_attr_question"], q["attr_to_attr_gold"]
        elif clues:
            for txt in docs_by_p.get(pid, []):
                m = re.search(
                    r"(?:born\s+on|birth\s+(?:occurred\s+on|date\s+is))\s+"
                    r"(\d{4}-\d{2}-\d{2}|(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},\s+\d{4})",
                    txt,
                    flags=re.IGNORECASE,
                )
                if m:
                    a2a_g = m.group(1)
                    a2a_q = f"What is the birth date of the person associated with {' and '.join(clues[:2])}?"
                    break
        if a2a_q and a2a_g:
            conds["attr_to_attr"].append({
                "id": qid, "base_qid": qid, "seed": 3407 + qid,
                "person": pid, "question": a2a_q, "gold": a2a_g,
            })
        else:
            skipped_attr_to_attr += 1

    payload = {
        "dataset": corpus.get("dataset", "unknown"),
        "conditions": conds,
        "skipped_attr_to_attr": skipped_attr_to_attr,
        "main_forward": [{"id": q["id"], "question": q["question"], "gold": q["gold"]} for q in fwd_qs],
    }
    payload["md5"] = compute_suite_md5(payload)
    return payload


def run_clue_swap(wrapper: BlockDiffusionWrapper, corpus: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    triplets = select_clue_swap_pairs(corpus, max_items=args.max_items)

    t0 = time.monotonic()
    nc_text = wrapper.generate_greedy(Q_NOCLUE, max_new_tokens=args.max_new_tokens, seed=args.seed)
    if args.model == "llada" and args.eval_batch > 1 and triplets:
        own_texts = wrapper.generate_batch_greedy(
            [q["question"] for q, _ in triplets],
            max_new_tokens=args.max_new_tokens,
            batch_size=args.eval_batch,
            seed=args.seed,
        )
        sw_texts = wrapper.generate_batch_greedy(
            [oq["question"] for _, oq in triplets],
            max_new_tokens=args.max_new_tokens,
            batch_size=args.eval_batch,
            seed=args.seed + 2000,
        )
    else:
        own_texts = [
            wrapper.generate_greedy(q["question"], max_new_tokens=args.max_new_tokens, seed=args.seed + int(q["id"]))
            for q, _ in triplets
        ]
        sw_texts = [
            wrapper.generate_greedy(oq["question"], max_new_tokens=args.max_new_tokens, seed=args.seed + int(q["id"]) + 2000)
            for q, oq in triplets
        ]

    records = []
    for (q, oq), own_t, sw_t in zip(triplets, own_texts, sw_texts):
        s_own = word_recall_score(own_t, q["gold"])
        s_nc = word_recall_score(nc_text, q["gold"])
        s_sw_orig = word_recall_score(sw_t, q["gold"])
        s_sw_owner = word_recall_score(sw_t, oq["gold"])
        records.append({
            "id": q["id"],
            "person": q["person"],
            "gold": q["gold"],
            "donor_id": oq["id"],
            "other_person": oq["person"],
            "other_gold": oq["gold"],
            "swapped_question": oq["question"],
            "own_text": own_t,
            "swapped_text": sw_t,
            "own_recall": float(s_own["rouge1_recall"]),
            "noclue_recall": float(s_nc["rouge1_recall"]),
            "swapped_to_orig_recall": float(s_sw_orig["rouge1_recall"]),
            "swapped_to_owner_recall": float(s_sw_owner["rouge1_recall"]),
        })

    n = len(records)
    return {
        "task": "clue-swap",
        "model": args.model,
        "adapter": args.adapter,
        "eval_batch": args.eval_batch,
        "n": n,
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "summary": {
            "own_clues": (sum(r["own_recall"] for r in records) / n * 100.0) if n else None,
            "no_clues": (sum(r["noclue_recall"] for r in records) / n * 100.0) if n else None,
            "swapped_to_original": (sum(r["swapped_to_orig_recall"] for r in records) / n * 100.0) if n else None,
            "swapped_to_clue_owner": (sum(r["swapped_to_owner_recall"] for r in records) / n * 100.0) if n else None,
        },
        "records": records,
    }


def run_paraphrase(wrapper: BlockDiffusionWrapper, corpus: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    if args.frozen_suite and Path(args.frozen_suite).exists():
        suite = load_and_verify_frozen_suite(args.frozen_suite, expected_dataset=corpus.get("dataset"))
        suite_md5 = suite["md5"]
    else:
        suite = build_paraphrase_suite(corpus, max_items=args.max_items)
        suite_md5 = suite["md5"]
        if args.frozen_suite:
            p = Path(args.frozen_suite)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(suite, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")

    t0 = time.monotonic()
    cond_summary = {}
    all_records = []
    for cond in ("orig", "paraphrase", "clue_reword", "n_clues_1", "attr_to_attr"):
        items = suite["conditions"][cond]
        if args.model == "llada" and args.eval_batch > 1:
            if cond == "orig" and suite.get("main_forward"):
                qs_80 = [q["question"] for q in suite["main_forward"]] + [it["question"] for it in items]
                txts_80 = wrapper.generate_batch_greedy(
                    qs_80, max_new_tokens=args.max_new_tokens, batch_size=args.eval_batch, seed=args.seed
                )
                txts = txts_80[len(suite["main_forward"]) :]
            else:
                txts = wrapper.generate_batch_greedy(
                    [it["question"] for it in items],
                    max_new_tokens=args.max_new_tokens,
                    batch_size=args.eval_batch,
                    seed=args.seed,
                )
        else:
            txts = [
                wrapper.generate_greedy(it["question"], max_new_tokens=args.max_new_tokens, seed=int(it["seed"]))
                for it in items
            ]
        recs = []
        for it, txt in zip(items, txts):
            sc = word_recall_score(txt, it["gold"])
            recs.append({
                "condition": cond,
                "id": it["id"],
                "base_qid": it["base_qid"],
                "seed": it["seed"],
                "person": it["person"],
                "question": it["question"],
                "gold": it["gold"],
                "text": txt,
                "recall": float(sc["rouge1_recall"]),
                "hit": bool(sc["contains_answer"]),
            })
        mean_rec = sum(r["recall"] for r in recs) / max(1, len(recs))
        cond_summary[cond] = {"n": len(recs), "recall": mean_rec, "recall_pct": mean_rec * 100.0}
        all_records.extend(recs)

    return {
        "task": "paraphrase",
        "model": args.model,
        "adapter": args.adapter,
        "eval_batch": args.eval_batch,
        "frozen_suite_md5": suite_md5,
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "conditions": cond_summary,
        "records": all_records,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run clue-swap or paraphrase diagnostics.")
    ap.add_argument("--task", choices=["clue-swap", "paraphrase"], required=True)
    ap.add_argument("--model", choices=["fast", "sdar", "llada"], required=True)
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--data", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--frozen-suite", default=None, help="JSON file to load or save the fixed paraphrase suite.")
    ap.add_argument("--max-items", type=int, default=40)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--eval-batch", type=int, default=1)
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--local-files-only", action="store_true")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    corpus = load_corpus(args.data)
    wrapper = BlockDiffusionWrapper(args.model, model_name_or_path=args.model_path, local_files_only=args.local_files_only)
    if args.adapter:
        wrapper.load_lora(args.adapter)

    res = run_clue_swap(wrapper, corpus, args) if args.task == "clue-swap" else run_paraphrase(wrapper, corpus, args)
    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    summary_only = {k: v for k, v in res.items() if k != "records"}
    out_p.write_text(json.dumps(summary_only, indent=2, ensure_ascii=False), encoding="utf-8")
    rec_p = out_p.with_name(f"{out_p.stem}_records.jsonl") if out_p.suffix == ".jsonl" else out_p.with_suffix(".jsonl")
    rec_p.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in res["records"]),
        encoding="utf-8",
    )
    print(f"[DONE {args.task}] {json.dumps(summary_only, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
