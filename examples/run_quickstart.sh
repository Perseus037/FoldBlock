#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

MODEL="${1:-fast}"
DATA="${2:-data/example_bio.json}"
OUT="outputs/${MODEL}_foldblock"
EVAL_BATCH=1
if [[ "${MODEL}" == "llada" ]]; then
  EVAL_BATCH=8
fi

python scripts/train.py \
  --model "${MODEL}" \
  --method foldblock \
  --data "${DATA}" \
  --output "${OUT}" \
  --views-per-entity 240 \
  --lr 2e-4 \
  --seed 3407

python scripts/eval.py \
  --model "${MODEL}" \
  --adapter "${OUT}/checkpoint_final" \
  --data "${DATA}" \
  --eval-batch "${EVAL_BATCH}" \
  --output "${OUT}/eval_main.json"

python scripts/eval_diagnostics.py \
  --task clue-swap \
  --model "${MODEL}" \
  --adapter "${OUT}/checkpoint_final" \
  --data "${DATA}" \
  --eval-batch "${EVAL_BATCH}" \
  --output "${OUT}/diag_clue_swap.json"

python scripts/eval_diagnostics.py \
  --task paraphrase \
  --model "${MODEL}" \
  --adapter "${OUT}/checkpoint_final" \
  --data "${DATA}" \
  --eval-batch "${EVAL_BATCH}" \
  --frozen-suite "${OUT}/paraphrase_suite.json" \
  --output "${OUT}/diag_paraphrase.json"
