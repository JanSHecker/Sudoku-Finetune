#!/usr/bin/env bash
# Run locally (Git Bash) from the repository root. Creates vast-bundle.tar.gz
# with the code, the deduction-v3 datasets, the old benchmark and the two
# adapters the experiments start from or compare against.
set -euo pipefail
OUT=${1:-vast-bundle.tar.gz}
tar czf "$OUT" --exclude="*/checkpoint-*" \
  train_sudoku.py README.md Agent.md \
  evaluation/*.py \
  experiments/2026-12-deduction-v3/*.py experiments/2026-12-deduction-v3/*.sh \
  experiments/2026-12-deduction-v3/*.md experiments/2026-12-deduction-v3/requirements-*.txt \
  artifacts/datasets/deduction-v3 \
  artifacts/datasets/validation/deduction/sudoku-deduction-benchmark-v2.jsonl \
  artifacts/datasets/validation/sudoku-eval-v1/eval-v1.tsv \
  artifacts/checkpoints/representation/sudoku-representation-qwen3.5-2b-qlora-candidate-lite-v1 \
  artifacts/checkpoints/deduction/sudoku-deduction-qwen3.5-2b-qlora-warm-v2
ls -lh "$OUT"
sha256sum "$OUT"
