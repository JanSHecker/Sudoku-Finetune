#!/usr/bin/env bash
# Run locally (Git Bash) from the repository root. Creates vast-bundle-v4.tar.gz
# with the code, the deduction-v4 data, the v3 benchmarks the arms are scored
# on, E1 (collection model and reference) with its warm start, and the small
# E1 result files that RESULTS.md compares against.
set -euo pipefail
OUT=${1:-vast-bundle-v4.tar.gz}
R=artifacts/results/deduction-v3
tar czf "$OUT" --exclude="*/checkpoint-*" --exclude="*/__pycache__" \
  train_sudoku.py README.md \
  evaluation/*.py \
  experiments/IDEAS.md \
  experiments/2026-12-deduction-v4/*.py experiments/2026-12-deduction-v4/*.sh \
  experiments/2026-12-deduction-v4/*.md experiments/2026-12-deduction-v4/*.txt \
  artifacts/datasets/deduction-v4 \
  artifacts/datasets/deduction-v3/bench-natural.jsonl \
  artifacts/datasets/deduction-v3/bench-isolated.jsonl \
  artifacts/datasets/deduction-v3/bench-loop.jsonl \
  artifacts/datasets/validation/sudoku-eval-v1/eval-v1.tsv \
  artifacts/checkpoints/representation/sudoku-representation-qwen3.5-2b-qlora-candidate-lite-v1 \
  artifacts/checkpoints/deduction-v3/E1-hardmix-warm \
  $R/E1-hardmix-warm.B1.metrics.json $R/E1-hardmix-warm.B1.predictions.jsonl \
  $R/E1-hardmix-warm.B2.metrics.json $R/E1-hardmix-warm.B2.predictions.jsonl \
  $R/L1-best.validator.metrics.json $R/L1-best.validator.predictions.jsonl \
  $R/L1-best.validator.budgets.metrics.json \
  $R/L1-best.free.metrics.json $R/L1-best.free.predictions.jsonl
ls -lh "$OUT"
sha256sum "$OUT"
