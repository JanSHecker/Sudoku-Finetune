#!/usr/bin/env bash
# Run ON THE INSTANCE from the repository root when the queue has finished.
# Packs metrics, predictions, logs, the final adapters and the training-data
# manifest. Intermediate checkpoints are left out (last session they made the
# bundle 17 GB instead of 1 GB); pass FULL=1 to include them.
set -euo pipefail
python experiments/2026-12-deduction-v4/collect_results.py
OUT=${1:-deduction-v4-results.tar.gz}
EXCLUDE=(--exclude='optimizer.pt' --exclude='scheduler.pt' --exclude='rng_state*.pth')
[ "${FULL:-0}" = 1 ] || EXCLUDE+=(--exclude='*/checkpoint-*')
tar czf "$OUT" "${EXCLUDE[@]}" \
  artifacts/results/deduction-v4 \
  artifacts/checkpoints/deduction-v4 \
  artifacts/datasets/deduction-v4/train-v4mix-manifest.json \
  experiments/2026-12-deduction-v4/RESULTS.md \
  experiments/2026-12-deduction-v4/state \
  experiments/2026-12-deduction-v4/queue.log
ls -lh "$OUT"
sha256sum "$OUT"
