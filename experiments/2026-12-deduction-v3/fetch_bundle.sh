#!/usr/bin/env bash
# Run ON THE INSTANCE from the repository root when the queue has finished.
# Packs everything worth keeping: metrics, predictions, logs, final adapters and
# intermediate adapters (optimizer states are dropped to save space).
set -euo pipefail
python experiments/2026-12-deduction-v3/collect_results.py
OUT=${1:-deduction-v3-results.tar.gz}
tar czf "$OUT" \
  --exclude='optimizer.pt' --exclude='scheduler.pt' --exclude='rng_state*.pth' \
  artifacts/results/deduction-v3 \
  artifacts/checkpoints/deduction-v3 \
  experiments/2026-12-deduction-v3/RESULTS.md \
  experiments/2026-12-deduction-v3/results \
  experiments/2026-12-deduction-v3/state
ls -lh "$OUT"
sha256sum "$OUT"
