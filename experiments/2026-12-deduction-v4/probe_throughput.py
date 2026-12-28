"""Job P0: find the fastest training setting that fits next to the eval lane.

It tries short real training runs (warm-start merge, LoRA rank 128, the
heaviest arm) at several per-device batch sizes, with and without gradient
checkpointing. It then picks the highest samples/s whose peak memory stays
under ``--memory-fraction`` of the card. The rest of the memory is left for
the concurrent evaluation lane. Each candidate runs in its own process, so
an out-of-memory error costs only that candidate.

Also records whether the fast linear-attention kernels
(flash-linear-attention, causal-conv1d) are importable. Without them Qwen3.5
falls back to a slow path, which the report flags.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
CANDIDATES = [  # (per-device batch, gradient checkpointing)
    (32, False), (16, False), (8, False),
    (32, True), (16, True), (8, True),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate-adapter", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--memory-fraction", type=float, default=0.72)
    parser.add_argument("--max-length", type=int, default=1280)
    args = parser.parse_args()

    total_gib = torch.cuda.get_device_properties(0).total_memory / 2**30
    budget = total_gib * args.memory_fraction
    results = []
    for batch, checkpointing in CANDIDATES:
        out = Path(tempfile.mkdtemp(prefix="probe-"))
        argv = [
            sys.executable, "train_sudoku.py", "run",
            "--input", str(args.input), "--output-dir", str(out / "run"),
            "--precision", "bf16", "--lora-rank", "128",
            "--initial-adapter", str(args.candidate_adapter), "--initial-adapter-mode", "merge",
            "--batch-size", str(batch), "--gradient-accumulation", "1",
            "--max-steps", str(args.steps), "--max-train-rows", str(batch * args.steps),
            "--max-validation-rows", "8", "--dataloader-workers", "4",
            "--answer-only-logits", "--max-length", str(args.max_length),
        ]
        if not checkpointing:
            argv.append("--no-gradient-checkpointing")
        proc = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True)
        record = {"batch_size": batch, "gradient_checkpointing": checkpointing, "returncode": proc.returncode}
        metrics_path = out / "run" / "metrics.json"
        if proc.returncode == 0 and metrics_path.exists():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            record |= {
                "samples_per_second": metrics["training"]["train_samples_per_second"],
                "peak_vram_gib": metrics["peak_vram_gib"],
                "fits_budget": metrics["peak_vram_gib"] <= budget,
            }
        else:
            tail = (proc.stdout + proc.stderr)[-600:]
            record["error"] = "out of memory" if "out of memory" in tail.lower() else tail
        results.append(record)
        print(json.dumps(record), flush=True)
        shutil.rmtree(out, ignore_errors=True)

    fitting = [r for r in results if r.get("fits_budget")]
    if not fitting:
        raise SystemExit("no probe configuration fit the memory budget")
    chosen = max(fitting, key=lambda r: r["samples_per_second"])
    report = {
        "schema": "sudoku-deduction-v4-probe",
        "gpu": torch.cuda.get_device_name(0),
        "total_memory_gib": total_gib,
        "training_memory_budget_gib": budget,
        "fast_path": {
            "flash_linear_attention": importlib.util.find_spec("fla") is not None,
            "causal_conv1d": importlib.util.find_spec("causal_conv1d") is not None,
        },
        "candidates": results,
        "chosen": {"batch_size": chosen["batch_size"], "gradient_checkpointing": chosen["gradient_checkpointing"],
                   "samples_per_second": chosen["samples_per_second"], "peak_vram_gib": chosen["peak_vram_gib"]},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["chosen"], indent=2))


if __name__ == "__main__":
    main()
