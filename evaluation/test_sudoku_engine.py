"""Verify the technique engine against the historical Rust trace engine.

Run directly for the full check over every trace state::

    python evaluation/test_sudoku_engine.py

Under pytest only the first 40 traces are checked, to keep the suite fast.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_sudoku_deduction_dataset import apply_deduction  # noqa: E402
from sudoku_engine import (  # noqa: E402
    apply,
    canonical,
    enumerate_deductions,
    initial_values,
    is_consistent,
    random_symmetry,
    solve_path,
    transform_state,
)
from validate_sudoku_deduction_dataset import validate_witness  # noqa: E402

TRACES = Path(__file__).resolve().parents[1] / "artifacts/datasets/training/traces/trace-balance-500.jsonl"


def check_traces(limit: int | None = None) -> tuple[int, int]:
    states = mismatched = 0
    with TRACES.open(encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            if limit is not None and index >= limit:
                break
            record = json.loads(line)
            assert record["candidate_grid"] == initial_values(record["puzzle"])
            for step in record["steps"]:
                states += 1
                got = {canonical(d) for d in enumerate_deductions(step["board_before"], step["candidate_grid_before"])}
                want = {canonical(d) for d in step["available_deductions"]}
                mismatched += got != want
                after = apply(step["board_before"], step["candidate_grid_before"], step)
                assert after == (step["board_after"], step["candidate_grid_after"])
    return states, mismatched


def test_engine_matches_trace_engine() -> None:
    if not TRACES.exists():
        import pytest

        pytest.skip("trace artifact not available")
    states, mismatched = check_traces(limit=40)
    assert states > 0 and mismatched == 0


def test_every_enumerated_deduction_passes_the_validator() -> None:
    puzzle = "300000180070000040000000009032019006050600800810030000089420000000061000100050300"
    path = solve_path(puzzle)
    for board, values in path["states"][:15]:
        for deduction in enumerate_deductions(board, values):
            validate_witness(board, values, deduction)
            apply_deduction(board, values, deduction)


def test_symmetry_preserves_consistency_and_deduction_count() -> None:
    rng = random.Random(3)
    puzzle = "300000180070000040000000009032019006050600800810030000089420000000061000100050300"
    board, values = puzzle, initial_values(puzzle)
    base = len(enumerate_deductions(board, values))
    for _ in range(5):
        new_board, new_values = transform_state(board, values, random_symmetry(rng))
        assert is_consistent(new_board, new_values)
        assert len(enumerate_deductions(new_board, new_values)) == base


if __name__ == "__main__":
    total, bad = check_traces()
    print(f"states={total} mismatched={bad}")
    raise SystemExit(1 if bad else 0)
