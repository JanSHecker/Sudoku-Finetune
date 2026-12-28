"""Checks of the v5 dataset builder (CPU, a few seconds). Run from the repository root."""

from __future__ import annotations

import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_deduction_v5 as v5
from sudoku_engine import initial_values, random_symmetry, solve_state

# Two puzzles from the v5 pool's generator (seed 1) that stall with the basic techniques.
PUZZLES = (
    "200000806003004200009060007000800193630000000000070000900020085008009302002000000",
    "000000004090035000264000009008307000003928050900000000000682000000000048030700002",
)


def graded() -> list[dict]:
    return [v5.grade_one({"puzzle": p, "solution": solve_state(p, initial_values(p)), "split": "train"}) for p in PUZZLES]


def advanced_state(record: dict, symmetry=None) -> dict:
    entry = next(s for s in record["states"] if s["family"] in v5.NEW_FAMILIES)
    return v5.make_state(record["puzzle"], "train", "path", entry["step"], entry["board"], entry["values"].split(","),
                         record["solution"], symmetry)


def test_shares_add_up() -> None:
    assert abs(sum(v5.BAND_SHARES.values()) - 1) < 1e-9
    assert all(abs(sum(shares.values()) - 1) < 1e-9 for shares in v5.FAMILY_SHARES.values())
    new = sum(v5.BAND_SHARES[b] * s for b, m in v5.FAMILY_SHARES.items() for f, s in m.items() if f in v5.NEW_FAMILIES)
    assert 0.10 <= new <= 0.15, new
    assert not {"uniqueness", "als", "contradiction"} & set(v5.FAMILIES)


def test_new_techniques_give_valid_rows_and_tampering_is_caught() -> None:
    for record in graded():
        assert record["solved"]
        for symmetry in (None, random_symmetry(random.Random(1))):
            row = v5.train_row(advanced_state(record, symmetry))
            assert row["category"] in v5.NEW_FAMILIES and v5.verify_row(row) == []
            wrong = row | {"target_deduction": row["target_deduction"] | {
                "eliminations": [{"cell": 0, "digit": 1}], "placements": []}}
            assert v5.verify_row(wrong)
            assert v5.verify_row(row | {"category": "single"})


def test_own_states_keep_row_count_and_mix() -> None:
    path = [{"band": b, "family": f, "source": "path"} for _ in range(50) for b, f in
            (("50+", "single"), ("50+", "chain"), ("40-49", "single"), ("30-39", "fish"))]
    own = [{"band": "50+", "family": "single", "source": "own"}] * 30
    kept = v5.fill_with_path(own, path)
    assert Counter((s["band"], s["family"]) for s in own + kept) == Counter((s["band"], s["family"]) for s in path)
    too_many = [{"band": "50+", "family": "single", "source": "own"}] * 80  # More than that cell's target.
    assert len(too_many) + len(v5.fill_with_path(too_many, path)) == len(path)


def test_kind_shares_fill_shortages_without_repeats() -> None:
    kinds = ["aic"] * 90 + ["x_chain"] * 30 + ["xy_chain"] * 2
    items = [(i, {"kind": k, "step": 0}) for i, k in enumerate(kinds)]
    chosen = v5.pick_kinds(items, 50, v5.KIND_SHARES["chain"], random.Random(0), 2)
    counts = Counter(s["kind"] for _, s in chosen)
    assert len({n for n, _ in chosen}) == 50 and counts["xy_chain"] == 2 and counts["x_chain"] >= 10


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
