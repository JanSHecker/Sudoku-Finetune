"""Tests for the advanced techniques and their independent validator.

    python -m pytest evaluation/test_sudoku_advanced.py -q
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sudoku_engine import (  # noqa: E402
    ADVANCED_FAMILIES,
    ALL_FAMILIES,
    FAMILIES,
    apply,
    conclusion_true,
    enumerate_deductions,
    family,
    rule_key,
    select_techniques,
    solve_path,
)
from validate_sudoku_deduction_dataset import validate_witness  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "artifacts/datasets/deduction-v3/bench-loop.jsonl"
# Hardest known puzzles; each needs nested contradictions.
EASTER_MONSTER = "1.......2.9.4...5...6...7...5.9.3.......7.......85..4.7.....6...3...9.8...2.....1".replace(".", "0")
# The first beyond-the-basics puzzle of the loop benchmark.
BEYOND = ("500006000001000843900710600060470090000030007000209400000000010009000300082190000",
          "524386971671925843938714652263478195495631287817259436356842719149567328782193564")


def _solve(puzzle: str) -> str:
    from sudoku_engine import PEERS

    grid = list(puzzle)

    def rec() -> bool:
        try:
            i = grid.index("0")
        except ValueError:
            return True
        used = {grid[p] for p in PEERS[i]}
        for d in "123456789":
            if d not in used:
                grid[i] = d
                if rec():
                    return True
        grid[i] = "0"
        return False

    assert rec()
    return "".join(grid)


def _bench_beyond(n: int) -> list[dict]:
    if not BENCH.exists():
        pytest.skip("loop benchmark not available")
    rows = [json.loads(line) for line in BENCH.open(encoding="utf-8")]
    return [r for r in rows if r["hardest_family"] == "beyond"][:n]


def _check_path(puzzle: str, solution: str) -> set[str]:
    path = solve_path(puzzle, families=ALL_FAMILIES)
    kinds = set()
    for (board, values), step in zip(path["states"], path["steps"]):
        validate_witness(board, values, step)
        assert conclusion_true(step, solution), rule_key(step)
        kinds.add(step["technique"]["kind"])
    assert path["solved"] and path["final_board"] == solution
    return kinds


def test_beyond_benchmark_puzzles_solve_with_verified_steps() -> None:
    kinds = set()
    for row in _bench_beyond(12):
        kinds |= _check_path(row["puzzle"], row["solution"])
    assert kinds & {"aic", "x_chain", "xy_chain", "xy_wing", "w_wing", "finned_fish"}


def test_easter_monster_needs_and_passes_nested_contradictions() -> None:
    solution = _solve(EASTER_MONSTER)
    path = solve_path(EASTER_MONSTER, families=ALL_FAMILIES)
    assert path["solved"] and path["final_board"] == solution
    nested = False
    for (board, values), step in zip(path["states"], path["steps"]):
        validate_witness(board, values, step)
        assert conclusion_true(step, solution)
        if step["technique"]["kind"] == "contradiction":
            nested |= any(s["technique"]["kind"] == "contradiction"
                          for s in step["witness"]["contradiction"]["steps"])
    assert nested


def _advanced_examples(limit_states: int = 60) -> list[tuple[str, list[str], dict, str]]:
    """(board, values, deduction, solution) for every advanced deduction in early beyond states."""
    out = []
    for row in _bench_beyond(6):
        path = solve_path(row["puzzle"], families=ALL_FAMILIES)
        for board, values in path["states"][:limit_states]:
            for fam in ADVANCED_FAMILIES:
                if fam == "contradiction":
                    continue
                for d in enumerate_deductions(board, values, (fam,)):
                    out.append((board, values, d, row["solution"]))
    board, values = path["states"][len(path["states"]) // 3]
    for d in enumerate_deductions(board, values, ("contradiction",)):
        out.append((board, values, d, row["solution"]))
    return out


def test_every_enumerated_advanced_deduction_is_valid_and_true() -> None:
    examples = _advanced_examples()
    assert len({family(d["technique"]["kind"]) for _, _, d, _ in examples}) >= 4
    for board, values, d, solution in examples:
        validate_witness(board, values, d)
        assert conclusion_true(d, solution), rule_key(d)
        apply(board, values, d)


def _tampered(d: dict) -> list[dict]:
    """Variants that must fail: a missing, an extra, or a changed conclusion, and a bent witness."""
    out = []
    if d["eliminations"]:
        bad = copy.deepcopy(d)
        bad["eliminations"].pop()
        out.append(bad)
        bad = copy.deepcopy(d)
        first = bad["eliminations"][0]
        bad["eliminations"][0] = {"cell": first["cell"], "digit": first["digit"] % 9 + 1}
        out.append(bad)
    if d["placements"]:
        bad = copy.deepcopy(d)
        p = bad["placements"][0]
        bad["placements"][0] = {"cell": p["cell"], "digit": p["digit"] % 9 + 1}
        out.append(bad)
    w = copy.deepcopy(d)
    kind = d["technique"]["kind"]
    if kind in ("x_chain", "xy_chain", "aic"):
        w["witness"]["chain"]["nodes"][1]["digit"] = w["witness"]["chain"]["nodes"][1]["digit"] % 9 + 1
    elif kind == "finned_fish":
        w["witness"]["fish"]["fins"] = w["witness"]["fish"]["fins"][1:] or [0]
    elif kind in ("xy_wing", "xyz_wing"):
        w["witness"]["wing"]["pivot"] = (w["witness"]["wing"]["pivot"] + 1) % 81
    elif kind == "w_wing":
        w["witness"]["wing"]["link"]["digit"] = w["witness"]["wing"]["digit"]
    elif kind == "unique_rectangle":
        w["witness"]["rectangle"]["digits"] = [w["witness"]["rectangle"]["digits"][0],
                                               w["witness"]["rectangle"]["digits"][0] % 9 + 1]
    elif kind == "als_xz":
        w["witness"]["als"]["x"], w["witness"]["als"]["z"] = w["witness"]["als"]["z"], w["witness"]["als"]["x"]
    elif kind == "contradiction":
        w["witness"]["contradiction"]["steps"] = w["witness"]["contradiction"]["steps"][:-1]
    elif kind == "bug_plus_one":
        w["witness"]["bug"]["cell"] = (w["witness"]["bug"]["cell"] + 1) % 81
    out.append(w)
    return out


def test_validator_rejects_tampered_advanced_deductions() -> None:
    checked = 0
    for board, values, d, _ in _advanced_examples(30):
        for bad in _tampered(d):
            if bad == d:
                continue
            with pytest.raises((ValueError, KeyError, TypeError, IndexError)):
                validate_witness(board, values, bad)
            checked += 1
    assert checked > 20


def test_default_engine_stays_basic_and_selection_excludes() -> None:
    board, solution = BEYOND
    from sudoku_engine import initial_values

    values = initial_values(board)
    basic = enumerate_deductions(board, values)
    assert {family(d["technique"]["kind"]) for d in basic} <= set(FAMILIES)
    assert solve_path(board)["hardest_family"] == "beyond"
    families, excluded = select_techniques("all", "uniqueness,contradiction,aic")
    assert "uniqueness" not in families and "contradiction" not in families and "aic" in excluded
    path = solve_path(board, families=families, exclude=excluded)
    assert all(s["technique"]["kind"] not in ("aic", "unique_rectangle", "bug_plus_one", "contradiction")
               for s in path["steps"])
    assert select_techniques("basic,wing")[0] == FAMILIES + ("wing",)
    with pytest.raises(ValueError):
        select_techniques("telepathy")


def test_v4_round_trip_and_evidence_for_advanced_kinds() -> None:
    from deduction_format import completion, evidence_errors, parse_answer

    from sudoku_engine import canonical

    seen = set()
    for board, values, d, _ in _advanced_examples(30):
        for fmt in ("v4", "v4think"):
            text = completion(d, board, values, fmt)
            parsed, obj = parse_answer(("" if fmt == "v4" else "<think>\n") + text, fmt)
            assert parsed is not None, (fmt, text)
            assert canonical(parsed) == canonical(d), (text, parsed, d)
            assert evidence_errors(obj, board, values) == [], text
            validate_witness(board, values, parsed)
        seen.add(d["technique"]["kind"])
    assert len(seen) >= 5
