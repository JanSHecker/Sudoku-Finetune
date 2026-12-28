"""Round-trip and checker tests for the v4 evidence format (CPU only).

Every deduction the engine finds on states sampled from real solve paths is
rendered in each format, parsed back, and must equal the original deduction,
pass the validator, and have correct evidence. Corrupted answers must be caught.
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from deduction_format import (  # noqa: E402
    FORMATS,
    choose_target,
    completion,
    evidence_errors,
    parse_answer,
    render_v4,
)
from sudoku_engine import apply, easiest_deduction, enumerate_deductions, family, initial_values  # noqa: E402
from validate_sudoku_deduction_dataset import apply_deduction, validate_witness  # noqa: E402

POOL = Path("artifacts/datasets/pools/pool-2026121201.graded.jsonl")


PREPARED = Path("artifacts/datasets/deduction-v4/path-states.jsonl")


def sample_states(limit_puzzles: int = 300, seed: int = 7):
    rng = random.Random(seed)
    if not POOL.exists():
        # On the GPU instance the puzzle pool is not uploaded; use prepared states.
        from sudoku_engine import parse_candidate_lines
        with PREPARED.open(encoding="utf-8") as stream:
            for index, line in enumerate(stream):
                if index % 32 == 0:
                    row = json.loads(line)
                    yield row["board"], parse_candidate_lines(row["candidate_grid"]), row["solution"]
        return
    rows = []
    with POOL.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            # Keep fish/locked-rich puzzles over-represented.
            if row["hardest_family"] in ("fish", "locked", "subset", "beyond") or rng.random() < 0.2:
                rows.append(row)
            if len(rows) >= limit_puzzles:
                break
    for row in rows:
        board, values = row["puzzle"], initial_values(row["puzzle"])
        for _ in range(row["steps"]):
            if rng.random() < 0.25:
                yield board, values, row["solution"]
            step = easiest_deduction(board, values)
            if step is None:
                break
            board, values = apply(board, values, step)


def main() -> None:
    kinds = Counter()
    states = 0
    rng = random.Random(1)
    for board, values, solution in sample_states():
        states += 1
        deductions = enumerate_deductions(board, values)
        for deduction in deductions:
            kinds[deduction["technique"]["kind"]] += 1
            for fmt in FORMATS:
                text = completion(deduction, board, values, fmt)
                parsed, obj = parse_answer(text, fmt)
                assert parsed == deduction, (fmt, text, parsed, deduction)
                validate_witness(board, values, parsed)
                apply_deduction(board, values, parsed)
                if fmt != "v3":
                    assert evidence_errors(obj, board, values) == [], (text, evidence_errors(obj, board, values))
            obj = render_v4(deduction, board, values)
            assert list(obj)[0] == "technique" and list(obj)[-2:] == ["place", "eliminate"]
        if deductions:
            # v4 target: easiest family, smallest evidence.
            target = choose_target(deductions, board, values, "v4", rng)
            assert family(target["technique"]["kind"]) in {family(d["technique"]["kind"]) for d in deductions}
            legacy = choose_target(deductions, board, values, "v3", rng)
            assert family(target["technique"]["kind"]) == family(legacy["technique"]["kind"])
        # Corruptions of a hidden single are caught.
        hidden = [d for d in deductions if d["technique"]["kind"] == "hidden_single"]
        if hidden:
            obj = render_v4(hidden[0], board, values)
            if len(obj["scan"]) > 1:
                dropped = dict(obj, scan=obj["scan"][1:])
                assert "scan_missing_cell" in evidence_errors(dropped, board, values)
                cell, cands = obj["scan"][0].split(":")
                other = next(d for d in "123456789" if d not in cands)
                wrong = dict(obj, scan=[f"{cell}:{''.join(sorted(cands + other))}"] + obj["scan"][1:])
                assert "scan_wrong_candidates" in evidence_errors(wrong, board, values)
            moved = [e.split(":")[0] for e in obj["scan"] if str(obj["digit"]) not in e.split(":")[1]]
            if moved:
                bad = dict(obj, positions=[moved[0]])
                assert "positions_do_not_follow_scan" in evidence_errors(bad, board, values)
    for bad in ("", "{", "[]", '{"technique":"hidden_single"}', '{"technique":"x","place":[],"eliminate":[]}',
                '{"technique":"naked_single","scan":["r1c1:5"],"place":["r0c1=5"],"eliminate":[]}'):
        assert parse_answer(bad, "v4")[0] is None, bad
    assert parse_answer('{"a":1}', "v4think") == (None, None)
    # Conclusion-only answers (zero-shot baselines), with and without thinking.
    parsed, _ = parse_answer('<think>hmm</think>\nSo: {"place":["r1c5=8","r2c2=6"],"eliminate":["r9c9-1"]}', "answer")
    assert parsed["placements"] == [{"cell": 4, "digit": 8}, {"cell": 10, "digit": 6}]
    assert parsed["eliminations"] == [{"cell": 80, "digit": 1}]
    assert parse_answer("no json here", "answer") == (None, None)
    # The v3 prompt is byte-identical to the one the v3 arms were trained on.
    from deduction_format import deduction_prompt
    from format_sudoku_deduction_prompts import deduction_prompt as legacy_prompt
    board, values, _ = next(sample_states(1))
    assert deduction_prompt(board, values, "v3") == legacy_prompt(board, values)
    assert deduction_prompt(board, values, "v4").endswith(legacy_prompt(board, values).split("\n\n", 1)[1])
    for needed in ("naked_single", "hidden_single", "naked_pair", "hidden_pair", "pointing", "claiming", "fish"):
        assert kinds[needed] > 0, (needed, kinds)
    print("ok", {"states": states, "deductions": sum(kinds.values()), "kinds": dict(kinds)})


if __name__ == "__main__":
    main()
