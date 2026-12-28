"""Replay unsound predictions through the validator and classify why they fail.

The evaluator only records sound / unsound. This script re-runs validate_witness
and apply_deduction on every unsound prediction and records the exception
message, so failures can be grouped (e.g. "pattern does not exist" versus
"pattern exists but the eliminations are wrong").

Usage: python analyze_failures.py ARM BENCH [ARM BENCH ...]
Reads artifacts/results/deduction-v3/<ARM>.<BENCH>.predictions.jsonl and the
matching benchmark file; prints a summary and writes
artifacts/results/deduction-v3/failures/<ARM>.<BENCH>.json.
"""

from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evaluation"))

from evaluate_sudoku_deductions import parse_prediction, rule_key  # noqa: E402
from validate_sudoku_deduction_dataset import validate_witness  # noqa: E402
from build_sudoku_deduction_dataset import apply_deduction  # noqa: E402

RESULTS = ROOT / "artifacts" / "results" / "deduction-v3"
BENCH_FILES = {
    "B1": "bench-natural.jsonl",
    "B2": "bench-isolated.jsonl",
}


def candidate_values(state: dict) -> list[str]:
    return [
        token[1:-1] if token.startswith("[") and token.endswith("]") else token
        for line in state["candidate_grid"]
        for token in line.split()
    ]


def solve(board: str, values: list[str]) -> str | None:
    """Backtracking solve of the current state (puzzles have unique solutions)."""
    cells = list(board)
    options = [set(values[i]) if cells[i] == "0" else set() for i in range(81)]
    peers = [
        {j for j in range(81) if j != i and (j // 9 == i // 9 or j % 9 == i % 9
         or (j // 27 == i // 27 and j % 9 // 3 == i % 9 // 3))}
        for i in range(81)
    ]

    def search() -> bool:
        empty = [i for i in range(81) if cells[i] == "0"]
        if not empty:
            return True
        cell = min(empty, key=lambda i: len(options[i] - {cells[p] for p in peers[i]}))
        for digit in sorted(options[cell] - {cells[p] for p in peers[cell]}):
            cells[cell] = digit
            if search():
                return True
        cells[cell] = "0"
        return False

    return "".join(cells) if search() else None


def conclusion_truth(row: dict, prediction: dict) -> str:
    """Is the claimed conclusion consistent with the solution, whatever the witness says?"""
    solution = solve(row["state"]["board"], candidate_values(row["state"]))
    if solution is None:
        return "no solution"
    try:
        ok = all(solution[p["cell"]] == str(p["digit"]) for p in prediction.get("placements", [])) and all(
            solution[e["cell"]] != str(e["digit"]) for e in prediction.get("eliminations", []))
    except (KeyError, TypeError, IndexError):
        return "malformed"
    if not prediction.get("placements") and not prediction.get("eliminations"):
        return "empty conclusion"
    return "conclusion true" if ok else "conclusion FALSE"


def classify(row: dict, prediction: dict | None) -> str:
    # Messages contain cell numbers; mask them so identical failures group together.
    return re.sub(r"\d+", "N", _classify(row, prediction))


def _classify(row: dict, prediction: dict | None) -> str:
    if prediction is None:
        return "unparseable"
    board = row["state"]["board"]
    values = candidate_values(row["state"])
    try:
        validate_witness(board, values, prediction)
    except (KeyError, TypeError, ValueError, IndexError, AttributeError) as error:
        return f"witness: {error}"
    try:
        apply_deduction(board, values, prediction)
    except (KeyError, TypeError, ValueError, IndexError, AttributeError) as error:
        return f"apply: {error}"
    return "sound"


def analyze(arm: str, bench: str) -> dict:
    rows = {}
    for line in open(ROOT / "artifacts" / "datasets" / "deduction-v3" / BENCH_FILES[bench], encoding="utf-8"):
        row = json.loads(line)
        rows[row["id"]] = row
    preds = [
        json.loads(line)
        for line in open(RESULTS / f"{arm}.{bench}.predictions.jsonl", encoding="utf-8")
    ]
    reasons = collections.Counter()
    by_category = collections.defaultdict(collections.Counter)
    rule_available = collections.Counter()
    truth = collections.Counter()
    examples = collections.defaultdict(list)
    for pred in preds:
        if pred["sound_deduction"]:
            continue
        row = rows[pred["id"]]
        prediction = parse_prediction(pred["raw_output"], pred["model_id"])
        reason = classify(row, prediction)
        reasons[reason] += 1
        by_category[row["category"]][reason] += 1
        # Was the technique the model claimed actually available in this state?
        if prediction is not None:
            truth[(row["category"], conclusion_truth(row, prediction))] += 1
            available = {rule_key(item) for item in row["valid_deductions"]}
            rule_available["claimed rule available" if rule_key(prediction) in available
                           else "claimed rule NOT available"] += 1
        if len(examples[reason]) < 3:
            examples[reason].append({"id": pred["id"], "target": row["target_deduction"],
                                     "prediction": prediction})
    report = {
        "arm": arm,
        "bench": bench,
        "total": len(preds),
        "unsound": sum(reasons.values()),
        "reasons": dict(reasons.most_common()),
        "by_category": {key: dict(value.most_common()) for key, value in by_category.items()},
        "claimed_rule_availability": dict(rule_available),
        "conclusion_truth": {f"{c}: {t}": n for (c, t), n in sorted(truth.items())},
        "examples": examples,
    }
    out = RESULTS / "failures"
    out.mkdir(exist_ok=True)
    (out / f"{arm}.{bench}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: list[str]) -> None:
    if len(argv) < 2 or len(argv) % 2:
        raise SystemExit(__doc__)
    for arm, bench in zip(argv[::2], argv[1::2]):
        report = analyze(arm, bench)
        print(f"===== {arm} {bench}: {report['unsound']} unsound of {report['total']}")
        for reason, count in report["reasons"].items():
            print(f"  {count:4d}  {reason}")
        for category, reasons in report["by_category"].items():
            print(f"  [{category}] " + "; ".join(f"{r}={c}" for r, c in reasons.items()))
        print("  " + json.dumps(report["claimed_rule_availability"]))
        print("  " + json.dumps(report["conclusion_truth"]))


if __name__ == "__main__":
    main(sys.argv[1:])
