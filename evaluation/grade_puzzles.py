"""Grade puzzles by the hardest technique family their easiest-first solve needs.

Input: generator TSV (puzzle<TAB>solution) or metadata JSONL. Output: one JSONL
record per puzzle with ``hardest_family`` in
``single | subset | locked | fish | beyond`` with the basic techniques,
or any family of ``--techniques`` (``beyond`` = the supported
techniques stall before the grid is solved), plus per-family step counts.
Every solve step is checked against the known solution, so a grading bug
cannot silently corrupt a pool.

Example::

    python evaluation/grade_puzzles.py --input puzzles.tsv --output graded.jsonl --workers 12
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
from typing import Any

from sudoku_engine import family, rule_key, select_techniques, solve_path

FAMILY_LETTER = {"single": "s", "subset": "u", "locked": "l", "fish": "f", "finned_fish": "n", "wing": "w",
                 "uniqueness": "q", "chain": "c", "als": "a", "contradiction": "x"}
SELECTION: tuple = select_techniques()
VALIDATE = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--techniques", default="basic",
                        help="Families to solve with: basic, advanced, all, or family names (comma-separated).")
    parser.add_argument("--exclude-techniques", default="",
                        help="Families, kinds or rule keys to leave out, e.g. uniqueness,contradiction.")
    parser.add_argument("--limit", type=int, help="Grade only the first N puzzles.")
    parser.add_argument("--validate", action="store_true",
                        help="Also check every step with the independent validator (slower).")
    return parser.parse_args()


def read_puzzles(paths: list[Path]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                line = line.strip()
                if not line:
                    continue
                if line.startswith("{"):
                    row = json.loads(line)
                    record = {"puzzle": row["puzzle"], "solution": row["solution"], "score": row.get("score")}
                else:
                    puzzle, solution = line.split("\t")[:2]
                    record = {"puzzle": puzzle, "solution": solution, "score": None}
                if record["puzzle"] in seen:
                    continue
                seen.add(record["puzzle"])
                out.append(record)
    return out


def _init(selection, validate: bool = False) -> None:
    global SELECTION, VALIDATE
    SELECTION, VALIDATE = selection, validate


def grade(record: dict[str, Any]) -> dict[str, Any]:
    path = solve_path(record["puzzle"], families=SELECTION[0], exclude=SELECTION[1])
    solution = record["solution"]
    for board, values in path["states"] + [(path["final_board"], path["final_values"])]:
        for cell in range(81):
            if board[cell] != "0":
                assert board[cell] == solution[cell], "solve path placed a wrong digit"
            else:
                assert solution[cell] in values[cell], "solve path eliminated the solution digit"
    if VALIDATE:
        from validate_sudoku_deduction_dataset import validate_witness

        for (board, values), step in zip(path["states"], path["steps"]):
            validate_witness(board, values, step)
    counts = Counter(family(step["technique"]["kind"]) for step in path["steps"])
    rules = Counter(rule_key(step) for step in path["steps"])
    return {
        "puzzle": record["puzzle"],
        "solution": solution,
        "score": record["score"],
        "hardest_family": path["hardest_family"],
        "hardest_family_reached": path["hardest_family_reached"],
        "steps": len(path["steps"]),
        "family_steps": dict(counts),
        "rule_steps": dict(rules),
        # One letter per solve step: s=single u=subset l=locked f=fish, then
        # n=finned fish w=wing q=uniqueness c=chain a=ALS x=contradiction. The
        # dataset builder replays the path to recover any selected state.
        "family_sequence": "".join(FAMILY_LETTER[family(step["technique"]["kind"])] for step in path["steps"]),
        "empty_cells_left": path["final_board"].count("0"),
    }


def main() -> None:
    args = parse_args()
    records = read_puzzles(args.input)[: args.limit]
    selection = select_techniques(args.techniques, args.exclude_techniques)
    started = time.perf_counter()
    with Pool(args.workers, initializer=_init, initargs=(selection, args.validate)) as pool:
        graded = pool.map(grade, records, chunksize=16)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        for row in graded:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
    summary = Counter(row["hardest_family"] for row in graded)
    rules = Counter()
    for row in graded:
        rules.update(row["rule_steps"])
    print(json.dumps({"puzzles": len(graded), "techniques": list(selection[0]),
                      "excluded": sorted(selection[1]), "hardest_family": dict(summary),
                      "rule_steps": dict(rules.most_common()),
                      "seconds": round(time.perf_counter() - started, 1)}, indent=2))


if __name__ == "__main__":
    main()
