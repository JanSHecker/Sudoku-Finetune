"""Build the deduction-v3 training sets and the technique-aware benchmarks.

Input is one or more graded puzzle pools from ``grade_puzzles.py``. Every
puzzle is assigned to ``train``, ``validation`` or ``test`` by a hash of the
puzzle string (see ``split_of``), so a puzzle can never appear in two splits, whichever pool it
came from. Puzzles that appear in any older dataset (``--exclude``) are
dropped entirely, which keeps the old benchmarks and the warm-start adapters
uncontaminated.

Every state comes from an easiest-first solve path, and its target is the
engine's canonical easiest deduction. The state's *category* is the family
of that deduction, which is the easiest family available in the state.

Outputs, all in ``--output-dir``:

* ``train-<variant>.jsonl`` holds one training file per ``--train-variant``.
  Each file contains ``train`` rows plus a small ``validation`` slice. Rows
  are ordered so that every prefix keeps the variant's family mix, which
  lets data-scaling runs use ``--max-train-rows`` on one file.
* ``bench-natural.jsonl`` (B1): states sampled uniformly from solve paths.
  First-try soundness here predicts Stage 4.
* ``bench-isolated.jsonl`` (B2): states whose easiest available family is
  exactly X. On a fish-isolated state no single, subset or locked candidate
  exists, so any sound answer must be a fish. That makes the per-family
  scores mean something, which benchmark-v2 does not guarantee.
* ``bench-loop.jsonl`` (B3): whole puzzles grouped by the hardest family
  their solve needs, used for Stage 3/4 loop evaluation.
* ``manifest.json`` records sizes, mixes, hashes, the overlap audit and
  shortages.

Example::

    python evaluation/build_deduction_v3.py \
        --pool artifacts/datasets/pools/pool-a.graded.jsonl \
        --exclude artifacts/datasets/training/traces/trace-balance-500.jsonl \
        --output-dir artifacts/datasets/deduction-v3 \
        --train-variant hardmix:single=0.45,subset=0.25,locked=0.18,fish=0.12:64000 \
        --train-variant natural:natural:64000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Iterable

from format_sudoku_deduction_prompts import FORMAT_NAME, deduction_prompt
from sudoku_engine import (
    FAMILIES,
    apply,
    candidate_lines,
    canonical,
    deduction_sort_key,
    easiest_deduction,
    enumerate_deductions,
    family,
    initial_values,
    random_symmetry,
    rule_key,
    transform_state,
)

LETTER_FAMILY = {"s": "single", "u": "subset", "l": "locked", "f": "fish"}
SPLITS = ("train", "validation", "test")
LOOP_COLUMNS = ("single", "subset", "locked", "fish", "beyond")


# ---------------------------------------------------------------- arguments


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pool", type=Path, action="append", required=True)
    parser.add_argument("--exclude", type=Path, action="append", default=[],
                        help="JSONL whose 'puzzle' fields must not appear in any new split.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-variant", action="append", default=[],
                        help="name:mix:rows where mix is 'natural' or family=share,...")
    parser.add_argument("--validation-rows", type=int, default=512)
    parser.add_argument("--natural-rows", type=int, default=1000)
    parser.add_argument("--isolated-rows", type=int, default=250, help="Per family.")
    parser.add_argument("--loop-puzzles", type=int, default=100, help="Per hardest-family column.")
    parser.add_argument("--max-augment-repeats", type=int, default=4,
                        help="If a family is short of unique states, fill with up to this many "
                             "symmetry-transformed copies per state (training only).")
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    return parser.parse_args()


def parse_variant(text: str) -> dict[str, Any]:
    name, mix, rows = text.split(":")
    if mix == "natural":
        shares = None
    else:
        shares = {}
        for part in mix.split(","):
            key, value = part.split("=")
            if key not in FAMILIES:
                raise ValueError(f"unknown family in mix: {key}")
            shares[key] = float(value)
        total = sum(shares.values())
        shares = {key: value / total for key, value in shares.items()}
    return {"name": name, "shares": shares, "rows": int(rows)}


# ---------------------------------------------------------------- pools


# Test share per puzzle class. Fish-requiring puzzles are about 0.2% of the
# generator's output, so they get a larger test share. Otherwise the Stage 3/4
# fish column would hold only a few dozen puzzles. Fish states for training
# come mostly from puzzles that stall beyond the engine, so this costs little.
TEST_SHARE = {"fish": 25}
VALIDATION_SHARE = 5


def split_of(puzzle: str, hardest_family: str = "") -> str:
    bucket = int(hashlib.sha256(puzzle.encode()).hexdigest()[:8], 16) % 100
    test_share = TEST_SHARE.get(hardest_family, 5)
    if bucket >= 100 - test_share:
        return "test"
    return "validation" if bucket >= 100 - test_share - VALIDATION_SHARE else "train"


def read_excluded(paths: Iterable[Path]) -> set[str]:
    excluded: set[str] = set()
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    puzzle = json.loads(line).get("puzzle")
                    if isinstance(puzzle, str):
                        excluded.add(puzzle)
    return excluded


def read_pools(paths: list[Path], excluded: set[str]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    puzzles: dict[str, dict[str, Any]] = {}
    audit = Counter()
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                audit["read"] += 1
                if row["puzzle"] in excluded:
                    audit["dropped_overlap_with_old_datasets"] += 1
                    continue
                if row["puzzle"] in puzzles:
                    audit["dropped_duplicate"] += 1
                    continue
                row["split"] = split_of(row["puzzle"], row["hardest_family"])
                puzzles[row["puzzle"]] = row
    return list(puzzles.values()), dict(audit)


# ---------------------------------------------------------------- row building


def state_at(puzzle: str, step: int) -> tuple[str, list[str], list[dict[str, Any]]]:
    """Replay the easiest-first path to the state before ``step``."""
    board, values = puzzle, initial_values(puzzle)
    for _ in range(step):
        board, values = apply(board, values, easiest_deduction(board, values))
    return board, values, enumerate_deductions(board, values)


def transform_solution(solution: str, sym: dict[str, Any]) -> str:
    board, _ = transform_state(solution, list(solution), sym)
    return board


def make_row(task: dict[str, Any]) -> dict[str, Any]:
    puzzle, solution, step = task["puzzle"], task["solution"], task["step"]
    board, values, deductions = state_at(puzzle, step)
    sym = task.get("symmetry")
    if sym is not None:
        board, values = transform_state(board, values, sym)
        solution = transform_solution(solution, sym)
        deductions = enumerate_deductions(board, values)
    # Ground-truth guard: the state must still be consistent with the solution.
    for cell in range(81):
        if board[cell] != "0":
            assert board[cell] == solution[cell]
        else:
            assert solution[cell] in values[cell]
    target = min(deductions, key=deduction_sort_key)
    category = family(target["technique"]["kind"])
    assert category == task["expected_category"], (task, category)
    available = Counter(family(item["technique"]["kind"]) for item in deductions)
    key = f"{puzzle}|{step}|{json.dumps(sym, sort_keys=True) if sym else ''}|{task['purpose']}"
    row = {
        "schema": "sudoku-deduction-example",
        "schema_version": 1,
        "dataset": "sudoku-deduction-v3",
        "id": "dv3-" + hashlib.sha256(key.encode()).hexdigest()[:16],
        "purpose": task["purpose"],
        "puzzle": puzzle,
        "split": task["split"],
        "source_step": step,
        "puzzle_hardest_family": task["hardest_family"],
        "augmentation": sym,
        "state": {"board": board, "candidate_grid": candidate_lines(board, values)},
        "prompt": deduction_prompt(board, values),
        "prompt_format": FORMAT_NAME,
        "target_deduction": target,
        "completion": canonical(target),
        "target_rule": rule_key(target),
        "category": category,
        "available_by_family": {fam: available.get(fam, 0) for fam in FAMILIES},
        "empty_cells": board.count("0"),
    }
    if task["with_valid"]:
        row["valid_deductions"] = deductions
        row["valid_deduction_count"] = len(deductions)
    return row


# ---------------------------------------------------------------- selection


def states_by_family(puzzles: list[dict[str, Any]]) -> dict[str, list[tuple[int, int]]]:
    """(puzzle index, step) pairs grouped by the state's easiest family."""
    grouped: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for index, puzzle in enumerate(puzzles):
        for step, letter in enumerate(puzzle["family_sequence"]):
            grouped[LETTER_FAMILY[letter]].append((index, step))
    return grouped


def pick_spread(candidates: list[tuple[int, int]], wanted: int, rng: random.Random,
                per_puzzle: int) -> list[tuple[int, int]]:
    """Sample without replacement, preferring few states per puzzle."""
    pool = candidates[:]
    rng.shuffle(pool)
    chosen: list[tuple[int, int]] = []
    used: Counter = Counter()
    cap = per_puzzle
    while len(chosen) < wanted and pool:
        remaining = []
        for item in pool:
            if len(chosen) >= wanted:
                remaining.append(item)
            elif used[item[0]] < cap:
                chosen.append(item)
                used[item[0]] += 1
            else:
                remaining.append(item)
        if len(remaining) == len(pool):
            cap += 1  # Relax the cap only when nothing else fits.
        pool = remaining
    return chosen


def stratified_order(per_family: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Interleave families so every prefix keeps the overall mix."""
    keyed = []
    for fam, rows in per_family.items():
        for index, row in enumerate(rows):
            keyed.append(((index + 0.5) / len(rows), FAMILIES.index(fam), row))
    keyed.sort(key=lambda item: (item[0], item[1]))
    return [row for _, _, row in keyed]


def training_tasks(puzzles, split, shares, rows, rng, max_repeats, purpose):
    pool = [p for p in puzzles if p["split"] == split]
    grouped = states_by_family(pool)
    if shares is None:
        total_states = sum(len(v) for v in grouped.values())
        shares = {fam: len(grouped[fam]) / total_states for fam in FAMILIES}
    tasks_by_family: dict[str, list[dict[str, Any]]] = {}
    shortages = {}
    for fam in FAMILIES:
        wanted = round(rows * shares.get(fam, 0.0))
        if wanted == 0:
            continue
        chosen = pick_spread(grouped[fam], wanted, rng, per_puzzle=1 if fam == "single" else 2)
        tasks = [base_task(pool[i], step, split, fam, purpose, with_valid=False) for i, step in chosen]
        unique = len(tasks)
        if unique < wanted and unique:
            # Fill a shortage with symmetry-transformed copies of the same states.
            repeats = 0
            while len(tasks) < wanted and repeats < max_repeats:
                for i, step in chosen:
                    if len(tasks) >= wanted:
                        break
                    task = base_task(pool[i], step, split, fam, purpose, with_valid=False)
                    task["symmetry"] = random_symmetry(rng)
                    tasks.append(task)
                repeats += 1
        if len(tasks) < wanted:
            shortages[fam] = {"wanted": wanted, "built": len(tasks), "unique_states": unique}
        elif unique < wanted:
            shortages[fam] = {"wanted": wanted, "built": len(tasks), "unique_states": unique,
                              "filled_with_symmetry": len(tasks) - unique}
        tasks_by_family[fam] = tasks
    return tasks_by_family, shares, shortages


def base_task(puzzle: dict[str, Any], step: int, split: str, fam: str, purpose: str,
              with_valid: bool) -> dict[str, Any]:
    return {
        "puzzle": puzzle["puzzle"],
        "solution": puzzle["solution"],
        "step": step,
        "split": split,
        "expected_category": fam,
        "hardest_family": puzzle["hardest_family"],
        "purpose": purpose,
        "with_valid": with_valid,
    }


# ---------------------------------------------------------------- output


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    # newline="\n": the recorded hash must match the bytes on disk on Windows too.
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            line = json.dumps(row, sort_keys=True) + "\n"
            digest.update(line.encode())
            stream.write(line)
    return digest.hexdigest()


def describe(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "rows": len(rows),
        "puzzles": len({row["puzzle"] for row in rows}),
        "by_split": dict(Counter(row["split"] for row in rows)),
        "by_category": dict(Counter(row["category"] for row in rows)),
        "by_rule": dict(sorted(Counter(row["target_rule"] for row in rows).items())),
        "augmented": sum(row["augmentation"] is not None for row in rows),
        "prompt_characters_max": max(len(row["prompt"]) for row in rows),
        "completion_characters_max": max(len(row["completion"]) for row in rows),
    }


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    rng = random.Random(args.seed)
    excluded = read_excluded(args.exclude)
    puzzles, audit = read_pools(args.pool, excluded)
    puzzles.sort(key=lambda p: p["puzzle"])  # Determinism regardless of pool order.
    args.output_dir.mkdir(parents=True, exist_ok=True)

    split_counts = Counter(p["split"] for p in puzzles)
    hardest_counts = {s: dict(Counter(p["hardest_family"] for p in puzzles if p["split"] == s)) for s in SPLITS}
    state_counts = {s: {fam: len(v) for fam, v in states_by_family([p for p in puzzles if p["split"] == s]).items()}
                    for s in SPLITS}
    manifest: dict[str, Any] = {
        "schema": "sudoku-deduction-v3-manifest",
        "seed": args.seed,
        "pools": [str(p) for p in args.pool],
        "excluded_sources": [str(p) for p in args.exclude],
        "excluded_puzzles": len(excluded),
        "overlap_audit": audit,
        "puzzles_by_split": dict(split_counts),
        "hardest_family_by_split": hardest_counts,
        "states_by_split_and_family": state_counts,
        "outputs": {},
    }

    jobs: list[tuple[str, list[dict[str, Any]], dict[str, Any]]] = []

    # Training variants.
    for spec in map(parse_variant, args.train_variant):
        variant_rng = random.Random(f"{args.seed}|{spec['name']}")
        train_tasks, shares, shortages = training_tasks(
            puzzles, "train", spec["shares"], spec["rows"], variant_rng, args.max_augment_repeats, "train")
        val_tasks, _, _ = training_tasks(
            puzzles, "validation", shares, args.validation_rows, variant_rng, args.max_augment_repeats, "validation")
        jobs.append((f"train-{spec['name']}.jsonl",
                     [train_tasks, val_tasks],
                     {"kind": "train", "mix": "natural" if spec["shares"] is None else spec["shares"],
                      "effective_shares": shares, "shortages": shortages}))

    test = [p for p in puzzles if p["split"] == "test"]
    bench_rng = random.Random(f"{args.seed}|bench")

    # B1: natural distribution, one state per puzzle.
    natural_puzzles = bench_rng.sample(test, min(args.natural_rows, len(test)))
    natural = []
    for p in natural_puzzles:
        if not p["family_sequence"]:
            continue
        step = bench_rng.randrange(len(p["family_sequence"]))
        natural.append(base_task(p, step, "test", LETTER_FAMILY[p["family_sequence"][step]], "bench-natural", True))
    jobs.append(("bench-natural.jsonl", [{"all": natural}], {"kind": "benchmark", "benchmark": "B1 natural"}))

    # B2: technique-isolated, the easiest available family is exactly X.
    grouped = states_by_family(test)
    isolated: dict[str, list[dict[str, Any]]] = {}
    iso_short = {}
    for fam in FAMILIES:
        chosen = pick_spread(grouped[fam], args.isolated_rows, bench_rng, per_puzzle=1)
        isolated[fam] = [base_task(test[i], step, "test", fam, "bench-isolated", True) for i, step in chosen]
        if len(chosen) < args.isolated_rows:
            iso_short[fam] = {"wanted": args.isolated_rows, "built": len(chosen)}
    jobs.append(("bench-isolated.jsonl", [isolated], {"kind": "benchmark", "benchmark": "B2 isolated",
                                                       "shortages": iso_short}))

    # Build every row in parallel; the replay is the expensive part.
    flat: list[dict[str, Any]] = []
    layout = []
    for name, groups, meta in jobs:
        spans = []
        for group in groups:
            for fam, tasks in group.items():
                spans.append((fam, len(flat), len(flat) + len(tasks)))
                flat.extend(tasks)
        layout.append((name, spans, meta))
    with Pool(args.workers) as pool:
        built = pool.map(make_row, flat, chunksize=32)

    for name, spans, meta in layout:
        if meta["kind"] == "train":
            train_part = {fam: built[a:b] for fam, a, b in spans if built[a:b] and built[a]["split"] == "train"}
            val_part = {fam: built[a:b] for fam, a, b in spans if built[a:b] and built[a]["split"] == "validation"}
            rows = stratified_order(train_part) + stratified_order(val_part)
        else:
            rows = [row for _, a, b in spans for row in built[a:b]]
        sha = write_jsonl(args.output_dir / name, rows)
        manifest["outputs"][name] = meta | {"sha256": sha} | describe(rows)

    # B3: loop puzzles by hardest family.
    loop_rows = []
    loop_short = {}
    for column in LOOP_COLUMNS:
        members = [p for p in test if p["hardest_family"] == column]
        chosen = bench_rng.sample(members, min(args.loop_puzzles, len(members)))
        if len(chosen) < args.loop_puzzles:
            loop_short[column] = {"wanted": args.loop_puzzles, "built": len(chosen)}
        for p in chosen:
            loop_rows.append({
                "schema": "sudoku-loop-puzzle",
                "schema_version": 1,
                "id": "loop-" + hashlib.sha256(p["puzzle"].encode()).hexdigest()[:16],
                "puzzle": p["puzzle"],
                "solution": p["solution"],
                "hardest_family": column,
                "solver_steps": p["steps"],
                "family_steps": p["family_steps"],
                "empty_cells": p["puzzle"].count("0"),
                "empty_cells_left_by_engine": p["empty_cells_left"],
            })
    sha = write_jsonl(args.output_dir / "bench-loop.jsonl", loop_rows)
    manifest["outputs"]["bench-loop.jsonl"] = {
        "kind": "benchmark", "benchmark": "B3 loop", "sha256": sha, "rows": len(loop_rows),
        "by_hardest_family": dict(Counter(r["hardest_family"] for r in loop_rows)), "shortages": loop_short}

    # Final leakage audit across everything that was written.
    split_sets = defaultdict(set)
    for name in manifest["outputs"]:
        with (args.output_dir / name).open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                split_sets[row.get("split", "test")].add(row["puzzle"])
    manifest["leakage_check"] = {
        "train_x_validation": len(split_sets["train"] & split_sets["validation"]),
        "train_x_test": len(split_sets["train"] & split_sets["test"]),
        "validation_x_test": len(split_sets["validation"] & split_sets["test"]),
        "any_x_excluded": len((split_sets["train"] | split_sets["validation"] | split_sets["test"]) & excluded),
    }
    assert not any(manifest["leakage_check"].values()), manifest["leakage_check"]
    manifest["seconds"] = round(time.perf_counter() - started, 1)
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("overlap_audit", "puzzles_by_split", "leakage_check", "seconds")}, indent=2))
    for name, out in manifest["outputs"].items():
        print(name, out.get("rows"), out.get("by_category") or out.get("by_hardest_family"), out.get("shortages") or "")


if __name__ == "__main__":
    main()
