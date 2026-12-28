"""Build the deduction-v4 training sets and benchmark variants.

v4 corrects choices that v3 made by accident (see ``experiments/IDEAS.md``):

* **Phase x technique mix (D1).** v3 balanced techniques only, which left the
  opening (50+ empty cells) underweighted although every loop run must get
  through it. v4 sets shares per phase band and, within each band, per family.
* **The model's own loop states (D2).** States E1 actually visits in the loop,
  above all the ones it got stuck on, labelled by the engine.
* **Answer formats (F1/F2/F5).** The same states are written in every format
  (``v3``, ``v4``, ``v4think``; see ``deduction_format.py``), so arms differ
  only in format and target choice.

Two steps, because the own states need a GPU run in between:

``prepare`` (CPU, local)
    Selects engine-path states by phase x family from the training split
    (plus a validation slice), converts the v3 benchmarks B1/B2 to every
    format, and writes ``collect-loop.jsonl``: training-split puzzles for the
    own-state collection run, and ``bench-x3.jsonl`` for the zero-shot
    thinking baseline.

``train-data`` (CPU, on the instance after the collection run)
    Reads the collection logs, labels the own states with the engine, and
    writes ``train-v4mix.<format>.jsonl`` for each format: own states plus
    engine-path states up to ``--rows``.

Example::

    python evaluation/build_deduction_v4.py prepare \\
        --pool artifacts/datasets/pools/pool-2026121201.graded.jsonl \\
        --exclude artifacts/datasets/training/traces/trace-balance-500.jsonl \\
        --v3-dir artifacts/datasets/deduction-v3 --output-dir artifacts/datasets/deduction-v4
    python evaluation/build_deduction_v4.py train-data --output-dir artifacts/datasets/deduction-v4 \\
        --own-states artifacts/results/deduction-v4/collect.validator.predictions.jsonl \\
        --own-states artifacts/results/deduction-v4/collect.lenient.predictions.jsonl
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
from typing import Any

from build_deduction_v3 import (
    LETTER_FAMILY,
    pick_spread,
    read_excluded,
    read_pools,
    state_at,
    transform_solution,
    write_jsonl,
)
from deduction_format import FORMATS, choose_target, completion, deduction_prompt, prompt_format_name
from sudoku_engine import (
    FAMILIES,
    candidate_lines,
    enumerate_deductions,
    family,
    parse_candidate_lines,
    random_symmetry,
    rule_key,
    transform_state,
)

BANDS = ("50+", "40-49", "30-39", "20-29", "0-19")
# Engine-path rows per phase band. Loop runs die in the opening (433 of 476
# stuck strict runs had >= 40 empty cells), so the first two bands get most.
BAND_SHARES = {"50+": 0.30, "40-49": 0.28, "30-39": 0.20, "20-29": 0.12, "0-19": 0.10}
# Family mix inside every band, close to v3 hardmix (0.45/0.25/0.18/0.12) with
# slightly more singles. Shortfalls (few hard states early and late) are filled
# with symmetry copies up to --max-augment-repeats, then with singles.
FAMILY_SHARES = {"single": 0.50, "subset": 0.22, "locked": 0.17, "fish": 0.11}
# Copies of an own state by how the model fared on it.
OWN_TIER_COPIES = {"stuck": 3, "retried": 2, "first_try": 1}
COLLECT_COLUMNS = ("single", "subset", "locked", "fish", "beyond")


def band_of(empty: int) -> str:
    if empty >= 50:
        return "50+"
    if empty >= 40:
        return "40-49"
    if empty >= 30:
        return "30-39"
    if empty >= 20:
        return "20-29"
    return "0-19"


# ---------------------------------------------------------------- arguments


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--pool", type=Path, action="append", required=True)
    prep.add_argument("--exclude", type=Path, action="append", default=[])
    prep.add_argument("--v3-dir", type=Path, required=True, help="deduction-v3 output (benchmarks are reused).")
    prep.add_argument("--output-dir", type=Path, required=True)
    prep.add_argument("--path-rows", type=int, default=96000,
                      help="Engine-path rows to prepare; train-data uses a prefix of them.")
    prep.add_argument("--validation-rows", type=int, default=512)
    prep.add_argument("--collect-puzzles", type=int, default=200, help="Per hardest-family column.")
    prep.add_argument("--x3-natural", type=int, default=200)
    prep.add_argument("--x3-isolated", type=int, default=50, help="Per family.")
    prep.add_argument("--max-augment-repeats", type=int, default=3)
    prep.add_argument("--seed", type=int, default=20261213)
    prep.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    data = sub.add_parser("train-data")
    data.add_argument("--output-dir", type=Path, required=True, help="The prepare output directory.")
    data.add_argument("--own-states", type=Path, action="append", default=[],
                      help="Loop predictions written with --record-states (collect-loop.jsonl puzzles).")
    data.add_argument("--rows", type=int, default=96000, help="Training rows in total.")
    data.add_argument("--own-share", type=float, default=0.25, help="Upper bound for own-state rows.")
    data.add_argument("--name", default="v4mix")
    data.add_argument("--seed", type=int, default=20261213)
    data.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    return parser.parse_args()


# ---------------------------------------------------------------- state rows


def path_states(puzzles: list[dict[str, Any]]) -> dict[tuple[str, str], list[tuple[int, int]]]:
    """(puzzle index, step) pairs grouped by (phase band, easiest family)."""
    grouped: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    for index, puzzle in enumerate(puzzles):
        empty = puzzle["puzzle"].count("0")
        for step, letter in enumerate(puzzle["family_sequence"]):
            grouped[(band_of(empty), LETTER_FAMILY[letter])].append((index, step))
            if letter == "s":
                empty -= 1
    return grouped


def select_path_tasks(puzzles, rows: int, rng: random.Random, max_repeats: int):
    """Tasks for ``rows`` engine-path states with the band x family mix."""
    grouped = path_states(puzzles)
    plan: dict[str, Any] = {}
    tasks: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for band in BANDS:
        band_rows = round(rows * BAND_SHARES[band])
        shortfall = 0
        for fam in ("fish", "locked", "subset", "single"):  # Singles last: they absorb shortfalls.
            wanted = round(band_rows * FAMILY_SHARES[fam]) + (shortfall if fam == "single" else 0)
            chosen = pick_spread(grouped[(band, fam)], wanted, rng, per_puzzle=1 if fam == "single" else 2)
            group = [{"puzzle": puzzles[i]["puzzle"], "solution": puzzles[i]["solution"], "step": step,
                      "split": puzzles[i]["split"], "band": band, "expected_family": fam, "source": "path",
                      "symmetry": None} for i, step in chosen]
            unique = len(group)
            repeat = 0
            while unique and len(group) < wanted and repeat < max_repeats:
                for task in group[:unique]:
                    if len(group) >= wanted:
                        break
                    group.append(task | {"symmetry": random_symmetry(rng)})
                repeat += 1
            shortfall += wanted - len(group)
            tasks[(band, fam)] = group
            plan[f"{band}/{fam}"] = {"wanted": wanted, "built": len(group), "unique": unique}
    return tasks, plan


def interleave(groups: dict[Any, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Order rows so that every prefix keeps the overall mix."""
    keyed = []
    for order, (key, rows) in enumerate(sorted(groups.items(), key=lambda kv: str(kv[0]))):
        for index, row in enumerate(rows):
            keyed.append(((index + 0.5) / len(rows), order, row))
    keyed.sort(key=lambda item: (item[0], item[1]))
    return [row for _, _, row in keyed]


def materialise(task: dict[str, Any]) -> dict[str, Any]:
    """Board, candidates and solution of a task (replay or own state, then symmetry)."""
    if task["source"] == "path":
        board, values, _ = state_at(task["puzzle"], task["step"])
    else:
        board, values = task["board"], list(task["values"])
    solution = task["solution"]
    sym = task.get("symmetry")
    if sym is not None:
        board, values = transform_state(board, values, sym)
        solution = transform_solution(solution, sym)
    for cell in range(81):
        if board[cell] != "0":
            assert board[cell] == solution[cell], "state disagrees with the solution"
        else:
            assert solution[cell] in values[cell], "state lost a solution candidate"
    key = json.dumps({k: task.get(k) for k in ("puzzle", "step", "symmetry", "source", "split")}, sort_keys=True)
    if task["source"] != "path":
        key += "|" + board + "|" + ",".join(values)
    return task | {"board": board, "values": values, "solution": solution,
                   "id": "dv4-" + hashlib.sha256(key.encode()).hexdigest()[:16]}


def state_record(task: dict[str, Any]) -> dict[str, Any]:
    state = materialise(task)
    if task["source"] == "path":
        deductions = enumerate_deductions(state["board"], state["values"])
        fam = family(min(deductions, key=lambda d: FAMILIES.index(family(d["technique"]["kind"])))["technique"]["kind"])
        assert fam == task["expected_family"], (task, fam)
    return {
        "id": state["id"], "puzzle": task["puzzle"], "split": task["split"], "source": task["source"],
        "source_step": task.get("step"), "tier": task.get("tier"), "band": band_of(state["board"].count("0")),
        "augmentation": task.get("symmetry"), "board": state["board"],
        "candidate_grid": candidate_lines(state["board"], state["values"]), "solution": state["solution"],
    }


def format_rows(state: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """One training row per answer format for a prepared state."""
    board = state["board"]
    values = parse_candidate_lines(state["candidate_grid"])
    deductions = enumerate_deductions(board, values)
    if not deductions:
        return {}
    available = Counter(family(d["technique"]["kind"]) for d in deductions)
    rng = random.Random(state["id"])  # Same v4 target for v4 and v4think.
    v4_target = choose_target(deductions, board, values, "v4", rng)
    out = {}
    for fmt in FORMATS:
        target = choose_target(deductions, board, values, "v3", rng) if fmt == "v3" else v4_target
        out[fmt] = {
            "schema": "sudoku-deduction-example",
            "schema_version": 1,
            "dataset": "sudoku-deduction-v4",
            "answer_format": fmt,
            "id": state["id"],
            "purpose": "train" if state["split"] == "train" else "validation",
            "puzzle": state["puzzle"],
            "split": state["split"],
            "source": state["source"],
            "source_step": state["source_step"],
            "own_state_tier": state["tier"],
            "band": state["band"],
            "augmentation": state["augmentation"],
            "state": {"board": board, "candidate_grid": state["candidate_grid"]},
            "prompt": deduction_prompt(board, values, fmt),
            "prompt_format": prompt_format_name(fmt),
            "target_deduction": target,
            "completion": completion(target, board, values, fmt),
            "target_rule": rule_key(target),
            "category": family(target["technique"]["kind"]),
            "available_by_family": {f: available.get(f, 0) for f in FAMILIES},
            "empty_cells": board.count("0"),
        }
        # The generation evaluator also checks membership in the engine's
        # complete set. Never put this set in the model prompt.
        if fmt == "v4think" and state["split"] == "validation":
            out[fmt]["valid_deductions"] = deductions
    return out


# ---------------------------------------------------------------- prepare


def convert_bench(path: Path, fmt: str) -> list[dict[str, Any]]:
    rows = []
    for line in path.open(encoding="utf-8"):
        row = json.loads(line)
        board = row["state"]["board"]
        values = parse_candidate_lines(row["state"]["candidate_grid"])
        target = choose_target(row["valid_deductions"], board, values, fmt, random.Random(row["id"]))
        rows.append(row | {
            "answer_format": fmt,
            "prompt": deduction_prompt(board, values, fmt),
            "prompt_format": prompt_format_name(fmt),
            "target_deduction": target,
            "target_rule": rule_key(target),
            "completion": completion(target, board, values, fmt),
        })
    return rows


def build_x3(v3_dir: Path, seed: int, n_natural: int, n_isolated: int) -> list[dict[str, Any]]:
    """States for the zero-shot thinking baseline, with a conclusion-only prompt."""
    natural = [json.loads(l) for l in (v3_dir / "bench-natural.jsonl").open(encoding="utf-8")]
    isolated = [json.loads(l) for l in (v3_dir / "bench-isolated.jsonl").open(encoding="utf-8")]
    rng = random.Random(f"{seed}|x3")
    rows = rng.sample(natural, n_natural)
    for fam in FAMILIES:
        rows += rng.sample([r for r in isolated if r["category"] == fam], n_isolated)
    out = []
    for row in rows:
        board = row["state"]["board"]
        values = parse_candidate_lines(row["state"]["candidate_grid"])
        out.append(row | {"answer_format": "answer", "prompt": deduction_prompt(board, values, "answer"),
                          "prompt_format": "sudoku-representation-v2-answer-only",
                          "x3_source": "B1" if row in natural else "B2"})
    return out


def prepare(args: argparse.Namespace) -> None:
    started = time.perf_counter()
    rng = random.Random(args.seed)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    excluded = read_excluded(args.exclude)
    puzzles, audit = read_pools(args.pool, excluded)
    puzzles.sort(key=lambda p: p["puzzle"])
    manifest: dict[str, Any] = {"schema": "sudoku-deduction-v4-prepare", "seed": args.seed,
                                "pools": [str(p) for p in args.pool], "overlap_audit": audit,
                                "band_shares": BAND_SHARES, "family_shares": FAMILY_SHARES, "outputs": {}}

    # Engine-path states for training and validation (same mix).
    train = [p for p in puzzles if p["split"] == "train"]
    validation = [p for p in puzzles if p["split"] == "validation"]
    train_tasks, train_plan = select_path_tasks(train, args.path_rows, rng, args.max_augment_repeats)
    val_tasks, _ = select_path_tasks(validation, args.validation_rows, rng, 0)
    ordered = interleave(train_tasks) + interleave(val_tasks)
    with Pool(args.workers) as pool:
        states = pool.map(state_record, ordered, chunksize=64)
    manifest["outputs"]["path-states.jsonl"] = {
        "sha256": write_jsonl(out / "path-states.jsonl", states), "rows": len(states),
        "by_split": dict(Counter(s["split"] for s in states)), "plan": train_plan,
        "note": "Ordered so that every prefix of the train rows keeps the band x family mix."}

    # Benchmarks: same states and ids as v3, prompts and targets per format.
    for name in ("bench-natural", "bench-isolated"):
        for fmt in FORMATS:
            rows = convert_bench(args.v3_dir / f"{name}.jsonl", fmt)
            file = f"{name}.{fmt}.jsonl"
            manifest["outputs"][file] = {"sha256": write_jsonl(out / file, rows), "rows": len(rows)}

    # Zero-shot thinking baseline (X3): a B1 sample plus a per-family B2 sample.
    x3 = build_x3(args.v3_dir, args.seed, args.x3_natural, args.x3_isolated)
    manifest["outputs"]["bench-x3.jsonl"] = {"sha256": write_jsonl(out / "bench-x3.jsonl", x3), "rows": len(x3)}

    # Puzzles for the own-state collection run: training split only.
    collect_rng = random.Random(f"{args.seed}|collect")
    collect = []
    for column in COLLECT_COLUMNS:
        members = [p for p in train if p["hardest_family"] == column]
        for p in collect_rng.sample(members, min(args.collect_puzzles, len(members))):
            collect.append({"schema": "sudoku-loop-puzzle", "schema_version": 1,
                            "id": "collect-" + hashlib.sha256(p["puzzle"].encode()).hexdigest()[:16],
                            "puzzle": p["puzzle"], "solution": p["solution"], "hardest_family": column,
                            "split": "train", "empty_cells": p["puzzle"].count("0")})
    manifest["outputs"]["collect-loop.jsonl"] = {
        "sha256": write_jsonl(out / "collect-loop.jsonl", collect), "rows": len(collect),
        "by_hardest_family": dict(Counter(r["hardest_family"] for r in collect))}

    # Leakage: nothing used for training may be a benchmark puzzle.
    bench_puzzles = {json.loads(l)["puzzle"] for name in ("bench-natural", "bench-isolated", "bench-loop")
                     for l in (args.v3_dir / f"{name}.jsonl").open(encoding="utf-8")}
    train_puzzles = {s["puzzle"] for s in states} | {c["puzzle"] for c in collect}
    manifest["leakage_check"] = {"training_x_benchmarks": len(train_puzzles & bench_puzzles),
                                 "training_x_excluded": len(train_puzzles & excluded)}
    assert not any(manifest["leakage_check"].values()), manifest["leakage_check"]
    manifest["seconds"] = round(time.perf_counter() - started, 1)
    (out / "prepare-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("leakage_check", "seconds")}, indent=2))
    for name, meta in manifest["outputs"].items():
        print(name, meta["rows"])


# ---------------------------------------------------------------- train-data


def own_tasks(paths: list[Path], puzzles: dict[str, dict[str, Any]], limit: int,
              rng: random.Random) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Own loop states, de-duplicated, weighted by tier, capped at ``limit`` rows."""
    seen: dict[tuple[str, str], dict[str, Any]] = {}
    skipped = 0
    tier_rank = {"stuck": 0, "retried": 1, "first_try": 2}
    for path in paths:
        for line in path.open(encoding="utf-8"):
            record = json.loads(line)
            puzzle = puzzles[record["id"]]
            for entry in record["log"]:
                state = entry.get("state")
                if state is None:
                    raise ValueError(f"{path} was written without --record-states")
                tier = "stuck" if not entry["accepted"] else ("retried" if entry["attempts"] > 1 else "first_try")
                board, values, solution = state["board"], state["values"], puzzle["solution"]
                if not all((board[c] == solution[c]) if board[c] != "0" else (solution[c] in values[c])
                           for c in range(81)):
                    skipped += 1  # Only possible after a wrong step (free mode); never train on it.
                    continue
                key = (state["board"], ",".join(state["values"]))
                if key not in seen or tier_rank[tier] < tier_rank[seen[key]["tier"]]:
                    seen[key] = {"puzzle": puzzle["puzzle"], "solution": puzzle["solution"], "split": "train",
                                 "board": state["board"], "values": state["values"], "tier": tier,
                                 "source": "own", "step": None, "symmetry": None}
    by_tier: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for task in seen.values():
        by_tier[task["tier"]].append(task)
    tasks: list[dict[str, Any]] = []
    for tier in ("stuck", "retried", "first_try"):
        group = by_tier[tier]
        rng.shuffle(group)
        for task in group:
            copies = [task] + [task | {"symmetry": random_symmetry(rng)} for _ in range(OWN_TIER_COPIES[tier] - 1)]
            for copy in copies:
                if len(tasks) < limit:
                    tasks.append(copy)
    stats = {"unique_states": {t: len(v) for t, v in by_tier.items()}, "rows": len(tasks),
             "skipped_inconsistent": skipped,
             "rows_by_tier": dict(Counter(t["tier"] for t in tasks))}
    return tasks, stats


def train_data(args: argparse.Namespace) -> None:
    started = time.perf_counter()
    out = args.output_dir
    rng = random.Random(f"{args.seed}|{args.name}")
    puzzles = {json.loads(l)["id"]: json.loads(l) for l in (out / "collect-loop.jsonl").open(encoding="utf-8")}
    own, own_stats = own_tasks(args.own_states, puzzles, round(args.rows * args.own_share), rng)
    with Pool(args.workers) as pool:
        own_states = pool.map(state_record, own, chunksize=64)
    path_states_all = [json.loads(l) for l in (out / "path-states.jsonl").open(encoding="utf-8")]
    path_train = [s for s in path_states_all if s["split"] == "train"][: args.rows - len(own_states)]
    path_val = [s for s in path_states_all if s["split"] == "validation"]
    # Spread the own states evenly through the file (a prefix keeps the mix).
    train_states = interleave({"own": own_states, "path": path_train}) if own_states else path_train
    with Pool(args.workers) as pool:
        built = pool.map(format_rows, train_states + path_val, chunksize=64)
    built = [b for b in built if b]
    manifest: dict[str, Any] = {"schema": "sudoku-deduction-v4-train", "name": args.name, "seed": args.seed,
                                "own_state_sources": [str(p) for p in args.own_states], "own_states": own_stats,
                                "outputs": {}}
    for fmt in FORMATS:
        rows = [b[fmt] for b in built]
        if fmt == "v4think":
            validation = [r for r in rows if r["split"] == "validation"]
            if not validation or {r["puzzle"] for r in validation} & {r["puzzle"] for r in train_states}:
                raise ValueError("Missing or contaminated E11 validation split")
            val_file = f"validation-{args.name}.v4think.jsonl"
            manifest["lr_validation"] = {
                "file": val_file, "sha256": write_jsonl(out / val_file, validation),
                "rows": len(validation), "by_rule": dict(Counter(r["target_rule"] for r in validation)),
            }
            for r in validation:
                del r["valid_deductions"]
        file = f"train-{args.name}.{fmt}.jsonl"
        train_rows = [r for r in rows if r["split"] == "train"]
        manifest["outputs"][file] = {
            "sha256": write_jsonl(out / file, rows), "rows": len(rows),
            "by_split": dict(Counter(r["split"] for r in rows)),
            "by_source": dict(Counter(r["source"] for r in train_rows)),
            "by_band": dict(Counter(r["band"] for r in train_rows)),
            "by_category": dict(Counter(r["category"] for r in train_rows)),
            "completion_characters_max": max(len(r["completion"]) for r in rows),
            "completion_characters_mean": round(sum(len(r["completion"]) for r in rows) / len(rows), 1),
        }
    manifest["seconds"] = round(time.perf_counter() - started, 1)
    (out / f"train-{args.name}-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


def main() -> None:
    args = parse_args()
    if args.command == "prepare":
        prepare(args)
    else:
        train_data(args)


if __name__ == "__main__":
    main()
