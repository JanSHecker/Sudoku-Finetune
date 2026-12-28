"""Build the deduction-v5 training set and the Stage 2b benchmark (CPU only).

v5 continues E11 (LFM3, ``v4think`` format). Compared with v4 it (see
``experiments/IDEAS.md``, D7 and D8, and the v5 ``HANDOFF.md``):

* adds finned fish, wings and chains (no uniqueness, ALS or contradiction),
  about 12% of the rows;
* moves rows to boards with 40 or more empty cells, where E11 gets stuck;
* uses only puzzles that no earlier dataset contains.

Steps, in order:

``grade-advanced``
    Solves puzzles that stall with the basic techniques ("beyond" in
    ``grade_puzzles.py``) with the v5 techniques. Stores the states from the
    first advanced step on, with the training target of the advanced ones.
``prepare``
    Selects states by phase band x family and writes ``path-states.jsonl``,
    ``validation-path-states.jsonl``, the Stage 2b benchmark
    (``bench-isolated-2b.v4think.jsonl``) and ``collect-loop.jsonl``
    (training puzzles for E11's own-state collection run).
``train-data``
    Writes ``train-<name>.v4think.jsonl`` and its validation file. Without
    ``--own-states`` every row is an engine-path state. With E11's collection
    logs, up to a quarter of the rows become E11's own states; the path states
    fill the rest, so the overall mix stays the same.
``verify``
    Re-checks every written row with the independent validator, and the
    puzzles against benchmarks and earlier datasets.

Example::

    python evaluation/build_deduction_v5.py grade-advanced --graded pool.graded.jsonl --output advanced.jsonl
    python evaluation/build_deduction_v5.py prepare --graded pool.graded.jsonl --advanced advanced.jsonl
    python evaluation/build_deduction_v5.py train-data
    python evaluation/build_deduction_v5.py verify
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Iterable

from build_deduction_v3 import LETTER_FAMILY, pick_spread, split_of, state_at, transform_solution, write_jsonl
from build_deduction_v4 import BANDS, band_of, interleave
from deduction_format import (
    choose_target,
    completion,
    deduction_prompt,
    evidence_errors,
    parse_answer,
    prompt_format_name,
)
from sudoku_engine import (
    BASIC_FAMILIES,
    apply,
    candidate_lines,
    conclusion_true,
    deduction_sort_key,
    enumerate_deductions,
    family,
    initial_values,
    is_solved,
    parse_candidate_lines,
    random_symmetry,
    rule_key,
    select_techniques,
    solve_state,
    transform_state,
)
from validate_sudoku_deduction_dataset import validate_witness

FORMAT = "v4think"  # The format E11 was trained on.
FAMILIES, EXCLUDED = select_techniques("all", "uniqueness,als,contradiction")
NEW_FAMILIES = tuple(f for f in FAMILIES if f not in BASIC_FAMILIES)
# Targets with longer chains are left out (about 3% of chain steps).
MAX_CHAIN_NODES = 10

# Rows per phase band. E11's stuck strict runs: 223 at 50+ empty cells, 125 at
# 40-49, 83 below 40.
BAND_SHARES = {"50+": 0.37, "40-49": 0.35, "30-39": 0.16, "20-29": 0.07, "0-19": 0.05}
# Families inside each band. Overall: single 60, subset 13, locked 10, fish 5,
# chain 6, wing 3, finned fish 3 percent.
FAMILY_SHARES = {
    "50+": {"single": 0.575, "subset": 0.135, "locked": 0.105, "fish": 0.025,
            "finned_fish": 0.040, "wing": 0.040, "chain": 0.080},
    "40-49": {"single": 0.575, "subset": 0.135, "locked": 0.105, "fish": 0.074,
              "finned_fish": 0.028, "wing": 0.028, "chain": 0.055},
    "30-39": {"single": 0.50, "subset": 0.16, "locked": 0.12, "fish": 0.08,
              "finned_fish": 0.035, "wing": 0.035, "chain": 0.07},
    "20-29": {"single": 0.80, "subset": 0.10, "locked": 0.07, "fish": 0.03},
    "0-19": {"single": 1.0},
}
# Kinds inside a family. Rare kinds (above all xy_chain) are raised above their
# natural share; shortages go to the other kinds.
KIND_SHARES = {
    "chain": {"aic": 0.70, "x_chain": 0.20, "xy_chain": 0.10},
    "wing": {"w_wing": 0.40, "xy_wing": 0.35, "xyz_wing": 0.25},
}
BENCH_KINDS = {
    "chain": {"aic": 125, "x_chain": 75, "xy_chain": 50},
    "wing": {"w_wing": 84, "xy_wing": 83, "xyz_wing": 83},
    "finned_fish": {"finned_fish": 250},
}
COLLECT_COLUMNS = ("single", "subset", "locked", "fish", "beyond")

DATASETS = Path("artifacts/datasets")
OUTPUT = DATASETS / "deduction-v5"


# ---------------------------------------------------------------- arguments


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261228)
    sub = parser.add_subparsers(dest="command", required=True)
    grade = sub.add_parser("grade-advanced")
    grade.add_argument("--graded", type=Path, action="append", required=True, help="Basic grade_puzzles.py output.")
    grade.add_argument("--output", type=Path, required=True)
    grade.add_argument("--train", type=int, default=20000, help="Beyond puzzles from the training split.")
    grade.add_argument("--validation", type=int, default=600)
    grade.add_argument("--test", type=int, default=2500)
    prep = sub.add_parser("prepare")
    prep.add_argument("--graded", type=Path, action="append", required=True)
    prep.add_argument("--advanced", type=Path, action="append", required=True)
    prep.add_argument("--output-dir", type=Path, default=OUTPUT)
    prep.add_argument("--rows", type=int, default=96000)
    prep.add_argument("--validation-rows", type=int, default=512)
    prep.add_argument("--collect-puzzles", type=int, default=200, help="Per hardest-family column.")
    prep.add_argument("--max-augment-repeats", type=int, default=2)
    data = sub.add_parser("train-data")
    data.add_argument("--output-dir", type=Path, default=OUTPUT)
    data.add_argument("--own-states", type=Path, action="append", default=[],
                      help="E11's loop predictions on collect-loop.jsonl, written with --record-states.")
    data.add_argument("--failed-share", type=float, default=0.13, help="Rows from states E11 failed or retried.")
    data.add_argument("--first-try-share", type=float, default=0.12)
    data.add_argument("--max-copies", type=int, default=4, help="Copies of a failed state (symmetry variants).")
    data.add_argument("--name", default="v5mix-path", help="Use another name once E11's own states are included.")
    check = sub.add_parser("verify")
    check.add_argument("--output-dir", type=Path, default=OUTPUT)
    return parser.parse_args()


# ---------------------------------------------------------------- shared helpers


def read_lines(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def easiest_pool(board: str, values: list[str]) -> list[dict[str, Any]]:
    """All deductions of the easiest v5 family available in the state."""
    for fam in FAMILIES:
        found = enumerate_deductions(board, values, (fam,), EXCLUDED)
        if found:
            return found
    return []


def check_state(board: str, values: list[str], solution: str) -> None:
    for cell in range(81):
        if board[cell] != "0":
            assert board[cell] == solution[cell], "state disagrees with the solution"
        else:
            assert solution[cell] in values[cell], "state lost a solution candidate"


def state_id(*parts: Any) -> str:
    return "dv5-" + hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]


def chain_nodes(deduction: dict[str, Any]) -> int:
    return len(deduction["witness"]["chain"]["nodes"]) if "chain" in deduction["witness"] else 0


def make_state(puzzle: str, split: str, source: str, step: int | None, board: str, values: list[str],
               solution: str, symmetry: dict[str, Any] | None = None, tier: str | None = None) -> dict[str, Any] | None:
    """A labelled state, after the optional symmetry; None if its target is too long a chain."""
    if symmetry is not None:
        board, values = transform_state(board, values, symmetry)
        solution = transform_solution(solution, symmetry)
    check_state(board, values, solution)
    item_id = state_id(puzzle, source, step, symmetry, board, values)
    pool = easiest_pool(board, values)
    if not pool:
        return None
    target = choose_target(pool, board, values, FORMAT, random.Random(item_id))
    if chain_nodes(target) > MAX_CHAIN_NODES:
        return None
    return {
        "id": item_id, "puzzle": puzzle, "split": split, "source": source, "source_step": step, "tier": tier,
        "band": band_of(board.count("0")), "family": family(target["technique"]["kind"]),
        "kind": target["technique"]["kind"], "augmentation": symmetry, "board": board,
        "candidate_grid": candidate_lines(board, values), "solution": solution, "target": target,
    }


def make_row(state: dict[str, Any], purpose: str, valid: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    board, values = state["board"], parse_candidate_lines(state["candidate_grid"])
    target = state["target"]
    row = {
        "schema": "sudoku-deduction-example",
        "schema_version": 1,
        "dataset": "sudoku-deduction-v5",
        "answer_format": FORMAT,
        "id": state["id"],
        "purpose": purpose,
        "puzzle": state["puzzle"],
        "split": state["split"],
        "source": state["source"],
        "source_step": state["source_step"],
        "own_state_tier": state["tier"],
        "band": state["band"],
        "augmentation": state["augmentation"],
        "state": {"board": board, "candidate_grid": state["candidate_grid"]},
        "prompt": deduction_prompt(board, values, FORMAT),
        "prompt_format": prompt_format_name(FORMAT),
        "target_deduction": target,
        "completion": completion(target, board, values, FORMAT),
        "target_rule": rule_key(target),
        "category": state["family"],
        "empty_cells": board.count("0"),
    }
    if valid is not None:
        row["valid_deductions"] = valid
        row["valid_deduction_count"] = len(valid)
    return row


def row_with_valid(job: tuple[dict[str, Any], str]) -> dict[str, Any]:
    """Row for generation evaluation: lists every v5 deduction of the state."""
    state, purpose = job
    values = parse_candidate_lines(state["candidate_grid"])
    return make_row(state, purpose, enumerate_deductions(state["board"], values, FAMILIES, EXCLUDED))


def train_row(state: dict[str, Any]) -> dict[str, Any]:
    return make_row(state, "train")


def count_by(rows: Iterable[dict[str, Any]], key: str) -> dict[str, int]:
    return dict(Counter(row[key] for row in rows).most_common())


# ---------------------------------------------------------------- grade-advanced


def grade_one(record: dict[str, Any]) -> dict[str, Any]:
    """Solve easiest-first with the v5 techniques; keep states from the first advanced step on."""
    puzzle, solution = record["puzzle"], record["solution"]
    board, values = puzzle, initial_values(puzzle)
    rng = random.Random(puzzle)
    sequence: list[str] = []
    states: list[dict[str, Any]] = []
    singles: dict[str, dict[str, Any]] = {}
    seen_singles: Counter = Counter()
    advanced = False
    while not is_solved(board):
        pool = easiest_pool(board, values)
        if not pool:
            break
        fam = family(pool[0]["technique"]["kind"])
        advanced = advanced or fam in NEW_FAMILIES
        if advanced:
            step, band = len(sequence), band_of(board.count("0"))
            entry = {"step": step, "band": band, "family": fam, "board": board, "values": ",".join(values)}
            if fam == "single":  # One random single per band is plenty.
                seen_singles[band] += 1
                if rng.random() < 1 / seen_singles[band]:
                    singles[band] = entry
            else:
                if fam in NEW_FAMILIES:
                    item_id = state_id(puzzle, "path", step, None, board, values)
                    target = choose_target(pool, board, values, FORMAT, random.Random(item_id))
                    entry["kind"], entry["nodes"] = target["technique"]["kind"], chain_nodes(target)
                states.append(entry)
        check_state(board, values, solution)
        sequence.append(fam)
        board, values = apply(board, values, min(pool, key=deduction_sort_key))
    check_state(board, values, solution)
    return {"puzzle": puzzle, "solution": solution, "split": record["split"], "solved": is_solved(board),
            "family_steps": dict(Counter(sequence)), "states": states + list(singles.values())}


def grade_advanced(args: argparse.Namespace) -> None:
    started = time.perf_counter()
    wanted = {"train": args.train, "validation": args.validation, "test": args.test}
    chosen: list[dict[str, Any]] = []
    taken: Counter = Counter()
    for path in args.graded:
        for row in read_lines(path):
            split = split_of(row["puzzle"], row["hardest_family"])
            if row["hardest_family"] == "beyond" and taken[split] < wanted[split]:
                taken[split] += 1
                chosen.append({"puzzle": row["puzzle"], "solution": row["solution"], "split": split})
    solved = 0
    kinds: Counter = Counter()
    with Pool(args.workers) as pool, args.output.open("w", encoding="utf-8", newline="\n") as stream:
        for row in pool.imap(grade_one, chosen, chunksize=8):
            solved += row["solved"]
            kinds.update(s["kind"] for s in row["states"] if "kind" in s)
            stream.write(json.dumps(row, sort_keys=True) + "\n")
    print(json.dumps({"puzzles": dict(taken), "solved": solved, "kinds": dict(kinds.most_common()),
                      "seconds": round(time.perf_counter() - started, 1)}, indent=2))


# ---------------------------------------------------------------- prepare


def load_candidates(graded: list[Path], advanced: list[Path], reserved: set[str], seed: int):
    """Candidate states per split and (band, family), plus the puzzles they refer to.

    A candidate is (puzzle number, payload): a step to replay with the basic
    techniques, or a stored state from ``grade-advanced``.
    """
    rng = random.Random(f"{seed}|candidates")
    puzzles: list[dict[str, Any]] = []
    numbers: dict[str, int] = {}
    cells: dict[str, dict[tuple[str, str], list[tuple[int, Any]]]] = {
        s: defaultdict(list) for s in ("train", "validation", "test")}
    for path in graded:
        for row in read_lines(path):
            puzzle = row["puzzle"]
            if puzzle in numbers or puzzle in reserved:
                continue
            split = split_of(puzzle, row["hardest_family"])
            number = numbers[puzzle] = len(puzzles)
            puzzles.append({"puzzle": puzzle, "solution": row["solution"], "split": split,
                            "hardest_family": row["hardest_family"]})
            empty = puzzle.count("0")
            singles: dict[str, list[int]] = defaultdict(list)
            for step, letter in enumerate(row["family_sequence"]):
                band = band_of(empty)
                if letter == "s":
                    singles[band].append(step)
                    empty -= 1
                else:
                    cells[split][(band, LETTER_FAMILY[letter])].append((number, step))
            for band, steps in singles.items():
                cells[split][(band, "single")].append((number, rng.choice(steps)))
    for path in advanced:
        for row in read_lines(path):
            if row["puzzle"] not in numbers:
                continue
            number = numbers[row["puzzle"]]
            for state in row["states"]:
                if state.get("nodes", 0) <= MAX_CHAIN_NODES:
                    cells[row["split"]][(state["band"], state["family"])].append((number, state))
    return puzzles, cells


def pick_kinds(candidates: list[tuple[int, Any]], wanted: int, shares: dict[str, float], rng: random.Random,
               per_puzzle: int) -> list[tuple[int, Any]]:
    """``pick_spread`` with a share per technique kind; shortages go to the kinds that have more."""
    by_kind: dict[str, list[tuple[int, Any]]] = defaultdict(list)
    for item in candidates:
        by_kind[item[1]["kind"]].append(item)
    chosen: list[tuple[int, Any]] = []
    rest: list[tuple[int, Any]] = []
    for kind, share in shares.items():
        picked = pick_spread(by_kind[kind], round(wanted * share), rng, per_puzzle)
        marks = {(n, s["step"]) for n, s in picked}
        chosen += picked
        rest += [item for item in by_kind[kind] if (item[0], item[1]["step"]) not in marks]
    return (chosen + pick_spread(rest, max(0, wanted - len(chosen)), rng, per_puzzle))[:wanted]


def select_states(puzzles, cells, rows: int, rng: random.Random, max_repeats: int):
    """Tasks per (band, family) and a report of shortages."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    plan: dict[str, Any] = {}
    for band in BANDS:
        for fam, share in FAMILY_SHARES[band].items():
            wanted = round(rows * BAND_SHARES[band] * share)
            candidates = cells[(band, fam)]
            per_puzzle = 1 if fam == "single" else 2
            if fam in KIND_SHARES:
                chosen = pick_kinds(candidates, wanted, KIND_SHARES[fam], rng, per_puzzle)
            else:
                chosen = pick_spread(candidates, wanted, rng, per_puzzle)
            tasks = [{"puzzle": puzzles[n]["puzzle"], "solution": puzzles[n]["solution"], "split": puzzles[n]["split"],
                      "payload": payload, "symmetry": None, "family": fam, "band": band} for n, payload in chosen]
            unique = len(tasks)
            for _ in range(max_repeats):
                for task in tasks[:unique][: wanted - len(tasks)]:
                    tasks.append(task | {"symmetry": random_symmetry(rng)})
            groups[(band, fam)] = tasks
            plan[f"{band}/{fam}"] = {"wanted": wanted, "built": len(tasks), "unique": unique,
                                     "available": len(candidates)}
    return groups, plan


def build_state(task: dict[str, Any]) -> dict[str, Any] | None:
    payload = task["payload"]
    if isinstance(payload, dict):
        step, board, values = payload["step"], payload["board"], payload["values"].split(",")
    else:
        step = payload
        board, values, _ = state_at(task["puzzle"], step)
    state = make_state(task["puzzle"], task["split"], "path", step, board, values, task["solution"], task["symmetry"])
    if state is not None:
        assert (state["band"], state["family"]) == (task["band"], task["family"]), (task, state["family"])
    return state


def build_bench(puzzles, cells, rng: random.Random, workers: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Stage 2b: the unchanged B2 rows plus isolated states of every new family."""
    tasks = []
    plan = {}
    for fam, kinds in BENCH_KINDS.items():
        candidates = [item for band in BANDS for item in cells[(band, fam)]]
        for kind, wanted in kinds.items():
            chosen = pick_spread([c for c in candidates if c[1]["kind"] == kind], wanted, rng, per_puzzle=1)
            plan[kind] = {"wanted": wanted, "built": len(chosen)}
            tasks += [{"puzzle": puzzles[n]["puzzle"], "solution": puzzles[n]["solution"], "split": "test",
                       "payload": s, "symmetry": None, "family": fam, "band": s["band"]} for n, s in chosen]
    with Pool(workers) as pool:
        states = pool.map(build_state, tasks, chunksize=4)
        rows = pool.map(row_with_valid, [(s, "bench-isolated-2b") for s in states], chunksize=4)
    return rows, plan


def earlier_puzzles() -> set[str]:
    """Every puzzle in an earlier dataset, benchmark or pool."""
    found: set[str] = set()
    for path in sorted(DATASETS.rglob("*")):
        if "deduction-v5" in path.parts or path.name.startswith("pool-2026122801"):
            continue
        if path.name == "pool-2026121201.tsv":
            with path.open(encoding="utf-8") as stream:
                found |= {line.split("\t")[0] for line in stream}
        elif path.suffix == ".jsonl" and not path.name.startswith("pool-"):
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    puzzle = json.loads(line).get("puzzle") if line.strip() else None
                    if isinstance(puzzle, str):
                        found.add(puzzle)
    return found


def prepare(args: argparse.Namespace) -> None:
    started = time.perf_counter()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    earlier = earlier_puzzles()

    # Puzzles for E11's own-state run come first; no path state may use them.
    members: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path in args.graded:
        for row in read_lines(path):
            if row["puzzle"] not in earlier and split_of(row["puzzle"], row["hardest_family"]) == "train":
                members[row["hardest_family"]].append({"puzzle": row["puzzle"], "solution": row["solution"]})
    collect = []
    for column in COLLECT_COLUMNS:
        for p in rng.sample(members[column], min(args.collect_puzzles, len(members[column]))):
            collect.append({"schema": "sudoku-loop-puzzle", "schema_version": 1,
                            "id": "collect-v5-" + hashlib.sha256(p["puzzle"].encode()).hexdigest()[:16],
                            "puzzle": p["puzzle"], "solution": p["solution"], "hardest_family": column,
                            "split": "train", "empty_cells": p["puzzle"].count("0")})
    del members

    puzzles, cells = load_candidates(args.graded, args.advanced, earlier | {c["puzzle"] for c in collect}, args.seed)
    manifest: dict[str, Any] = {
        "schema": "sudoku-deduction-v5-prepare", "seed": args.seed, "families": list(FAMILIES),
        "excluded": sorted(EXCLUDED), "max_chain_nodes": MAX_CHAIN_NODES, "answer_format": FORMAT,
        "pools": [str(p) for p in args.graded], "advanced": [str(p) for p in args.advanced],
        "earlier_puzzles_excluded": len(earlier), "candidate_puzzles": len(puzzles),
        "band_shares": BAND_SHARES, "family_shares": FAMILY_SHARES, "kind_shares": KIND_SHARES, "outputs": {}}

    for split, rows, repeats, name in (("train", args.rows, args.max_augment_repeats, "path-states.jsonl"),
                                       ("validation", args.validation_rows, 0, "validation-path-states.jsonl")):
        groups, plan = select_states(puzzles, cells[split], rows, rng, repeats)
        with Pool(args.workers) as pool:
            states = [s for s in pool.map(build_state, interleave(groups), chunksize=32) if s is not None]
        manifest["outputs"][name] = {"sha256": write_jsonl(out / name, states), "rows": len(states), "plan": plan,
                                     "by_band": count_by(states, "band"), "by_family": count_by(states, "family"),
                                     "by_kind": count_by(states, "kind")}

    new_rows, bench_plan = build_bench(puzzles, cells["test"], rng, args.workers)
    old_rows = list(read_lines(DATASETS / "deduction-v4" / f"bench-isolated.{FORMAT}.jsonl"))
    name = f"bench-isolated-2b.{FORMAT}.jsonl"
    manifest["outputs"][name] = {
        "sha256": write_jsonl(out / name, old_rows + new_rows), "rows": len(old_rows) + len(new_rows),
        "by_category": count_by(old_rows + new_rows, "category"), "new_kinds": bench_plan,
        "note": "The first 1,000 rows are B2 unchanged; its score is the mean of the four basic categories."}
    manifest["outputs"]["collect-loop.jsonl"] = {
        "sha256": write_jsonl(out / "collect-loop.jsonl", collect), "rows": len(collect),
        "by_hardest_family": count_by(collect, "hardest_family")}
    manifest["seconds"] = round(time.perf_counter() - started, 1)
    (out / "prepare-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=1))


# ---------------------------------------------------------------- train-data


def own_candidates(paths: list[Path], puzzles: dict[str, dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """E11's loop states, de-duplicated, by how it fared (worst outcome wins)."""
    rank = {"stuck": 0, "retried": 1, "first_try": 2}
    seen: dict[tuple[str, str], dict[str, Any]] = {}
    for path in paths:
        for record in read_lines(path):
            puzzle = puzzles[record["id"]]
            for entry in record["log"]:
                if entry.get("state") is None:
                    raise ValueError(f"{path} was written without --record-states")
                tier = "stuck" if not entry["accepted"] else ("retried" if entry["attempts"] > 1 else "first_try")
                board, values = entry["state"]["board"], entry["state"]["values"]
                key = (board, ",".join(values))
                if key not in seen or rank[tier] < rank[seen[key]["tier"]]:
                    seen[key] = {"puzzle": puzzle["puzzle"], "solution": puzzle["solution"], "board": board,
                                 "values": list(values), "tier": tier, "symmetry": None}
    by_tier: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for task in seen.values():
        by_tier[task["tier"]].append(task)
    return by_tier


def build_own(task: dict[str, Any]) -> dict[str, Any] | None:
    return make_state(task["puzzle"], "train", "own", None, task["board"], task["values"], task["solution"],
                      task["symmetry"], task["tier"])


def fill_with_path(own: list[dict[str, Any]], path: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Path states for whatever the own states leave open, keeping the row total and, where possible, the mix."""
    cell = lambda s: (s["band"], s["family"])
    covered = Counter(cell(s) for s in own)
    kept, dropped = [], []
    # The file is interleaved, so dropping the first rows of a cell drops an even sample.
    for state in path:
        if covered[cell(state)] > 0:
            covered[cell(state)] -= 1
            dropped.append(state)
        else:
            kept.append(state)
    surplus = len(kept) + len(own) - len(path)  # Own states beyond a cell's target.
    return kept[: len(kept) - surplus] if surplus > 0 else kept


def train_data(args: argparse.Namespace) -> None:
    started = time.perf_counter()
    out = args.output_dir
    rng = random.Random(f"{args.seed}|{args.name}")
    path = list(read_lines(out / "path-states.jsonl"))
    own: list[dict[str, Any]] = []
    own_stats: dict[str, Any] = {}
    if args.own_states:
        by_tier = own_candidates(args.own_states, {r["id"]: r for r in read_lines(out / "collect-loop.jsonl")})
        failed = by_tier["stuck"] + by_tier["retried"]
        rng.shuffle(failed)
        failed.sort(key=lambda t: t["tier"] != "stuck")  # Stuck states get their copies first.
        wanted = round(len(path) * args.failed_share)
        tasks = [t if copy == 0 else t | {"symmetry": random_symmetry(rng)}
                 for copy in range(args.max_copies) for t in failed][:wanted]
        # First-try states follow the band shares, so easy endgames do not dominate.
        for band in BANDS:
            members = [t for t in by_tier["first_try"] if band_of(t["board"].count("0")) == band]
            count = round(len(path) * args.first_try_share * BAND_SHARES[band])
            tasks += rng.sample(members, min(count, len(members)))
        with Pool(args.workers) as pool:
            own = [s for s in pool.map(build_own, tasks, chunksize=32) if s is not None]
        own_stats = {"unique_states": {t: len(v) for t, v in by_tier.items()}, "rows_by_tier": count_by(own, "tier")}
    kept = fill_with_path(own, path)
    states = interleave({"own": own, "path": kept}) if own else kept
    validation_states = list(read_lines(out / "validation-path-states.jsonl"))
    with Pool(args.workers) as pool:
        rows = pool.map(train_row, states, chunksize=128)
        validation = pool.map(row_with_valid, [(s, "validation") for s in validation_states], chunksize=8)
    if {r["puzzle"] for r in rows} & {r["puzzle"] for r in validation}:
        raise ValueError("validation puzzles appear in training")
    plain = [{k: v for k, v in r.items() if not k.startswith("valid_deduction")} for r in validation]
    train_file, val_file = f"train-{args.name}.{FORMAT}.jsonl", f"validation-{args.name}.{FORMAT}.jsonl"
    manifest = {
        "schema": "sudoku-deduction-v5-train", "name": args.name, "seed": args.seed,
        "own_state_sources": [str(p) for p in args.own_states], "own_states": own_stats,
        "outputs": {
            train_file: {
                "sha256": write_jsonl(out / train_file, rows + plain), "rows": len(rows) + len(plain),
                "train": len(rows), "validation": len(plain), "train_puzzles": len({r["puzzle"] for r in rows}),
                "symmetry_copies": sum(r["augmentation"] is not None for r in rows),
                "by_source": count_by(rows, "source"), "by_band": count_by(rows, "band"),
                "by_category": count_by(rows, "category"), "by_rule": count_by(rows, "target_rule"),
                "singles_by_band": dict(Counter(r["band"] for r in rows if r["category"] == "single")),
                "completion_characters_max": max(len(r["completion"]) for r in rows),
                "completion_characters_mean": round(sum(len(r["completion"]) for r in rows) / len(rows), 1)},
            val_file: {"sha256": write_jsonl(out / val_file, validation), "rows": len(validation),
                       "by_category": count_by(validation, "category")}},
        "seconds": round(time.perf_counter() - started, 1)}
    (out / f"train-{args.name}-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=1))


# ---------------------------------------------------------------- verify


def verify_row(row: dict[str, Any]) -> list[str]:
    """Problems with one row; uses the validator, not the finders that built it."""
    problems = []
    board, values = row["state"]["board"], parse_candidate_lines(row["state"]["candidate_grid"])
    target = row["target_deduction"]
    parsed, answer = parse_answer(row["completion"], FORMAT)
    if parsed != target:
        problems.append("completion does not parse to the target")
    if not isinstance(answer, dict) or evidence_errors(answer, board, values):
        problems.append("evidence is wrong")
    try:
        validate_witness(board, values, target)
    except (KeyError, TypeError, ValueError, IndexError, AttributeError) as error:
        problems.append(f"validator: {error}")
    solution = solve_state(board, values)
    if solution is None or not conclusion_true(target, solution):
        problems.append("conclusion is false")
    if row["prompt"] != deduction_prompt(board, values, FORMAT):
        problems.append("prompt does not show the state")
    kind = target["technique"]["kind"]
    fam = family(kind)
    if fam not in FAMILIES or row["category"] != fam or row["target_rule"] != rule_key(target):
        problems.append("wrong technique label")
    elif any(enumerate_deductions(board, values, (easier,), EXCLUDED) for easier in FAMILIES[: FAMILIES.index(fam)]):
        problems.append("an easier technique is available")
    if chain_nodes(target) > MAX_CHAIN_NODES:
        problems.append("chain too long")
    if "band" in row and row["band"] != band_of(board.count("0")):
        problems.append("wrong band")
    return problems


def verify(args: argparse.Namespace) -> None:
    started = time.perf_counter()
    out = args.output_dir
    earlier = earlier_puzzles()
    report: dict[str, Any] = {}
    failed = False
    bench_file = out / f"bench-isolated-2b.{FORMAT}.jsonl"
    bench = {r["puzzle"] for r in read_lines(bench_file)}
    collect = {r["puzzle"] for r in read_lines(out / "collect-loop.jsonl")}
    manifests = [json.loads(p.read_text(encoding="utf-8")) for p in out.glob("*manifest.json")]
    hashes = {name: meta["sha256"] for m in manifests for name, meta in m["outputs"].items()}
    with Pool(args.workers) as pool:
        for path in sorted(out.glob(f"*.{FORMAT}.jsonl")):
            rows = list(read_lines(path))
            problems: Counter = Counter(p for found in pool.imap_unordered(verify_row, rows, chunksize=64) for p in found)
            train = [r for r in rows if r["split"] == "train"]
            puzzles = {r["puzzle"] for r in train}
            held_out = {r["puzzle"] for r in rows if r["split"] != "train"}
            states = Counter((r["state"]["board"], tuple(r["state"]["candidate_grid"])) for r in rows)
            checks = {
                "duplicate_ids": len(rows) - len({r["id"] for r in rows}),
                "duplicate_states": sum(n - 1 for n in states.values()),
                "train_puzzles_in_earlier_data": len(puzzles & earlier),
                "train_puzzles_in_stage_2b": len(puzzles & bench),
                "train_puzzles_in_validation": len(puzzles & held_out),
                "path_rows_in_collection_puzzles": sum(r["puzzle"] in collect for r in train if r["source"] == "path"),
                "sha256_differs_from_manifest": int(
                    hashlib.sha256(path.read_bytes()).hexdigest() != hashes.get(path.name)),
            }
            failed = failed or bool(problems) or any(checks.values())
            report[path.name] = {"rows": len(rows), "row_problems": dict(problems)} | checks
    report["seconds"] = round(time.perf_counter() - started, 1)
    print(json.dumps(report, indent=2))
    if failed:
        raise SystemExit("verification failed")
    print("ok")


def main() -> None:
    args = parse_args()
    {"grade-advanced": grade_advanced, "prepare": prepare, "train-data": train_data, "verify": verify}[args.command](args)


if __name__ == "__main__":
    main()
