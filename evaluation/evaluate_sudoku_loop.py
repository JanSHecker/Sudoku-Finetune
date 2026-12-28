"""Stage 3 / Stage 4 loop evaluation: solve whole puzzles one deduction at a time.

The model sees the current state, returns one JSON deduction, and the
harness applies it and feeds back the next state, until the grid is full.

Modes:

* ``validator`` (Stage 3). Every deduction is checked by the independent
  validator (``validate_witness`` + ``apply_deduction``). The first attempt
  at each state is greedy. An unsound or unparseable answer is retried up to
  ``--retries`` times with sampling (``--temperature``), because a greedy
  retry on an unchanged state would repeat the same output. The puzzle fails
  when every attempt at one state fails.
* ``free`` (Stage 4). There is no soundness check. Each greedy answer is
  applied mechanically (``apply_deduction`` only rejects deductions that are
  impossible to apply: a filled cell, a digit that is not a candidate, an
  emptied cell, a peer conflict). A puzzle counts as solved only if the
  final grid equals the known solution. Unsound but lucky steps are logged
  too.
* ``lenient`` (Stage 3, conclusion-only). Like ``validator``, but a step is
  accepted when its *conclusion* is true, whatever its witness says: every
  placement matches the solution and no elimination removes the solution
  digit. Each puzzle has a unique solution, so a true conclusion is one that
  follows from the state. This measures whether the model knows the right
  answer, separately from whether it can justify it. The witness is still
  checked and logged (``sound``), so the gap to strict validation is visible.
  Default: 3 retries (4 attempts per state).

Attempt budgets (``validator`` and ``lenient``): the metrics report the
results for every budget of 1 .. retries+1 attempts per state, derived from
the one run. A run with a smaller budget would follow exactly the same path
until the first state that needs more attempts, so a puzzle counts as solved
at budget k when every state on its path was accepted within k attempts.

All modes log first-attempt soundness for every visited state, split by the
easiest family available there. That number, measured inside Stage 3 runs,
is the gate for attempting Stage 4: a 56-step solve needs about 99.9%
first-try soundness per step to finish 95% of puzzles.

Generation is batched across puzzles: each round collects one prompt per
active puzzle. Finished puzzles are appended to ``--predictions``
immediately, so ``--resume`` loses at most the puzzles in flight.

Example::

    python evaluation/evaluate_sudoku_loop.py --mode validator \
        --puzzles artifacts/datasets/deduction-v3/bench-loop.jsonl \
        --adapter artifacts/checkpoints/deduction-v3/E1-hardmix \
        --precision bf16 --batch-size 96 \
        --predictions artifacts/results/deduction-v3/E1.loop-validator.predictions.jsonl \
        --metrics artifacts/results/deduction-v3/E1.loop-validator.metrics.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch

from evaluate_sudoku_deductions import (
    MODEL_ID,
    SYSTEM_PROMPT,
    generate_batch,
    load_model,
    model_revision,
    parse_prediction,
    read_system_prompt,
    template_kwargs,
)
from deduction_format import FORMATS, deduction_prompt, evidence_errors, parse_answer
from sudoku_engine import conclusion_true, easiest_family, family, initial_values, rule_key as engine_rule_key
from validate_sudoku_deduction_dataset import apply_deduction, validate_witness

COLUMNS = ("single", "subset", "locked", "fish", "beyond")
STATE_FAMILIES = ("single", "subset", "locked", "fish", "none")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--puzzles", type=Path, required=True)
    parser.add_argument("--mode", choices=("validator", "lenient", "free"), required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--retries", type=int, help="Sampled retries per state (validator: 4, lenient: 3).")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--limit", type=int, help="Per hardest-family column.")
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--revision")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--precision", choices=("4bit", "bf16"), default="4bit")
    parser.add_argument("--system-prompt-file", type=Path)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--answer-format", choices=FORMATS, default="v3",
                        help="Prompt and answer format (see deduction_format.py).")
    parser.add_argument("--thinking", choices=("auto", "on", "off"), default="auto",
                        help="Chat-template thinking: auto is on only for v4think.")
    parser.add_argument("--vote", type=int, default=1,
                        help="Free mode only: answer by majority over this many samples per state (the greedy "
                             "answer plus vote-1 samples at --temperature; ties go to the greedy answer). "
                             "Uses no outside check, so it stays a Stage 4 measurement.")
    parser.add_argument("--record-states", action="store_true",
                        help="Log each state (board and candidates) before its step, for training on "
                             "the model's own loop states (build_deduction_v4.py train-data).")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.retries is None:
        args.retries = {"validator": 4, "lenient": 3}.get(args.mode, 0)
    if args.vote > 1 and args.mode != "free":
        parser.error("--vote is only for free mode")
    return args


def conclusion_key(text: str, args: argparse.Namespace):
    prediction = parse_prediction(text, args.model_id) if args.answer_format == "v3" else parse_answer(text, args.answer_format)[0]
    try:
        return (tuple(sorted((p["cell"], p["digit"]) for p in prediction.get("placements", []))),
                tuple(sorted((e["cell"], e["digit"]) for e in prediction.get("eliminations", []))))
    except (AttributeError, KeyError, TypeError):
        return None


def majority(texts: list[str], args: argparse.Namespace) -> tuple[str, float]:
    """The answer whose conclusion most samples share (first = greedy wins ties), and its share."""
    keys = [conclusion_key(t, args) for t in texts]
    counts = Counter(k for k in keys if k is not None)
    if not counts:
        return texts[0], 0.0
    best = max(counts.values())
    for text, key in zip(texts, keys):
        if key is not None and counts[key] == best:
            return text, best / len(texts)
    raise AssertionError


RETRY_MODES = ("validator", "lenient")


def read_puzzles(path: Path, limit: int | None) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    for row in rows:
        if row.get("schema") != "sudoku-loop-puzzle" or row.get("hardest_family") not in COLUMNS:
            raise ValueError(f"invalid loop puzzle row: {row.get('id')}")
    if limit is not None:
        kept, seen = [], Counter()
        for row in rows:
            if seen[row["hardest_family"]] < limit:
                kept.append(row)
                seen[row["hardest_family"]] += 1
        rows = kept
    return rows


def fingerprint(rows: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for row in rows:
        digest.update(f"{row['id']}|{row['puzzle']}\n".encode())
    return digest.hexdigest()


def judge(board: str, values: list[str], prediction: dict[str, Any] | None, mode: str,
          solution: str | None = None):
    """Return (sound, applied_state_or_None, reason). ``sound`` is the witness check."""
    if prediction is None:
        return False, None, "unparseable"
    if not prediction.get("placements") and not prediction.get("eliminations"):
        return False, None, "no_change"
    sound = True
    try:
        validate_witness(board, values, prediction)
    except (KeyError, TypeError, ValueError, AttributeError, IndexError):
        sound = False
    if mode == "validator" and not sound:
        return False, None, "unsound"
    try:
        next_board, next_values = apply_deduction(board, values, prediction)
    except (KeyError, TypeError, ValueError, AttributeError, IndexError):
        return sound, None, "inapplicable"
    if mode == "lenient":
        if not conclusion_true(prediction, solution):
            return sound, None, "false_conclusion"
        return sound, (next_board, next_values), "ok" if sound else "true_conclusion"
    return sound, (next_board, next_values), "ok" if sound else "unsound_applied"


def consistent_with_solution(board: str, values: list[str], solution: str) -> bool:
    return all(
        (board[c] == solution[c]) if board[c] != "0" else (solution[c] in values[c])
        for c in range(81)
    )


def new_run(row: dict[str, Any]) -> dict[str, Any]:
    puzzle = row["puzzle"]
    return {
        "row": row,
        "board": puzzle,
        "values": initial_values(puzzle),
        "attempt": 0,
        "state_family": None,
        "first_attempt_sound": None,
        "log": [],
        "status": "active",
        "first_unsound_step": None,
        "diverged_step": None,
        "generations": 0,
        "started": time.perf_counter(),
    }


def finish(run: dict[str, Any], status: str) -> dict[str, Any]:
    row = run["row"]
    board = run["board"]
    empty_start = row["puzzle"].count("0")
    filled = empty_start - board.count("0")
    correct_cells = sum(1 for c in range(81) if row["puzzle"][c] == "0" and board[c] == row["solution"][c])
    return {
        "id": row["id"],
        "hardest_family": row["hardest_family"],
        "status": status,
        "solved": status == "solved",
        "steps": len(run["log"]),
        "generations": run["generations"],
        "empty_cells_start": empty_start,
        "cells_filled": filled,
        "cells_filled_correctly": correct_cells,
        "progress": correct_cells / empty_start if empty_start else 1.0,
        "first_unsound_step": run["first_unsound_step"],
        "diverged_step": run["diverged_step"],
        "seconds": time.perf_counter() - run["started"],
        "log": run["log"],
    }


def summarize(records: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    def rate(n: int, d: int) -> float | None:
        return n / d if d else None

    by_column: dict[str, Any] = {}
    for column in COLUMNS + ("overall",):
        group = [r for r in records if column == "overall" or r["hardest_family"] == column]
        steps = [s for r in group for s in r["log"]]
        by_column[column] = {
            "puzzles": len(group),
            "solved": sum(r["solved"] for r in group),
            "solve_rate": rate(sum(r["solved"] for r in group), len(group)),
            "mean_progress": rate(sum(r["progress"] for r in group), len(group)),
            "status": dict(Counter(r["status"] for r in group)),
            "states": len(steps),
            "first_attempt_sound_rate": rate(sum(s["first_attempt_sound"] for s in steps), len(steps)),
            "mean_attempts_per_state": rate(sum(s["attempts"] for s in steps), len(steps)),
            "first_attempt_evidence_correct_rate": (
                rate(sum(s["first_attempt_evidence_correct"] for s in steps), len(steps))
                if steps and all("first_attempt_evidence_correct" in s for s in steps) else None
            ),
        }
    state_steps: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        for s in r["log"]:
            state_steps[s["state_family"]].append(s)
    by_state = {
        fam: {
            "states": len(state_steps[fam]),
            "first_attempt_sound_rate": rate(sum(s["first_attempt_sound"] for s in state_steps[fam]), len(state_steps[fam])),
            "eventually_sound_rate": rate(sum(s["sound"] for s in state_steps[fam]), len(state_steps[fam])),
            "model_family": dict(Counter(s["model_family"] for s in state_steps[fam])),
        }
        for fam in STATE_FAMILIES if state_steps[fam]
    }
    all_steps = [s for r in records for s in r["log"]]
    budgets = attempt_budgets(records) if mode in RETRY_MODES else None
    p = rate(sum(s["first_attempt_sound"] for s in all_steps), len(all_steps))
    return {
        "by_hardest_family": by_column,
        "by_state_family": by_state,
        **({"attempt_budgets": budgets} if budgets else {}),
        "stage4_projection": {
            "first_attempt_sound_rate": p,
            "projected_56_step_solve_rate": p**56 if p is not None else None,
            "note": "Independence assumption; the free-mode run is the real measurement.",
        },
    }


def accepted(entry: dict[str, Any]) -> bool:
    # Older validator logs have no "accepted" field; there a logged step was
    # accepted exactly when it was sound.
    return entry.get("accepted", entry["sound"])


def attempt_budgets(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Results for every attempt budget k, derived from one run (see module docstring)."""
    max_attempts = max((s["attempts"] for r in records for s in r["log"]), default=1)
    out: dict[str, Any] = {}
    for k in range(1, max_attempts + 1):
        by_column = {}
        for column in COLUMNS + ("overall",):
            group = [r for r in records if column == "overall" or r["hardest_family"] == column]
            solved = 0
            progress: list[float] = []
            for r in group:
                within = True
                placed = 0
                for s in r["log"]:
                    if not accepted(s) or s["attempts"] > k:
                        within = False
                        break
                    placed += s.get("cells_placed", 0)
                solved += bool(r["solved"] and within)
                if all("cells_placed" in s for s in r["log"]):
                    progress.append(placed / r["empty_cells_start"] if r["empty_cells_start"] else 1.0)
            steps = [s for r in group for s in r["log"]]
            by_column[column] = {
                "puzzles": len(group),
                "solved": solved,
                "solve_rate": solved / len(group) if group else None,
                "mean_progress": sum(progress) / len(progress) if progress and len(progress) == len(group) else None,
                # Over the states visited by the full-budget run.
                "states_accepted_within_k": sum(accepted(s) and s["attempts"] <= k for s in steps),
                "states": len(steps),
            }
        out[str(k)] = by_column
    return out


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rows = read_puzzles(args.puzzles, args.limit)
    dataset_hash = fingerprint(rows)
    system_prompt = read_system_prompt(args.system_prompt_file)
    if args.predictions.exists() and not (args.resume or args.overwrite):
        raise SystemExit("prediction file exists; use --resume or --overwrite")
    if args.overwrite and args.predictions.exists():
        args.predictions.unlink()
    done: dict[str, dict[str, Any]] = {}
    if args.resume and args.predictions.exists():
        for line in args.predictions.open(encoding="utf-8"):
            if line.strip():
                record = json.loads(line)
                if record.get("dataset_sha256") != dataset_hash:
                    raise SystemExit("prediction file belongs to a different puzzle set")
                done[record["id"]] = record

    revision = model_revision(args.model_id, args.revision)
    started = time.perf_counter()
    pending = [row for row in rows if row["id"] not in done]
    if pending:
        model, tokenizer = load_model(args.model_id, revision, args.local_files_only, args.adapter, args.precision)
        if model is not None and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        runs = [new_run(row) for row in pending]
        args.predictions.parent.mkdir(parents=True, exist_ok=True)
        with args.predictions.open("a", encoding="utf-8") as stream:
            round_index = 0
            while any(run["status"] == "active" for run in runs):
                active = [run for run in runs if run["status"] == "active"]
                for run in active:
                    if run["state_family"] is None:
                        run["state_family"] = easiest_family(run["board"], run["values"]) or "none"
                # Greedy for first attempts, sampled for retries.
                greedy = [run for run in active if run["attempt"] == 0]
                sampled = [run for run in active if run["attempt"] > 0]
                for group, temperature in ((greedy, 0.0), (sampled, args.temperature)):
                    for start in range(0, len(group), args.batch_size):
                        batch = group[start : start + args.batch_size]
                        prompts = [deduction_prompt(run["board"], run["values"], args.answer_format) for run in batch]
                        template = template_kwargs(args.model_id, args.answer_format, args.thinking)
                        outputs = generate_batch(model, tokenizer, prompts, args.max_new_tokens,
                                                 system_prompt, args.model_id, temperature, template=template)
                        if args.vote > 1:
                            extra = generate_batch(model, tokenizer, [p for p in prompts for _ in range(args.vote - 1)],
                                                   args.max_new_tokens, system_prompt, args.model_id,
                                                   args.temperature, template=template)
                            voted = []
                            for i, text in enumerate(outputs):
                                choice, share = majority([text] + extra[i * (args.vote - 1):(i + 1) * (args.vote - 1)], args)
                                batch[i]["vote_share"] = share
                                voted.append(choice)
                            outputs = voted
                        for run, text in zip(batch, outputs):
                            step(run, text, args)
                for run in active:
                    if run["status"] != "active":
                        record = finish(run, run["status"]) | {"dataset_sha256": dataset_hash, "mode": args.mode}
                        stream.write(json.dumps(record, sort_keys=True) + "\n")
                        done[record["id"]] = record
                stream.flush()
                round_index += 1
                if round_index % 5 == 0:
                    live = sum(run["status"] == "active" for run in runs)
                    print(f"round {round_index}: {len(runs) - live}/{len(runs)} puzzles finished", flush=True)

    records = [done[row["id"]] for row in rows]
    metrics = {
        "schema": "sudoku-loop-metrics-v1",
        "mode": args.mode,
        "stage": {"validator": "3", "lenient": "3-lenient", "free": "4"}[args.mode],
        "puzzles_file": str(args.puzzles),
        "dataset_sha256": dataset_hash,
        "model_id": args.model_id,
        "model_revision": revision,
        "adapter": str(args.adapter) if args.adapter else None,
        "precision": args.precision,
        "system_prompt": system_prompt,
        "generation": {
            "first_attempt": "greedy",
            "retries": args.retries if args.mode in RETRY_MODES else 0,
            "retry_temperature": args.temperature if args.mode in RETRY_MODES else None,
            "max_new_tokens": args.max_new_tokens,
            "max_steps": args.max_steps,
            "vote": args.vote,
            "answer_format": args.answer_format,
            "chat_template": template_kwargs(args.model_id, args.answer_format, args.thinking),
        },
        "elapsed_seconds": time.perf_counter() - started,
        "peak_memory_allocated_mib": torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None,
        **summarize(records, args.mode),
    }
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    args.metrics.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: metrics[k] for k in ("by_hardest_family", "stage4_projection")}, indent=2))


def step(run: dict[str, Any], text: str, args: argparse.Namespace) -> None:
    run["generations"] += 1
    raw_object = None
    if args.answer_format == "v3":
        prediction = parse_prediction(text, args.model_id)
    else:
        prediction, raw_object = parse_answer(text, args.answer_format)
    evidence_ok = None
    if args.answer_format != "v3":
        evidence_ok = isinstance(raw_object, dict) and not evidence_errors(raw_object, run["board"], run["values"])
    state_before = (run["board"], run["values"])
    sound, applied, reason = judge(run["board"], run["values"], prediction, args.mode, run["row"]["solution"])
    if run["attempt"] == 0:
        run["first_attempt_sound"] = sound
        run["first_attempt_evidence"] = evidence_ok
        run["attempt_reasons"] = []
    run["attempt_reasons"].append(reason)
    model_family = None
    if isinstance(prediction, dict):
        try:
            model_family = family(prediction["technique"]["kind"])
        except (KeyError, TypeError, ValueError):
            model_family = "invalid"

    if applied is None and args.mode in RETRY_MODES and run["attempt"] < args.retries:
        run["attempt"] += 1
        return

    entry = {
        "state_family": run["state_family"],
        "first_attempt_sound": run["first_attempt_sound"],
        "attempts": run["attempt"] + 1,
        "sound": sound,
        "accepted": applied is not None,
        "attempt_reasons": run["attempt_reasons"],
        "cells_placed": len(prediction.get("placements", [])) if applied is not None else 0,
        "reason": reason,
        "model_family": model_family,
        "rule": engine_rule_key(prediction) if sound else None,
    }
    if "vote_share" in run:
        entry["vote_share"] = run.pop("vote_share")
    if evidence_ok is not None:
        entry["first_attempt_evidence_correct"] = run["first_attempt_evidence"]
        entry["evidence_correct"] = evidence_ok
    if args.record_states:
        entry["state"] = {"board": state_before[0], "values": list(state_before[1])}
    run["log"].append(entry)
    if not sound and run["first_unsound_step"] is None:
        run["first_unsound_step"] = len(run["log"]) - 1
    if applied is None:
        run["status"] = "stuck" if args.mode in RETRY_MODES else "inapplicable"
        return
    run["board"], run["values"] = applied
    run["attempt"] = 0
    run["state_family"] = None
    solution = run["row"]["solution"]
    if run["diverged_step"] is None and not consistent_with_solution(run["board"], run["values"], solution):
        run["diverged_step"] = len(run["log"]) - 1
    if "0" not in run["board"]:
        run["status"] = "solved" if run["board"] == solution else "wrong_solution"
        if args.mode in RETRY_MODES:
            assert run["status"] == "solved", "validated steps produced a wrong grid"
    elif len(run["log"]) >= args.max_steps:
        run["status"] = "max_steps"


if __name__ == "__main__":
    main()
