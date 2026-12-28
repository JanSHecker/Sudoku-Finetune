"""CPU test of the loop harness: an oracle replaces the model.

The oracle parses the rendered prompt back into a state, so this also proves
that the prompt carries the full state. Run::

    python evaluation/test_sudoku_loop.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import evaluate_sudoku_loop as loop  # noqa: E402
from sudoku_engine import canonical, easiest_deduction, enumerate_deductions, solve_path  # noqa: E402
from deduction_format import choose_target, completion  # noqa: E402
import build_deduction_v4 as v4  # noqa: E402

def parse_prompt(prompt: str) -> tuple[str, list[str]]:
    board, values = [], []
    for line in prompt.splitlines():
        if not line.startswith("r") or ":" not in line[:4]:
            continue
        for token in line.split(":", 1)[1].replace("|", " ").split():
            if token.startswith("["):
                board.append("0")
                values.append(token[1:-1])
            else:
                board.append(token)
                values.append(token)
    assert len(board) == 81, len(board)
    return "".join(board), values


def oracle(model, tokenizer, prompts, max_new_tokens, system_prompt, model_id, temperature=0.0, **_):
    out = []
    for prompt in prompts:
        board, values = parse_prompt(prompt)
        deduction = easiest_deduction(board, values)
        out.append(canonical(deduction) if deduction else "{}")
    return out


def oracle_v4(corrupt_scan: bool = False):
    """Answers in the v4 format; optionally with a miscopied scan (sound, bad evidence)."""
    import random

    def generate(model, tokenizer, prompts, max_new_tokens, system_prompt, model_id, temperature=0.0, **_):
        assert all(p.startswith("Identify one sound Sudoku deduction from the state below, preferring") for p in prompts)
        out = []
        for prompt in prompts:
            board, values = parse_prompt(prompt)
            deductions = enumerate_deductions(board, values)
            if not deductions:
                out.append("{}")
                continue
            target = choose_target(deductions, board, values, "v4", random.Random(0))
            obj = json.loads(completion(target, board, values, "v4"))
            if corrupt_scan and "scan" in obj:
                cell, cands = obj["scan"][0].split(":")
                extra = next(d for d in "123456789" if d not in cands)
                obj["scan"][0] = f"{cell}:{''.join(sorted(cands + extra))}"
            out.append(json.dumps(obj))
        return out

    return generate


def lucky_guesser(solutions):
    """Places a correct digit with a bogus witness: unsound but applicable."""

    def generate(model, tokenizer, prompts, max_new_tokens, system_prompt, model_id, temperature=0.0, **_):
        out = []
        for prompt in prompts:
            board, _ = parse_prompt(prompt)
            solution = next(s for s in solutions if all(b in ("0", s[i]) for i, b in enumerate(board)))
            cell = board.index("0")
            out.append(json.dumps({
                "technique": {"kind": "naked_single"},
                "witness": {"cell": cell},
                "placements": [{"cell": cell, "digit": int(solution[cell])}],
                "eliminations": [],
            }))
        return out

    return generate


def wrong_then_right(solutions):
    """Greedy first attempt places a wrong candidate; sampled retries guess right.

    Every step is applicable, so lenient mode must reject exactly the greedy
    attempts: nothing is solved within 1 attempt, everything within 2.
    """
    right = lucky_guesser(solutions)

    def generate(model, tokenizer, prompts, max_new_tokens, system_prompt, model_id, temperature=0.0, **_):
        if temperature > 0:
            return right(model, tokenizer, prompts, max_new_tokens, system_prompt, model_id, temperature)
        out = []
        for prompt in prompts:
            board, values = parse_prompt(prompt)
            solution = next(s for s in solutions if all(b in ("0", s[i]) for i, b in enumerate(board)))
            cell = next((c for c in range(81) if board[c] == "0" and len(values[c]) > 1), None)
            if cell is None:
                # Only single-candidate cells left: no wrong placement is
                # applicable, so remove the solution digit instead (rejected too).
                cell = board.index("0")
                placements, eliminations = [], [{"cell": cell, "digit": int(solution[cell])}]
            else:
                wrong = next(d for d in values[cell] if d != solution[cell])
                placements, eliminations = [{"cell": cell, "digit": int(wrong)}], []
            out.append(json.dumps({
                "technique": {"kind": "naked_single"},
                "witness": {"cell": cell},
                "placements": placements,
                "eliminations": eliminations,
            }))
        return out

    return generate


def build_puzzles(rows_path: Path) -> list[dict]:
    import random

    rng = random.Random(5)
    puzzles = []
    pool = Path(__file__).resolve().parents[1] / "artifacts/datasets/validation/sudoku-eval-v1/eval-v1.tsv"
    lines = pool.read_text(encoding="utf-8").splitlines()
    rng.shuffle(lines)
    for line in lines[:40]:
        puzzle, solution = line.split("\t")[:2]
        path = solve_path(puzzle)
        puzzles.append({
            "schema": "sudoku-loop-puzzle", "schema_version": 1, "id": "t-" + puzzle[:20],
            "puzzle": puzzle, "solution": solution, "hardest_family": path["hardest_family"],
        })
    rows_path.write_text("".join(json.dumps(p) + "\n" for p in puzzles), encoding="utf-8")
    return puzzles


def run(mode: str, generator, rows_path: Path, out_dir: Path, retries: int = 2, extra: list[str] = ()) -> dict:
    loop.load_model = lambda *a, **k: (None, None)
    loop.generate_batch = generator
    sys.argv = [
        "x", "--puzzles", str(rows_path), "--mode", mode, "--retries", str(retries),
        "--predictions", str(out_dir / f"{mode}.jsonl"), "--metrics", str(out_dir / f"{mode}.json"),
        "--overwrite", "--batch-size", "7", *extra,
    ]
    loop.main()
    return json.loads((out_dir / f"{mode}.json").read_text(encoding="utf-8"))


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        rows_path = tmp / "loop.jsonl"
        puzzles = build_puzzles(rows_path)
        engine_solvable = sum(p["hardest_family"] != "beyond" for p in puzzles)

        metrics = run("validator", oracle, rows_path, tmp)
        overall = metrics["by_hardest_family"]["overall"]
        assert overall["solved"] == engine_solvable, (overall, engine_solvable)
        assert metrics["by_hardest_family"]["beyond"]["solved"] == 0
        assert metrics["by_hardest_family"]["beyond"]["status"].get("stuck", 0) == \
            metrics["by_hardest_family"]["beyond"]["puzzles"]
        # Every oracle step is sound on the first try, except the final
        # stuck state of beyond puzzles.
        assert metrics["by_state_family"].get("none", {"first_attempt_sound_rate": 0})["first_attempt_sound_rate"] == 0
        for fam in ("single", "subset", "locked", "fish"):
            if fam in metrics["by_state_family"]:
                assert metrics["by_state_family"][fam]["first_attempt_sound_rate"] == 1.0

        free = run("free", lucky_guesser([p["solution"] for p in puzzles]), rows_path, tmp)
        assert free["by_hardest_family"]["overall"]["solved"] == len(puzzles), free["by_hardest_family"]["overall"]
        # Some guesses are genuine naked singles, but not all: unsound steps are
        # applied in free mode and logged.
        assert free["stage4_projection"]["first_attempt_sound_rate"] < 1.0

        strict = run("validator", lucky_guesser([p["solution"] for p in puzzles]), rows_path, tmp)
        assert strict["by_hardest_family"]["overall"]["solved"] == 0

        # Attempt budgets: the oracle needs only first attempts.
        budgets = metrics["attempt_budgets"]
        assert set(budgets) == {"1"} or all(budgets[k]["overall"]["solved"] == engine_solvable for k in budgets), budgets
        assert budgets["1"]["overall"]["solved"] == engine_solvable
        assert budgets["1"]["single"]["mean_progress"] is not None

        solutions = [p["solution"] for p in puzzles]
        # Lenient accepts a true conclusion with a bogus witness ...
        lenient = run("lenient", lucky_guesser(solutions), rows_path, tmp, retries=3)
        assert lenient["by_hardest_family"]["overall"]["solved"] == len(puzzles), lenient["by_hardest_family"]["overall"]
        assert lenient["stage4_projection"]["first_attempt_sound_rate"] < 1.0
        assert lenient["generation"]["retries"] == 3
        assert lenient["attempt_budgets"]["1"]["overall"]["solved"] == len(puzzles)
        assert lenient["attempt_budgets"]["1"]["overall"]["mean_progress"] == 1.0

        # ... and rejects a false one; each budget is counted on its own.
        mixed = run("lenient", wrong_then_right(solutions), rows_path, tmp, retries=3)
        b = mixed["attempt_budgets"]
        assert sorted(b) == ["1", "2"], sorted(b)
        assert b["1"]["overall"]["solved"] == 0, b["1"]["overall"]
        assert b["1"]["overall"]["states_accepted_within_k"] == 0
        assert b["2"]["overall"]["solved"] == len(puzzles), b["2"]["overall"]
        assert b["1"]["overall"]["mean_progress"] == 0.0 and b["2"]["overall"]["mean_progress"] == 1.0
        assert mixed["by_hardest_family"]["overall"]["solved"] == len(puzzles)
        pred = json.loads((tmp / "lenient.jsonl").read_text(encoding="utf-8").splitlines()[0])
        assert pred["log"][0]["attempt_reasons"] == ["false_conclusion", "true_conclusion"], pred["log"][0]

        # Only false conclusions: every puzzle is stuck after 4 attempts.
        wrong = wrong_then_right(solutions)
        never = run("lenient", lambda *a, **k: wrong(*a[:6], 0.0), rows_path, tmp, retries=3)
        assert never["by_hardest_family"]["overall"]["solved"] == 0
        assert never["by_hardest_family"]["overall"]["status"] == {"stuck": len(puzzles)}
        assert never["by_hardest_family"]["overall"]["mean_attempts_per_state"] == 4

        # v4 format: same solves as the v3 oracle, evidence all correct.
        v4m = run("validator", oracle_v4(), rows_path, tmp, extra=["--answer-format", "v4", "--record-states"])
        o = v4m["by_hardest_family"]["overall"]
        assert o["solved"] == engine_solvable, o
        # Only the final stuck states of beyond puzzles (oracle answers "{}") lack evidence.
        assert o["first_attempt_evidence_correct_rate"] == o["first_attempt_sound_rate"], o
        assert v4m["generation"]["answer_format"] == "v4"
        # Majority vote (free mode): greedy is a lucky guess, samples follow the oracle;
        # with 5 votes the oracle's conclusion wins wherever the two differ.
        def split_gen(model, tokenizer, prompts, max_new_tokens, system_prompt, model_id, temperature=0.0, **_):
            source = lucky_guesser(solutions) if temperature == 0 else oracle
            return source(model, tokenizer, prompts, max_new_tokens, system_prompt, model_id, temperature)
        voted = run("free", split_gen, rows_path, tmp, extra=["--vote", "5"])
        assert voted["generation"]["vote"] == 5
        assert voted["stage4_projection"]["first_attempt_sound_rate"] > free["stage4_projection"]["first_attempt_sound_rate"]
        line = json.loads((tmp / "free.jsonl").read_text(encoding="utf-8").splitlines()[0])
        assert all("vote_share" in e for e in line["log"])

        # Own-state collection: recorded states become engine-labelled training rows.
        by_id = {p["id"]: p for p in puzzles}
        tasks, stats = v4.own_tasks([tmp / "validator.jsonl"], by_id, 10_000, __import__("random").Random(3))
        assert stats["unique_states"].get("stuck", 0) == len(puzzles) - engine_solvable, stats
        assert stats["rows_by_tier"].get("stuck", 0) == 3 * stats["unique_states"].get("stuck", 0)
        built = [v4.format_rows(v4.state_record(t)) for t in tasks[:200]]
        rows = [b for b in built if b]
        assert rows and all(set(b) == {"v3", "v4", "v4think"} for b in rows)
        # A miscopied scan does not change soundness, only the evidence score.
        bad = run("validator", oracle_v4(corrupt_scan=True), rows_path, tmp, extra=["--answer-format", "v4"])
        assert bad["by_hardest_family"]["overall"]["solved"] == engine_solvable
        assert bad["by_hardest_family"]["overall"]["first_attempt_evidence_correct_rate"] < 0.5

        print("ok", {"puzzles": len(puzzles), "engine_solvable": engine_solvable, "own_states": stats})


if __name__ == "__main__":
    main()
