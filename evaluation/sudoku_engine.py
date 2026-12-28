"""Technique engine: enumerate every supported Sudoku deduction for a state.

This reproduces the deduction set of the historical Rust trace engine, in the
exact JSON shape the independent validator (``validate_sudoku_deduction_dataset``)
accepts. Supported families:

* singles: naked single, hidden single (one entry per unit for hidden singles)
* subsets: naked/hidden pairs, triples, quads
* locked candidates: pointing, claiming
* basic fish: sizes 2-8, row and column orientation

Advanced families (``sudoku_advanced.py``, checked by ``validate_advanced.py``)
are opt-in: pass ``families=ALL_FAMILIES`` or a ``select_techniques(...)``
result. With all of them, including the ``contradiction`` last resort, every
puzzle with a unique solution is solvable. Defaults stay basic so earlier
datasets and benchmarks rebuild unchanged.

The engine is verified against the 21,495 trace states in
``artifacts/datasets/training/traces/trace-balance-500.jsonl`` by
``evaluation/test_sudoku_engine.py``: for every state the enumerated set must
equal the trace's ``available_deductions`` exactly.

A *state* is ``(board, values)``: ``board`` is an 81-character string with
``0`` for empty cells and ``values`` is a list of 81 strings holding the
candidate digits of each empty cell (or the placed digit of a filled cell).
"""

from __future__ import annotations

import json
from itertools import combinations
from typing import Any, Iterable

ROWS = [[row * 9 + column for column in range(9)] for row in range(9)]
COLUMNS = [[row * 9 + column for row in range(9)] for column in range(9)]
BOXES = [
    [(box // 3 * 3 + r) * 9 + box % 3 * 3 + c for r in range(3) for c in range(3)]
    for box in range(9)
]
UNITS: list[tuple[str, int, list[int]]] = (
    [("row", i, cells) for i, cells in enumerate(ROWS)]
    + [("column", i, cells) for i, cells in enumerate(COLUMNS)]
    + [("box", i, cells) for i, cells in enumerate(BOXES)]
)
PEERS = [
    sorted(
        (set(ROWS[c // 9]) | set(COLUMNS[c % 9]) | set(BOXES[(c // 27) * 3 + (c % 9) // 3])) - {c}
    )
    for c in range(81)
]
DIGITS = "123456789"

FAMILY_ORDER = {
    "single": 0, "subset": 1, "locked": 2, "fish": 3,
    # Advanced families (sudoku_advanced.py), easiest first.
    "finned_fish": 4, "wing": 5, "uniqueness": 6, "chain": 7, "als": 8, "contradiction": 9,
}
# The basic families stay the default everywhere, so earlier datasets and
# benchmarks rebuild unchanged. Pass ALL_FAMILIES (or a selection) to opt in.
FAMILIES = ("single", "subset", "locked", "fish")
BASIC_FAMILIES = FAMILIES
ADVANCED_FAMILIES = ("finned_fish", "wing", "uniqueness", "chain", "als", "contradiction")
ALL_FAMILIES = FAMILIES + ADVANCED_FAMILIES
KIND_FAMILY = {
    "finned_fish": "finned_fish", "xy_wing": "wing", "xyz_wing": "wing", "w_wing": "wing",
    "unique_rectangle": "uniqueness", "bug_plus_one": "uniqueness",
    "x_chain": "chain", "xy_chain": "chain", "aic": "chain", "als_xz": "als", "contradiction": "contradiction",
}
TECHNIQUE_GROUPS = {"basic": BASIC_FAMILIES, "advanced": ADVANCED_FAMILIES, "all": ALL_FAMILIES}


def box_of(cell: int) -> int:
    return (cell // 27) * 3 + (cell % 9) // 3


def family(kind: str) -> str:
    """Map a technique kind (or rule key such as ``fish_3_row``) to its family."""
    for prefix, fam in KIND_FAMILY.items():
        if kind == prefix or kind.startswith(prefix + "_") and prefix in ("finned_fish", "unique_rectangle"):
            return fam
    if kind.endswith("single"):
        return "single"
    if kind.startswith(("naked_", "hidden_")):
        return "subset"
    if kind in ("pointing", "claiming"):
        return "locked"
    if kind.startswith("fish"):
        return "fish"
    raise ValueError(f"unknown technique kind: {kind}")


def rule_key(deduction: dict[str, Any]) -> str:
    technique = deduction["technique"]
    if technique["kind"] in ("fish", "finned_fish"):
        return f"{technique['kind']}_{technique['size']}_{technique['orientation']}"
    if technique["kind"] == "unique_rectangle":
        return f"unique_rectangle_{technique['type']}"
    return technique["kind"]


def canonical(deduction: dict[str, Any]) -> str:
    return json.dumps(deduction, sort_keys=True, separators=(",", ":"))


# ---------------------------------------------------------------- state helpers


def initial_values(board: str) -> list[str]:
    """Candidates implied by the placed digits alone (no further eliminations)."""
    result: list[str] = []
    for cell, value in enumerate(board):
        if value != "0":
            result.append(value)
            continue
        used = {board[p] for p in PEERS[cell] if board[p] != "0"}
        result.append("".join(d for d in DIGITS if d not in used))
    return result


def parse_candidate_lines(lines: list[str]) -> list[str]:
    return [
        token[1:-1] if token.startswith("[") and token.endswith("]") else token
        for line in lines
        for token in line.split()
    ]


def candidate_lines(board: str, values: list[str]) -> list[str]:
    rendered = [value if board[i] != "0" else f"[{value}]" for i, value in enumerate(values)]
    return [" ".join(rendered[row * 9 : row * 9 + 9]) for row in range(9)]


def apply(board: str, values: list[str], deduction: dict[str, Any]) -> tuple[str, list[str]]:
    """Apply placements and eliminations, propagating placed digits to peers.

    Matches ``build_sudoku_deduction_dataset.apply_deduction`` (which the
    validator uses) but without its validation, for speed inside the engine.
    """
    cells = list(board)
    vals = list(values)
    for item in deduction.get("eliminations", []):
        cell, digit = item["cell"], str(item["digit"])
        vals[cell] = vals[cell].replace(digit, "")
    for item in deduction.get("placements", []):
        cell, digit = item["cell"], str(item["digit"])
        cells[cell] = digit
        vals[cell] = digit
        for peer in PEERS[cell]:
            if cells[peer] == "0":
                vals[peer] = vals[peer].replace(digit, "")
    return "".join(cells), vals


def solve_state(board: str, values: list[str]) -> str | None:
    """Backtracking solution of a state (board plus candidates); None if unsolvable.

    Used to check whether a conclusion is true. Puzzles have a unique solution,
    so a true conclusion is one that follows from the state.
    """
    cells = list(board)
    options = [set(values[i]) if cells[i] == "0" else set() for i in range(81)]

    def search() -> bool:
        best, best_digits = None, None
        for i in range(81):
            if cells[i] != "0":
                continue
            digits = options[i] - {cells[p] for p in PEERS[i]}
            if best is None or len(digits) < len(best_digits):
                best, best_digits = i, digits
                if len(digits) <= 1:
                    break
        if best is None:
            return True
        for digit in sorted(best_digits):
            cells[best] = digit
            if search():
                return True
        cells[best] = "0"
        return False

    return "".join(cells) if search() else None


def conclusion_true(deduction: dict[str, Any], solution: str) -> bool:
    """Every placement matches the solution and no elimination removes the solution digit."""
    try:
        if not deduction.get("placements") and not deduction.get("eliminations"):
            return False
        return all(solution[p["cell"]] == str(p["digit"]) for p in deduction.get("placements", [])) and all(
            solution[e["cell"]] != str(e["digit"]) for e in deduction.get("eliminations", []))
    except (KeyError, TypeError, IndexError, AttributeError):
        return False


def is_solved(board: str) -> bool:
    return "0" not in board


def is_consistent(board: str, values: list[str]) -> bool:
    """No empty cell without candidates and no unit missing a digit entirely."""
    for cell in range(81):
        if board[cell] == "0" and not values[cell]:
            return False
    for _, _, unit in UNITS:
        placed = [board[c] for c in unit if board[c] != "0"]
        if len(placed) != len(set(placed)):
            return False
        present = set(placed)
        for c in unit:
            if board[c] == "0":
                present.update(values[c])
        if present != set(DIGITS):
            return False
    return True


# ---------------------------------------------------------------- enumeration


def _unit_dict(kind: str, index: int) -> dict[str, int]:
    return {kind: index}


def _singles(board: str, values: list[str]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for cell in range(81):
        if board[cell] == "0" and len(values[cell]) == 1:
            digit = int(values[cell])
            out.append(
                {
                    "technique": {"kind": "naked_single"},
                    "placements": [{"cell": cell, "digit": digit}],
                    "eliminations": [],
                    "witness": {"unit": {"unit": {"row": cell // 9}, "cells": [cell], "digits": [digit]}},
                }
            )
    for kind, index, unit in UNITS:
        for d in DIGITS:
            if any(board[c] == d for c in unit):
                continue
            spots = [c for c in unit if board[c] == "0" and d in values[c]]
            if len(spots) == 1:
                out.append(
                    {
                        "technique": {"kind": "hidden_single"},
                        "placements": [{"cell": spots[0], "digit": int(d)}],
                        "eliminations": [],
                        "witness": {
                            "unit": {"unit": _unit_dict(kind, index), "cells": spots, "digits": [int(d)]}
                        },
                    }
                )
    return out


SUBSET_NAMES = {2: "pair", 3: "triple", 4: "quad"}


def _subsets(board: str, values: list[str]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for kind, index, unit in UNITS:
        empty = [c for c in unit if board[c] == "0"]
        open_digits = [d for d in DIGITS if not any(board[c] == d for c in unit)]
        for size in (2, 3, 4):
            # naked: `size` cells whose candidate union has exactly `size` digits
            for cells in combinations(empty, size):
                union = set().union(*(values[c] for c in cells))
                if len(union) != size:
                    continue
                elim = sorted(
                    (c, int(d))
                    for c in empty
                    if c not in cells
                    for d in values[c]
                    if d in union
                )
                if not elim:
                    continue
                out.append(
                    {
                        "technique": {"kind": f"naked_{SUBSET_NAMES[size]}"},
                        "placements": [],
                        "eliminations": [{"cell": c, "digit": d} for c, d in elim],
                        "witness": {
                            "unit": {
                                "unit": _unit_dict(kind, index),
                                "cells": list(cells),
                                "digits": sorted(int(d) for d in union),
                            }
                        },
                    }
                )
            # hidden: `size` digits confined to exactly `size` cells
            for digits in combinations(open_digits, size):
                cells = [c for c in empty if any(d in values[c] for d in digits)]
                if len(cells) != size:
                    continue
                if any(not any(d in values[c] for c in cells) for d in digits):
                    continue
                elim = sorted(
                    (c, int(x)) for c in cells for x in values[c] if x not in digits
                )
                if not elim:
                    continue
                out.append(
                    {
                        "technique": {"kind": f"hidden_{SUBSET_NAMES[size]}"},
                        "placements": [],
                        "eliminations": [{"cell": c, "digit": d} for c, d in elim],
                        "witness": {
                            "unit": {
                                "unit": _unit_dict(kind, index),
                                "cells": cells,
                                "digits": [int(d) for d in digits],
                            }
                        },
                    }
                )
    return out


def _locked(board: str, values: list[str]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for d in DIGITS:
        # pointing: digit within a box confined to one row/column
        for box in range(9):
            spots = [c for c in BOXES[box] if board[c] == "0" and d in values[c]]
            if len(spots) < 2:
                continue
            for line_kind, line_of, lines in (("row", lambda c: c // 9, ROWS), ("column", lambda c: c % 9, COLUMNS)):
                if len({line_of(c) for c in spots}) != 1:
                    continue
                line = line_of(spots[0])
                elim = [
                    c for c in lines[line] if box_of(c) != box and board[c] == "0" and d in values[c]
                ]
                if elim:
                    out.append(
                        {
                            "technique": {"kind": "pointing"},
                            "placements": [],
                            "eliminations": [{"cell": c, "digit": int(d)} for c in elim],
                            "witness": {
                                "locked": {
                                    "source": {"box": box},
                                    "target": {line_kind: line},
                                    "digit": int(d),
                                    "cells": spots,
                                }
                            },
                        }
                    )
        # claiming: digit within a row/column confined to one box
        for line_kind, lines in (("row", ROWS), ("column", COLUMNS)):
            for line, cells in enumerate(lines):
                spots = [c for c in cells if board[c] == "0" and d in values[c]]
                if len(spots) < 2 or len({box_of(c) for c in spots}) != 1:
                    continue
                box = box_of(spots[0])
                elim = [
                    c for c in BOXES[box] if c not in cells and board[c] == "0" and d in values[c]
                ]
                if elim:
                    out.append(
                        {
                            "technique": {"kind": "claiming"},
                            "placements": [],
                            "eliminations": [{"cell": c, "digit": int(d)} for c in elim],
                            "witness": {
                                "locked": {
                                    "source": {line_kind: line},
                                    "target": {"box": box},
                                    "digit": int(d),
                                    "cells": spots,
                                }
                            },
                        }
                    )
    return out


def _fish(board: str, values: list[str], max_size: int = 8) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for d in DIGITS:
        for orientation in ("row", "column"):
            positions: dict[int, frozenset[int]] = {}
            for base in range(9):
                cells = ROWS[base] if orientation == "row" else COLUMNS[base]
                pos = frozenset(
                    (c % 9 if orientation == "row" else c // 9)
                    for c in cells
                    if board[c] == "0" and d in values[c]
                )
                if len(pos) >= 2:
                    positions[base] = pos
            bases_available = sorted(positions)
            for size in range(2, max_size + 1):
                for bases in combinations(bases_available, size):
                    if any(len(positions[b]) > size for b in bases):
                        continue
                    cover = frozenset().union(*(positions[b] for b in bases))
                    if len(cover) != size:
                        continue
                    elim = []
                    for other in range(9):
                        if other in bases:
                            continue
                        for cv in sorted(cover):
                            cell = other * 9 + cv if orientation == "row" else cv * 9 + other
                            if board[cell] == "0" and d in values[cell]:
                                elim.append(cell)
                    if not elim:
                        continue
                    out.append(
                        {
                            "technique": {"kind": "fish", "size": size, "orientation": orientation},
                            "placements": [],
                            # Trace order: non-base unit outer, cover unit inner.
                            "eliminations": [{"cell": c, "digit": int(d)} for c in elim],
                            "witness": {
                                "fish": {
                                    "digit": int(d),
                                    "base_units": list(bases),
                                    "cover_units": sorted(cover),
                                }
                            },
                        }
                    )
    return out


def select_techniques(include: str | Iterable[str] = "basic", exclude: str | Iterable[str] = ()) -> tuple[tuple[str, ...], frozenset[str]]:
    """(families, excluded names) from a user selection.

    ``include`` holds group names (``basic``, ``advanced``, ``all``) and/or
    family names; ``exclude`` holds family names and/or technique kinds or
    rule keys (``contradiction``, ``uniqueness``, ``bug_plus_one``,
    ``unique_rectangle_2``, ``aic``, ...). Comma-separated strings work too.
    """
    def names(value) -> list[str]:
        if isinstance(value, str):
            return [v.strip() for v in value.split(",") if v.strip()]
        return list(value)

    chosen: list[str] = []
    for name in names(include):
        for fam in TECHNIQUE_GROUPS.get(name, (name,)):
            if fam not in FAMILY_ORDER:
                raise ValueError(f"unknown technique family: {fam}")
            if fam not in chosen:
                chosen.append(fam)
    excluded = frozenset(names(exclude))
    families = tuple(f for f in sorted(chosen, key=FAMILY_ORDER.get) if f not in excluded)
    return families, excluded


def allowed(deduction: dict[str, Any], excluded: Iterable[str]) -> bool:
    kind = deduction["technique"]["kind"]
    return not ({kind, rule_key(deduction), family(kind)} & set(excluded))


def enumerate_deductions(
    board: str, values: list[str], families: Iterable[str] = FAMILIES, exclude: Iterable[str] = ()
) -> list[dict[str, Any]]:
    """Every supported deduction available in the state, in family order.

    ``contradiction`` returns only the shortest contradictions at the lowest
    nesting level, not every one.
    """
    wanted = set(families)
    out: list[dict[str, Any]] = []
    if "single" in wanted:
        out += _singles(board, values)
    if "subset" in wanted:
        out += _subsets(board, values)
    if "locked" in wanted:
        out += _locked(board, values)
    if "fish" in wanted:
        out += _fish(board, values)
    advanced = [f for f in ADVANCED_FAMILIES if f in wanted]
    if advanced:
        from sudoku_advanced import FINDERS

        for fam in advanced:
            out += FINDERS[fam](board, values)
    excluded = set(exclude)
    if excluded:
        out = [d for d in out if allowed(d, excluded)]
    return out


def _ordered(families: Iterable[str]) -> list[str]:
    return sorted(set(families), key=FAMILY_ORDER.get)


def easiest_family(board: str, values: list[str], families: Iterable[str] = FAMILIES,
                   exclude: Iterable[str] = ()) -> str | None:
    """Family of the easiest available deduction, checking cheap families first."""
    for fam in _ordered(families):
        if enumerate_deductions(board, values, (fam,), exclude):
            return fam
    return None


def deduction_sort_key(deduction: dict[str, Any]) -> tuple:
    """Deterministic preference used to pick one canonical target per state.

    Order: family (singles first), then smaller technique size, then naked
    before hidden, then the first affected cell.
    """
    kind = deduction["technique"]["kind"]
    fam = FAMILY_ORDER[family(kind)]
    size = technique_size(deduction)
    naked_first = 0 if kind.startswith("naked") or kind == "pointing" else 1
    touched = [p["cell"] for p in deduction["placements"]] + [e["cell"] for e in deduction["eliminations"]]
    return (fam, size, naked_first, min(touched) if touched else 99, canonical(deduction))


def technique_size(deduction: dict[str, Any]) -> int:
    """How big the pattern is, for ordering within a family."""
    kind = deduction["technique"]["kind"]
    witness = deduction["witness"]
    if kind.startswith(("naked_", "hidden_")) and not kind.endswith("single"):
        return {"pair": 2, "triple": 3, "quad": 4}[kind.split("_")[1]]
    if kind in ("fish", "finned_fish"):
        return deduction["technique"]["size"]
    if kind in ("x_chain", "xy_chain", "aic"):
        return len(witness["chain"]["nodes"])
    if kind == "als_xz":
        return len(witness["als"]["a"]["cells"]) + len(witness["als"]["b"]["cells"])
    if kind == "contradiction":
        return _contradiction_size(witness)
    return 0


def _contradiction_size(witness: dict[str, Any]) -> int:
    return sum(1 + (_contradiction_size(s["witness"]) if s["technique"]["kind"] == "contradiction" else 0)
               for s in witness["contradiction"]["steps"])


def easiest_deduction(board: str, values: list[str], families: Iterable[str] = FAMILIES,
                      exclude: Iterable[str] = ()) -> dict[str, Any] | None:
    for fam in _ordered(families):
        found = enumerate_deductions(board, values, (fam,), exclude)
        if found:
            return min(found, key=deduction_sort_key)
    return None


def solve_path(puzzle: str, max_steps: int = 1000, families: Iterable[str] = FAMILIES,
               exclude: Iterable[str] = ()) -> dict[str, Any]:
    """Solve by always applying the canonical easiest deduction.

    Returns the list of visited states (before each step), the chosen
    deductions, whether the puzzle was solved, and the hardest family needed.
    """
    board, values = puzzle, initial_values(puzzle)
    states: list[tuple[str, list[str]]] = []
    steps: list[dict[str, Any]] = []
    hardest = "single"
    while not is_solved(board) and len(steps) < max_steps:
        step = easiest_deduction(board, values, families, exclude)
        if step is None:
            break
        fam = family(step["technique"]["kind"])
        if FAMILY_ORDER[fam] > FAMILY_ORDER[hardest]:
            hardest = fam
        states.append((board, values))
        steps.append(step)
        board, values = apply(board, values, step)
    solved = is_solved(board)
    return {
        "solved": solved,
        "hardest_family": hardest if solved else "beyond",
        "hardest_family_reached": hardest,
        "states": states,
        "steps": steps,
        "final_board": board,
        "final_values": values,
    }


# ---------------------------------------------------------------- symmetry


def random_symmetry(rng) -> dict[str, Any]:
    """A random validity-preserving Sudoku transform.

    Digit relabelling, row permutation within bands, band permutation, column
    permutation within stacks, stack permutation, and optional transpose.
    """
    bands = rng.sample(range(3), 3)
    stacks = rng.sample(range(3), 3)
    row_map = [b * 3 + r for b in bands for r in rng.sample(range(3), 3)]
    col_map = [s * 3 + c for s in stacks for c in rng.sample(range(3), 3)]
    digits = rng.sample(DIGITS, 9)
    return {
        "rows": row_map,
        "cols": col_map,
        "transpose": rng.random() < 0.5,
        "digits": {str(i + 1): digits[i] for i in range(9)},
    }


def transform_state(board: str, values: list[str], sym: dict[str, Any]) -> tuple[str, list[str]]:
    new_board = ["0"] * 81
    new_values = [""] * 81
    relabel = sym["digits"]
    for r in range(9):
        for c in range(9):
            src = sym["rows"][r] * 9 + sym["cols"][c]
            dst = c * 9 + r if sym["transpose"] else r * 9 + c
            new_board[dst] = relabel.get(board[src], "0")
            new_values[dst] = "".join(sorted(relabel[d] for d in values[src]))
    return "".join(new_board), new_values
