"""Answer formats for Sudoku deductions: v3 (legacy) and v4 (evidence first).

v3 is the engine's deduction dict serialised with sorted keys, which puts the
conclusion (``eliminations``, ``placements``) before the technique and the
witness. Nobody chose that order; it came from ``json.dumps(sort_keys=True)``.

v4 changes three things (see ``experiments/IDEAS.md``, F1/F2/F5):

* **Order.** Technique, then evidence, then the conclusion (``place``,
  ``eliminate``).
* **Checkable evidence.** The model copies every empty cell of the unit it
  reasons about, with its candidates, from the prompt (``scan``), then names
  the cells that follow from that scan (``positions``, ``cells``). Each scan
  entry can be checked against the grid on its own.
* **Coordinates as in the prompt.** Cells are ``r1c5``, units ``r1``/``c5``/``b2``
  (boxes numbered 1-9, left to right, top to bottom), instead of 0-based
  indices the model had to convert.

A v4 answer converts to the v3 deduction dict (``v4_to_deduction``), so the
existing validator decides soundness for both formats. Evidence correctness is
measured separately (``evidence_errors``), so v3 and v4 arms are compared on
the same soundness criterion.

``v4think`` is v4 split over Qwen's reasoning block: the technique and
evidence go inside ``<think>``, the conclusion JSON follows it. It needs the
chat template rendered with ``enable_thinking=True``.

Example v4 answer (hidden single)::

    {"technique":"hidden_single","unit":"b2","digit":8,
     "scan":["r1c5:28","r1c6:12","r2c6:126","r3c5:26"],
     "positions":["r1c5"],"place":["r1c5=8"],"eliminate":[]}
"""

from __future__ import annotations

import json
import random
import re
from typing import Any

from sudoku_engine import BOXES, COLUMNS, FAMILY_ORDER, ROWS, deduction_sort_key, family

FORMATS = ("v3", "v4", "v4think")
SUBSET_KINDS = {f"{style}_{name}" for style in ("naked", "hidden") for name in ("pair", "triple", "quad")}

_CELL = re.compile(r"^r([1-9])c([1-9])$")
_UNIT = re.compile(r"^([rcb])([1-9])$")
_PLACE = re.compile(r"^r([1-9])c([1-9])=([1-9])$")
_ELIM = re.compile(r"^r([1-9])c([1-9])-([1-9])$")
_SCAN = re.compile(r"^r([1-9])c([1-9]):([1-9]+)$")
_UNIT_KEY = {"r": "row", "c": "column", "b": "box"}
_KEY_LETTER = {"row": "r", "column": "c", "box": "b"}


# ---------------------------------------------------------------- names


def cell_name(cell: int) -> str:
    return f"r{cell // 9 + 1}c{cell % 9 + 1}"


def parse_cell(name: Any) -> int:
    match = _CELL.match(name) if isinstance(name, str) else None
    if not match:
        raise ValueError(f"bad cell name: {name!r}")
    return (int(match.group(1)) - 1) * 9 + int(match.group(2)) - 1


def unit_name(unit: dict[str, int]) -> str:
    (key, index), = unit.items()
    return f"{_KEY_LETTER[key]}{index + 1}"


def parse_unit(name: Any) -> dict[str, int]:
    match = _UNIT.match(name) if isinstance(name, str) else None
    if not match:
        raise ValueError(f"bad unit name: {name!r}")
    return {_UNIT_KEY[match.group(1)]: int(match.group(2)) - 1}


def unit_cells(unit: dict[str, int]) -> list[int]:
    (key, index), = unit.items()
    return {"row": ROWS, "column": COLUMNS, "box": BOXES}[key][index]


def scan(board: str, values: list[str], unit: dict[str, int]) -> list[str]:
    """Every empty cell of the unit with its candidates, in unit order."""
    return [f"{cell_name(c)}:{values[c]}" for c in unit_cells(unit) if board[c] == "0"]


# ---------------------------------------------------------------- v3 -> v4


def render_v4(deduction: dict[str, Any], board: str, values: list[str]) -> dict[str, Any]:
    """The v4 answer object for an engine deduction (key order is the format)."""
    technique = deduction["technique"]
    kind = technique["kind"]
    witness = deduction["witness"]
    out: dict[str, Any] = {"technique": kind}
    if kind == "naked_single":
        cell = deduction["placements"][0]["cell"]
        out["scan"] = [f"{cell_name(cell)}:{values[cell]}"]
    elif kind == "hidden_single":
        info = witness["unit"]
        out["unit"] = unit_name(info["unit"])
        out["digit"] = info["digits"][0]
        out["scan"] = scan(board, values, info["unit"])
        out["positions"] = [cell_name(c) for c in info["cells"]]
    elif kind in SUBSET_KINDS:
        info = witness["unit"]
        out["unit"] = unit_name(info["unit"])
        out["scan"] = scan(board, values, info["unit"])
        cells = [cell_name(c) for c in info["cells"]]
        digits = "".join(str(d) for d in sorted(info["digits"]))
        if kind.startswith("naked"):
            out["cells"], out["digits"] = cells, digits
        else:
            out["digits"], out["cells"] = digits, cells
    elif kind in ("pointing", "claiming"):
        info = witness["locked"]
        out["digit"] = info["digit"]
        out["unit"] = unit_name(info["source"])
        out["scan"] = scan(board, values, info["source"])
        out["positions"] = [cell_name(c) for c in info["cells"]]
        out["target"] = unit_name(info["target"])
    elif kind == "fish":
        info = witness["fish"]
        orientation = technique["orientation"]
        digit = str(info["digit"])
        out["size"] = technique["size"]
        out["orientation"] = orientation
        out["digit"] = info["digit"]
        bases = []
        for base in info["base_units"]:
            unit = {orientation: base}
            bases.append({
                "unit": unit_name(unit),
                "scan": scan(board, values, unit),
                "positions": [cell_name(c) for c in unit_cells(unit) if board[c] == "0" and digit in values[c]],
            })
        out["bases"] = bases
        cover_key = "column" if orientation == "row" else "row"
        out["covers"] = [unit_name({cover_key: c}) for c in info["cover_units"]]
    elif kind in ADVANCED_RENDER:
        ADVANCED_RENDER[kind](out, deduction, board, values)
    else:
        raise ValueError(f"unsupported technique: {kind}")
    out["place"] = [f"{cell_name(p['cell'])}={p['digit']}" for p in deduction["placements"]]
    out["eliminate"] = [f"{cell_name(e['cell'])}-{e['digit']}" for e in deduction["eliminations"]]
    return out


CONCLUSION_KEYS = ("place", "eliminate")


def completion(deduction: dict[str, Any], board: str, values: list[str], fmt: str) -> str:
    """Training target text for a deduction in the given format."""
    if fmt == "v3":
        return json.dumps(deduction, sort_keys=True, separators=(",", ":"))
    obj = render_v4(deduction, board, values)
    if fmt == "v4":
        return json.dumps(obj, separators=(",", ":"))
    if fmt == "v4think":
        evidence = {k: v for k, v in obj.items() if k not in CONCLUSION_KEYS}
        conclusion = {k: obj[k] for k in CONCLUSION_KEYS}
        # The generation prompt already ends with "<think>\n".
        return json.dumps(evidence, separators=(",", ":")) + "\n</think>\n\n" + json.dumps(conclusion, separators=(",", ":"))
    raise ValueError(f"unknown format: {fmt}")


# ---------------------------------------------------------------- v4 -> v3


def _int_digit(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 9:
        raise ValueError(f"bad digit: {value!r}")
    return value


def _digit_string(value: Any) -> list[int]:
    if not isinstance(value, str) or not value or any(ch not in "123456789" for ch in value):
        raise ValueError(f"bad digit string: {value!r}")
    return sorted(int(ch) for ch in value)


def _list(value: Any) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError("expected a list")
    return value


def _conclusion(obj: dict[str, Any]) -> tuple[list[dict[str, int]], list[dict[str, int]]]:
    placements = []
    for item in _list(obj.get("place")):
        match = _PLACE.match(item) if isinstance(item, str) else None
        if not match:
            raise ValueError(f"bad placement: {item!r}")
        placements.append({"cell": (int(match.group(1)) - 1) * 9 + int(match.group(2)) - 1, "digit": int(match.group(3))})
    eliminations = []
    for item in _list(obj.get("eliminate")):
        match = _ELIM.match(item) if isinstance(item, str) else None
        if not match:
            raise ValueError(f"bad elimination: {item!r}")
        eliminations.append({"cell": (int(match.group(1)) - 1) * 9 + int(match.group(2)) - 1, "digit": int(match.group(3))})
    return placements, eliminations


def v4_to_deduction(obj: dict[str, Any]) -> dict[str, Any]:
    """Convert a v4 answer to the engine/validator deduction dict. Raises ValueError."""
    if not isinstance(obj, dict):
        raise ValueError("answer is not an object")
    kind = obj.get("technique")
    if not isinstance(kind, str):
        raise ValueError("missing technique")
    placements, eliminations = _conclusion(obj)
    technique: dict[str, Any] = {"kind": kind}
    if kind == "naked_single":
        if len(placements) != 1:
            raise ValueError("naked single needs one placement")
        cell, digit = placements[0]["cell"], placements[0]["digit"]
        witness = {"unit": {"unit": {"row": cell // 9}, "cells": [cell], "digits": [digit]}}
    elif kind == "hidden_single":
        witness = {"unit": {
            "unit": parse_unit(obj.get("unit")),
            "cells": [parse_cell(c) for c in _list(obj.get("positions"))],
            "digits": [_int_digit(obj.get("digit"))],
        }}
    elif kind in SUBSET_KINDS:
        witness = {"unit": {
            "unit": parse_unit(obj.get("unit")),
            "cells": [parse_cell(c) for c in _list(obj.get("cells"))],
            "digits": _digit_string(obj.get("digits")),
        }}
    elif kind in ("pointing", "claiming"):
        witness = {"locked": {
            "source": parse_unit(obj.get("unit")),
            "target": parse_unit(obj.get("target")),
            "digit": _int_digit(obj.get("digit")),
            "cells": [parse_cell(c) for c in _list(obj.get("positions"))],
        }}
    elif kind == "fish":
        orientation = obj.get("orientation")
        size = obj.get("size")
        if orientation not in ("row", "column") or isinstance(size, bool) or not isinstance(size, int):
            raise ValueError("bad fish header")
        cover_key = "column" if orientation == "row" else "row"
        bases = []
        for base in _list(obj.get("bases")):
            if not isinstance(base, dict):
                raise ValueError("bad fish base")
            unit = parse_unit(base.get("unit"))
            if orientation not in unit:
                raise ValueError("fish base has the wrong orientation")
            bases.append(unit[orientation])
        covers = []
        for name in _list(obj.get("covers")):
            unit = parse_unit(name)
            if cover_key not in unit:
                raise ValueError("fish cover has the wrong orientation")
            covers.append(unit[cover_key])
        technique = {"kind": "fish", "size": size, "orientation": orientation}
        witness = {"fish": {"digit": _int_digit(obj.get("digit")), "base_units": bases, "cover_units": covers}}
    elif kind in ADVANCED_PARSE:
        technique, witness = ADVANCED_PARSE[kind](obj)
    else:
        raise ValueError(f"unknown technique: {kind!r}")
    return {"technique": technique, "placements": placements, "eliminations": eliminations, "witness": witness}


# ---------------------------------------------------------------- evidence check


def _check_scan(entries: Any, unit: dict[str, int], board: str, values: list[str]) -> tuple[list[str], dict[int, str]]:
    """Errors in one scan list, plus the cell -> candidates map the model wrote."""
    errors: list[str] = []
    written: dict[int, str] = {}
    if not isinstance(entries, list):
        return ["scan_missing"], written
    for entry in entries:
        match = _SCAN.match(entry) if isinstance(entry, str) else None
        if not match:
            errors.append("scan_malformed")
            continue
        cell = (int(match.group(1)) - 1) * 9 + int(match.group(2)) - 1
        if cell in written:
            errors.append("scan_duplicate")
        written[cell] = match.group(3)
    expected = {c for c in unit_cells(unit) if board[c] == "0"}
    if set(written) - expected:
        errors.append("scan_extra_cell")
    if expected - set(written):
        errors.append("scan_missing_cell")
    if any(sorted(written[c]) != sorted(values[c]) for c in written if c in expected):
        errors.append("scan_wrong_candidates")
    return errors, written


def _positions_follow(obj_positions: Any, digit: Any, written: dict[int, str]) -> bool:
    try:
        claimed = {parse_cell(c) for c in obj_positions}
    except (ValueError, TypeError):
        return False
    return claimed == {c for c, cands in written.items() if str(digit) in cands}


def evidence_errors(obj: dict[str, Any], board: str, values: list[str]) -> list[str]:
    """What is wrong with the evidence of a v4 answer; empty when it is all correct.

    Checks that every scan copies the grid exactly and completely, and that the
    named positions follow from the model's own scan. The deduction itself is
    checked by the validator after ``v4_to_deduction``.
    """
    errors: list[str] = []
    try:
        kind = obj["technique"]
        if kind == "naked_single":
            entries = obj.get("scan")
            place = _list(obj.get("place"))
            cell = parse_cell(place[0].split("=")[0]) if place and isinstance(place[0], str) else None
            if cell is None or not isinstance(entries, list) or len(entries) != 1:
                return ["scan_missing"]
            unit_errors, written = _check_scan(entries, {"row": cell // 9}, board, values)
            # Only the placed cell is expected in a naked-single scan.
            unit_errors = [e for e in unit_errors if e != "scan_missing_cell"]
            if set(written) != {cell}:
                unit_errors.append("scan_wrong_cell")
            return sorted(set(unit_errors))
        if kind == "fish":
            for base in _list(obj.get("bases")):
                unit = parse_unit(base.get("unit"))
                base_errors, written = _check_scan(base.get("scan"), unit, board, values)
                errors += base_errors
                if not _positions_follow(base.get("positions"), obj.get("digit"), written):
                    errors.append("positions_do_not_follow_scan")
            return sorted(set(errors))
        if kind in ADVANCED_RENDER:
            return sorted(set(_advanced_evidence(obj, board, values)))
        unit = parse_unit(obj.get("unit"))
        unit_errors, written = _check_scan(obj.get("scan"), unit, board, values)
        errors += unit_errors
        if kind in ("hidden_single", "pointing", "claiming"):
            if not _positions_follow(obj.get("positions"), obj.get("digit"), written):
                errors.append("positions_do_not_follow_scan")
        return sorted(set(errors))
    except (KeyError, TypeError, ValueError, AttributeError, IndexError):
        return sorted(set(errors + ["evidence_malformed"]))


# ---------------------------------------------------------------- parsing


def parse_answer(text: str, fmt: str) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """(deduction dict for the validator, raw v4 object) from model output.

    Either may be None: the deduction when the output is malformed, the raw
    object for v3.
    """
    if fmt == "v3":
        if "</think>" in text:
            text = text.rsplit("</think>", 1)[-1]
        try:
            value = json.loads(text.strip())
        except json.JSONDecodeError:
            return None, None
        return (value if isinstance(value, dict) else None), None
    if fmt == "answer":
        # Conclusion only (zero-shot baselines): no technique, so never sound,
        # but the lenient "true conclusion" check still applies.
        text = text.rsplit("</think>", 1)[-1]
        start, end = text.find("{"), text.rfind("}")
        try:
            obj = json.loads(text[start : end + 1]) if start >= 0 else None
            if not isinstance(obj, dict):
                return None, None
            placements, eliminations = _conclusion(obj)
        except (json.JSONDecodeError, ValueError, TypeError, AttributeError):
            return None, None
        return {"technique": {"kind": "unspecified"}, "placements": placements,
                "eliminations": eliminations, "witness": {}}, obj
    if fmt == "v4think":
        if "</think>" not in text:
            return None, None
        head, tail = text.split("</think>", 1)
        try:
            evidence = json.loads(head.replace("<think>", "").strip())
            conclusion = json.loads(tail.strip())
        except json.JSONDecodeError:
            return None, None
        if not isinstance(evidence, dict) or not isinstance(conclusion, dict):
            return None, None
        obj = evidence | conclusion
    elif fmt == "v4":
        if "</think>" in text:
            text = text.rsplit("</think>", 1)[-1]
        try:
            obj = json.loads(text.strip())
        except json.JSONDecodeError:
            return None, None
        if not isinstance(obj, dict):
            return None, None
    else:
        raise ValueError(f"unknown format: {fmt}")
    try:
        return v4_to_deduction(obj), obj
    except (ValueError, TypeError, AttributeError, KeyError):
        return None, obj


# ---------------------------------------------------------------- prompts


V3_INSTRUCTION = (
    "Identify one sound Sudoku deduction from the state below. "
    "Return JSON containing the rule, witness, placements, and/or "
    "candidate eliminations. Do not guess."
)
V4_INSTRUCTION = (
    "Identify one sound Sudoku deduction from the state below, preferring the "
    "simplest technique. Return JSON with the technique first, then the evidence "
    "copied from the grid (every empty cell of the unit with its candidates), then "
    "the placements and/or eliminations that follow from it. Cells are named like "
    "r1c5, units r1, c5 and b1-b9 (boxes left to right, top to bottom). Do not guess."
)


ANSWER_INSTRUCTION = (
    "Find one Sudoku deduction that follows logically from the state below: a digit "
    "that must go in a cell, or a candidate that can be removed from a cell. Answer "
    'with JSON only, for example {"place":["r1c5=8"],"eliminate":[]} or '
    '{"place":[],"eliminate":["r2c3-4"]}. Cells are named rXcY (row X, column Y). '
    "Do not guess."
)


def deduction_prompt(board: str, values: list[str], fmt: str) -> str:
    """User prompt for a state; the grid rendering is the same in every format."""
    from format_sudoku_deduction_prompts import render_grid

    instruction = {"v3": V3_INSTRUCTION, "answer": ANSWER_INSTRUCTION}.get(fmt, V4_INSTRUCTION)
    return instruction + "\n\nState:\n" + render_grid(board, values)


def prompt_format_name(fmt: str) -> str:
    return "sudoku-representation-v2" if fmt == "v3" else "sudoku-representation-v2-evidence-v4"


def chat_kwargs(fmt: str) -> dict[str, bool]:
    """Chat-template arguments: v4think writes its evidence in the thinking block."""
    return {"enable_thinking": fmt == "v4think"}


# ---------------------------------------------------------------- target choice


def evidence_size(deduction: dict[str, Any], board: str, values: list[str]) -> tuple[int, int]:
    """How much the model has to read to justify a deduction: (scan cells, technique size)."""
    obj = render_v4(deduction, board, values)
    if obj["technique"] in ("fish", "finned_fish"):
        return sum(len(base["scan"]) for base in obj["bases"]), obj["size"]
    if obj["technique"] in ADVANCED_RENDER:
        return len(json.dumps(obj)), 0
    kind = obj["technique"]
    size = {"pair": 2, "triple": 3, "quad": 4}.get(kind.split("_")[-1], 1)
    return len(obj["scan"]), size


def choose_target(deductions: list[dict[str, Any]], board: str, values: list[str], fmt: str,
                  rng: random.Random) -> dict[str, Any]:
    """The training target among the state's valid deductions.

    v3 keeps the legacy canonical choice (family, size, naked first, lowest
    cell), so the control arm differs from v4 only in format. v4 keeps the
    easiest family but no longer prefers top-left cells: among that family's
    deductions it takes the one with the smallest evidence (cheapest to check)
    and breaks ties at random.
    """
    if fmt == "v3":
        return min(deductions, key=deduction_sort_key)
    best_family = min(FAMILY_ORDER[family(d["technique"]["kind"])] for d in deductions)
    pool = [d for d in deductions if FAMILY_ORDER[family(d["technique"]["kind"])] == best_family]
    sizes = [evidence_size(d, board, values) for d in pool]
    smallest = min(sizes)
    return rng.choice([d for d, s in zip(pool, sizes) if s == smallest])


# ---------------------------------------------------------------- advanced techniques
#
# Notation: a cell with its candidates is "r1c2:58" (as in a scan); a chain
# node is "5@r1c2", or "5@r1c2|r1c3" for a group in one box and line; a
# contradiction lists the steps it derives after assuming a digit.


def _cell_scan(cell: int, values: list[str]) -> str:
    return f"{cell_name(cell)}:{values[cell]}"


def _node_name(node: dict[str, Any]) -> str:
    return f"{node['digit']}@" + "|".join(cell_name(c) for c in node["cells"])


def _parse_node(name: Any) -> dict[str, Any]:
    if not isinstance(name, str) or "@" not in name:
        raise ValueError(f"bad chain node: {name!r}")
    digit, cells = name.split("@", 1)
    if digit not in tuple("123456789"):
        raise ValueError(f"bad chain node: {name!r}")
    return {"digit": int(digit), "cells": sorted(parse_cell(c) for c in cells.split("|"))}


def _scan_cell_name(entry: Any) -> int:
    match = _SCAN.match(entry) if isinstance(entry, str) else None
    if not match:
        raise ValueError(f"bad cell scan: {entry!r}")
    return (int(match.group(1)) - 1) * 9 + int(match.group(2)) - 1


def _render_finned(out, d, board, values):
    out.pop("technique")
    fish = dict(d["witness"]["fish"])
    fins = fish.pop("fins")
    probe = {"technique": {"kind": "fish", "size": d["technique"]["size"],
                           "orientation": d["technique"]["orientation"]},
             "placements": [], "eliminations": [], "witness": {"fish": fish}}
    out.update(render_v4(probe, board, values))
    out["technique"] = "finned_fish"
    del out["place"], out["eliminate"]
    out["fins"] = [cell_name(c) for c in fins]


def _render_wing(out, d, board, values):
    w = d["witness"]["wing"]
    if "pivot" in w:
        out["pivot"] = _cell_scan(w["pivot"], values)
        out["pincers"] = [_cell_scan(c, values) for c in w["pincers"]]
    else:
        out["cells"] = [_cell_scan(c, values) for c in w["cells"]]
        link = w["link"]
        out["link"] = {"unit": unit_name(link["unit"]), "digit": link["digit"],
                       "scan": scan(board, values, link["unit"]), "positions": [cell_name(c) for c in link["cells"]]}
    out["digit"] = w["digit"]


def _render_ur(out, d, board, values):
    r = d["witness"]["rectangle"]
    out["type"] = d["technique"]["type"]
    out["digits"] = "".join(str(x) for x in r["digits"])
    out["cells"] = [_cell_scan(c, values) for c in r["cells"]]
    if "extra" in r:
        out["extra"] = r["extra"]
    if "unit" in r:
        out["unit"] = unit_name(r["unit"])
        out["digit"] = r["digit"]
        out["scan"] = scan(board, values, r["unit"])


def _render_bug(out, d, board, values):
    out["cell"] = _cell_scan(d["witness"]["bug"]["cell"], values)
    out["digit"] = d["witness"]["bug"]["digit"]


def _render_chain(out, d, board, values):
    nodes = d["witness"]["chain"]["nodes"]
    cells = list(dict.fromkeys(c for n in nodes for c in n["cells"]))
    out["scan"] = [_cell_scan(c, values) for c in cells]
    out["chain"] = [_node_name(n) for n in nodes]


def _render_als(out, d, board, values):
    a = d["witness"]["als"]
    for key in ("a", "b"):
        out[key] = {"unit": unit_name(a[key]["unit"]), "cells": [_cell_scan(c, values) for c in a[key]["cells"]]}
    out["x"], out["z"] = a["x"], a["z"]


def _render_step(step, board, values) -> dict[str, Any]:
    kind = step["technique"]["kind"]
    if kind == "naked_single":
        p = step["placements"][0]
        return {"technique": kind, "place": f"{cell_name(p['cell'])}={p['digit']}"}
    if kind == "hidden_single":
        p = step["placements"][0]
        return {"technique": kind, "unit": unit_name(step["witness"]["unit"]["unit"]),
                "place": f"{cell_name(p['cell'])}={p['digit']}"}
    obj = {"technique": kind}
    _render_contradiction(obj, step, board, values)
    obj["eliminate"] = [f"{cell_name(e['cell'])}-{e['digit']}" for e in step["eliminations"]]
    return obj


def _render_contradiction(out, d, board, values):
    c = d["witness"]["contradiction"]
    out["assume"] = f"{cell_name(c['assume']['cell'])}={c['assume']['digit']}"
    out["steps"] = [_render_step(s, board, values) for s in c["steps"]]
    reason = c["reason"]
    out["broken"] = (f"{cell_name(reason['cell'])} has no candidates" if "cell" in reason
                     else f"no {reason['digit']} in {unit_name(reason['unit'])}")


ADVANCED_RENDER = {
    "finned_fish": _render_finned, "xy_wing": _render_wing, "xyz_wing": _render_wing, "w_wing": _render_wing,
    "unique_rectangle": _render_ur, "bug_plus_one": _render_bug, "x_chain": _render_chain,
    "xy_chain": _render_chain, "aic": _render_chain, "als_xz": _render_als, "contradiction": _render_contradiction,
}
_BROKEN = re.compile(r"^(?:(r[1-9]c[1-9]) has no candidates|no ([1-9]) in ([rcb][1-9]))$")


def _parse_contradiction(obj) -> dict[str, Any]:
    match = _PLACE.match(obj.get("assume", "")) if isinstance(obj.get("assume"), str) else None
    broken = _BROKEN.match(obj.get("broken", "")) if isinstance(obj.get("broken"), str) else None
    if not match or not broken:
        raise ValueError("bad contradiction header")
    steps = []
    for step in _list(obj.get("steps")):
        if not isinstance(step, dict):
            raise ValueError("bad contradiction step")
        kind = step.get("technique")
        if kind in ("naked_single", "hidden_single"):
            place = _PLACE.match(step.get("place", "")) if isinstance(step.get("place"), str) else None
            if not place:
                raise ValueError("bad contradiction step")
            cell = (int(place.group(1)) - 1) * 9 + int(place.group(2)) - 1
            digit = int(place.group(3))
            unit = parse_unit(step.get("unit")) if kind == "hidden_single" else {"row": cell // 9}
            steps.append({"technique": {"kind": kind}, "placements": [{"cell": cell, "digit": digit}],
                          "eliminations": [], "witness": {"unit": {"unit": unit, "cells": [cell], "digits": [digit]}}})
        elif kind == "contradiction":
            steps.append(v4_to_deduction(dict(step, place=step.get("place", []))))
        else:
            raise ValueError("step kind not allowed in a contradiction")
    reason = ({"cell": parse_cell(broken.group(1))} if broken.group(1)
              else {"unit": parse_unit(broken.group(3)), "digit": int(broken.group(2))})
    cell = (int(match.group(1)) - 1) * 9 + int(match.group(2)) - 1
    return {"contradiction": {"assume": {"cell": cell, "digit": int(match.group(3))}, "steps": steps,
                              "reason": reason}}


def _parse_advanced(kind: str):
    def parse(obj) -> tuple[dict[str, Any], dict[str, Any]]:
        if kind == "finned_fish":
            base = dict(obj, technique="fish")
            fish = v4_to_deduction(dict(base, place=[], eliminate=[]))
            witness = fish["witness"]
            witness["fish"]["fins"] = sorted(parse_cell(c) for c in _list(obj.get("fins")))
            return dict(fish["technique"], kind="finned_fish"), witness
        if kind in ("xy_wing", "xyz_wing"):
            return {"kind": kind}, {"wing": {"pivot": _scan_cell_name(obj.get("pivot")),
                                             "pincers": [_scan_cell_name(c) for c in _list(obj.get("pincers"))],
                                             "digit": _int_digit(obj.get("digit"))}}
        if kind == "w_wing":
            link = obj.get("link")
            if not isinstance(link, dict):
                raise ValueError("bad w-wing link")
            return {"kind": kind}, {"wing": {
                "cells": [_scan_cell_name(c) for c in _list(obj.get("cells"))], "digit": _int_digit(obj.get("digit")),
                "link": {"unit": parse_unit(link.get("unit")), "digit": _int_digit(link.get("digit")),
                         "cells": [parse_cell(c) for c in _list(link.get("positions"))]}}}
        if kind == "unique_rectangle":
            rtype = obj.get("type")
            rect: dict[str, Any] = {"cells": [_scan_cell_name(c) for c in _list(obj.get("cells"))],
                                    "digits": _digit_string(obj.get("digits"))}
            if rtype == 2:
                rect["extra"] = _int_digit(obj.get("extra"))
            if rtype == 4:
                rect["unit"] = parse_unit(obj.get("unit"))
                rect["digit"] = _int_digit(obj.get("digit"))
            return {"kind": kind, "type": rtype}, {"rectangle": rect}
        if kind == "bug_plus_one":
            return {"kind": kind}, {"bug": {"cell": _scan_cell_name(obj.get("cell")),
                                            "digit": _int_digit(obj.get("digit"))}}
        if kind in ("x_chain", "xy_chain", "aic"):
            return {"kind": kind}, {"chain": {"nodes": [_parse_node(n) for n in _list(obj.get("chain"))]}}
        if kind == "als_xz":
            parts = {}
            for key in ("a", "b"):
                part = obj.get(key)
                if not isinstance(part, dict):
                    raise ValueError("bad ALS")
                parts[key] = {"unit": parse_unit(part.get("unit")),
                              "cells": [_scan_cell_name(c) for c in _list(part.get("cells"))]}
            return {"kind": kind}, {"als": dict(parts, x=_int_digit(obj.get("x")), z=_int_digit(obj.get("z")))}
        return {"kind": kind}, _parse_contradiction(obj)
    return parse


ADVANCED_PARSE = {kind: _parse_advanced(kind) for kind in ADVANCED_RENDER}


def _check_cells(entries: Any, board: str, values: list[str]) -> list[str]:
    """Each "r1c2:58" entry names an empty cell and copies its candidates exactly."""
    errors = []
    for entry in entries if isinstance(entries, list) else [entries]:
        match = _SCAN.match(entry) if isinstance(entry, str) else None
        if not match:
            errors.append("scan_malformed")
            continue
        cell = (int(match.group(1)) - 1) * 9 + int(match.group(2)) - 1
        if board[cell] != "0":
            errors.append("scan_extra_cell")
        elif sorted(match.group(3)) != sorted(values[cell]):
            errors.append("scan_wrong_candidates")
    return errors


def _advanced_evidence(obj: dict[str, Any], board: str, values: list[str]) -> list[str]:
    kind = obj["technique"]
    if kind == "finned_fish":
        return evidence_errors(dict(obj, technique="fish"), board, values)
    if kind in ("xy_wing", "xyz_wing"):
        return _check_cells([obj.get("pivot")] + _list(obj.get("pincers")), board, values)
    if kind == "w_wing":
        link = obj.get("link", {})
        errors, written = _check_scan(link.get("scan"), parse_unit(link.get("unit")), board, values)
        if not _positions_follow(link.get("positions"), link.get("digit"), written):
            errors.append("positions_do_not_follow_scan")
        return errors + _check_cells(obj.get("cells"), board, values)
    if kind == "unique_rectangle":
        errors = _check_cells(obj.get("cells"), board, values)
        if "scan" in obj:
            more, written = _check_scan(obj.get("scan"), parse_unit(obj.get("unit")), board, values)
            errors += more
        return errors
    if kind == "bug_plus_one":
        return _check_cells(obj.get("cell"), board, values)
    if kind in ("x_chain", "xy_chain", "aic"):
        errors = _check_cells(obj.get("scan"), board, values)
        written = {_scan_cell_name(e) for e in _list(obj.get("scan")) if isinstance(e, str) and _SCAN.match(e)}
        if any(c not in written for n in _list(obj.get("chain")) for c in _parse_node(n)["cells"]):
            errors.append("scan_missing_cell")
        return errors
    if kind == "als_xz":
        return _check_cells(_list(obj["a"].get("cells")) + _list(obj["b"].get("cells")), board, values)
    return []  # contradiction: every step is checked by the validator itself

