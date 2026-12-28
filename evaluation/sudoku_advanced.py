"""Advanced Sudoku techniques beyond the four basic families.

Every finder returns deductions in the engine's dict shape (``technique``,
``placements``, ``eliminations``, ``witness``); the independent checks live in
``validate_advanced.py``. Families, in the engine's easiest-first order:

* ``finned_fish``: finned and sashimi fish, sizes 2-4
* ``wing``: XY-wing, XYZ-wing, W-wing
* ``uniqueness``: unique rectangle types 1, 2 and 4, BUG+1 (assume one solution)
* ``chain``: alternating inference chains with grouped nodes, labelled
  ``x_chain`` (one digit: skyscraper, kite, empty rectangle, ...),
  ``xy_chain`` (bivalue cells only) or ``aic`` (mixed)
* ``als``: ALS-XZ (two almost locked sets with a restricted common digit)
* ``contradiction``: assume a candidate, derive singles until the board
  breaks, eliminate the candidate. Nested contradictions inside the
  assumption make this complete: every unsolved state of a puzzle with a
  unique solution has one, so the engine can solve every valid puzzle.

``contradiction`` is the last resort and the only family that searches.
"""

from __future__ import annotations

from collections import deque
from itertools import combinations
from typing import Any

from sudoku_engine import BOXES, COLUMNS, DIGITS, PEERS, ROWS, UNITS, box_of

PEER_SET = [frozenset(p) for p in PEERS]
UNIT_INDEX = {(kind, index): cells for kind, index, cells in UNITS}
CELL_UNITS = [
    [("row", c // 9), ("column", c % 9), ("box", box_of(c))] for c in range(81)
]


def _cands(board: str, values: list[str]) -> list[frozenset[str]]:
    return [frozenset(values[c]) if board[c] == "0" else frozenset() for c in range(81)]


def _elims(pairs) -> list[dict[str, int]]:
    return [{"cell": c, "digit": int(d)} for c, d in sorted(set(pairs))]


def _deduction(technique: dict[str, Any], witness: dict[str, Any], eliminations=(), placements=()) -> dict[str, Any]:
    return {
        "technique": technique,
        "placements": [{"cell": c, "digit": int(d)} for c, d in placements],
        "eliminations": _elims(eliminations),
        "witness": witness,
    }


def sees_all(cell: int, others) -> bool:
    return all(cell != o and o in PEER_SET[cell] for o in others)


# ---------------------------------------------------------------- finned fish


def finned_fish(board: str, values: list[str], max_size: int = 4) -> list[dict[str, Any]]:
    cands = _cands(board, values)
    out = []
    for d in DIGITS:
        for orientation in ("row", "column"):
            lines = ROWS if orientation == "row" else COLUMNS
            other = (lambda c: c % 9) if orientation == "row" else (lambda c: c // 9)
            pos = {i: [c for c in cells if d in cands[c]] for i, cells in enumerate(lines)}
            pos = {i: cells for i, cells in pos.items() if cells}
            for size in range(2, max_size + 1):
                for bases in combinations(sorted(pos), size):
                    base_cells = [c for b in bases for c in pos[b]]
                    union = sorted({other(c) for c in base_cells})
                    if len(union) <= size:
                        continue
                    for covers in combinations(union, size):
                        cover_set = set(covers)
                        fins = [c for c in base_cells if other(c) not in cover_set]
                        if len({box_of(f) for f in fins}) != 1:
                            continue
                        if any(not any(other(c) in cover_set for c in pos[b]) for b in bases):
                            continue
                        fin_box = box_of(fins[0])
                        elim = [
                            (c, d) for c in BOXES[fin_box]
                            if d in cands[c] and other(c) in cover_set
                            and (c // 9 if orientation == "row" else c % 9) not in bases
                        ]
                        if not elim:
                            continue
                        out.append(_deduction(
                            {"kind": "finned_fish", "size": size, "orientation": orientation},
                            {"fish": {"digit": int(d), "base_units": list(bases), "cover_units": list(covers),
                                      "fins": sorted(fins)}},
                            elim))
    return out


# ---------------------------------------------------------------- wings


def wings(board: str, values: list[str]) -> list[dict[str, Any]]:
    cands = _cands(board, values)
    empty = [c for c in range(81) if cands[c]]
    bivalue = [c for c in empty if len(cands[c]) == 2]
    out = []
    # XY-wing: pivot xy, pincers xz and yz, both seen by the pivot.
    for p in bivalue:
        x, y = sorted(cands[p])
        seen = [c for c in bivalue if c in PEER_SET[p]]
        for a in seen:
            if x not in cands[a] or y in cands[a]:
                continue
            (z,) = cands[a] - {x}
            for b in seen:
                if b == a or cands[b] != frozenset({y, z}):
                    continue
                elim = [(c, z) for c in empty if z in cands[c] and c not in (p, a, b) and sees_all(c, (a, b))]
                if elim:
                    out.append(_deduction({"kind": "xy_wing"},
                                          {"wing": {"pivot": p, "pincers": sorted((a, b)), "digit": int(z)}}, elim))
    # XYZ-wing: pivot xyz, pincers xz and yz; eliminate z where all three are seen.
    for p in empty:
        if len(cands[p]) != 3:
            continue
        seen = [c for c in bivalue if c in PEER_SET[p] and cands[c] < cands[p]]
        for a, b in combinations(seen, 2):
            common = cands[a] & cands[b]
            if len(common) != 1 or cands[a] | cands[b] != cands[p]:
                continue
            (z,) = common
            elim = [(c, z) for c in empty if z in cands[c] and c not in (p, a, b) and sees_all(c, (p, a, b))]
            if elim:
                out.append(_deduction({"kind": "xyz_wing"},
                                      {"wing": {"pivot": p, "pincers": [a, b], "digit": int(z)}}, elim))
    # W-wing: two equal bivalue cells joined by a strong link on one digit.
    for a, b in combinations(bivalue, 2):
        if cands[a] != cands[b] or b in PEER_SET[a]:
            continue
        for x in sorted(cands[a]):
            (y,) = cands[a] - {x}
            elim = [(c, y) for c in empty if y in cands[c] and c not in (a, b) and sees_all(c, (a, b))]
            if not elim:
                continue
            for kind, index, cells in UNITS:
                spots = [c for c in cells if x in cands[c]]
                if len(spots) != 2 or a in spots or b in spots:
                    continue
                p, q = spots
                if not (p in PEER_SET[a] and q in PEER_SET[b]):
                    p, q = q, p
                    if not (p in PEER_SET[a] and q in PEER_SET[b]):
                        continue
                out.append(_deduction({"kind": "w_wing"}, {"wing": {
                    "cells": [a, b], "digit": int(y),
                    "link": {"unit": {kind: index}, "digit": int(x), "cells": [p, q]}}}, elim))
                break
    return out


# ---------------------------------------------------------------- uniqueness


def uniqueness(board: str, values: list[str]) -> list[dict[str, Any]]:
    cands = _cands(board, values)
    out = []
    for r1, r2 in combinations(range(9), 2):
        for c1, c2 in combinations(range(9), 2):
            corners = [r1 * 9 + c1, r1 * 9 + c2, r2 * 9 + c1, r2 * 9 + c2]
            if len({box_of(c) for c in corners}) != 2 or not all(cands[c] for c in corners):
                continue
            common = frozenset.intersection(*(cands[c] for c in corners))
            for pair in combinations(sorted(common), 2):
                xy = frozenset(pair)
                floor = [c for c in corners if cands[c] == xy]
                roof = [c for c in corners if cands[c] != xy]
                witness = {"rectangle": {"cells": corners, "digits": [int(p) for p in pair]}}
                if len(floor) == 3:
                    elim = [(roof[0], d) for d in pair]
                    out.append(_deduction({"kind": "unique_rectangle", "type": 1}, witness, elim))
                    continue
                if len(floor) != 2:
                    continue
                extras = [cands[c] - xy for c in roof]
                if extras[0] == extras[1] and len(extras[0]) == 1:
                    (z,) = extras[0]
                    elim = [(c, z) for c in range(81) if z in cands[c] and c not in roof and sees_all(c, roof)]
                    if elim:
                        out.append(_deduction({"kind": "unique_rectangle", "type": 2},
                                              {"rectangle": dict(witness["rectangle"], extra=int(z))}, elim))
                a, b = roof
                if a // 9 != b // 9 and a % 9 != b % 9:
                    continue
                shared = [u for u in CELL_UNITS[a] if u in CELL_UNITS[b]]
                for s in pair:
                    (t,) = xy - {s}
                    for unit in shared:
                        spots = [c for c in UNIT_INDEX[unit] if s in cands[c]]
                        if sorted(spots) == sorted(roof):
                            out.append(_deduction(
                                {"kind": "unique_rectangle", "type": 4},
                                {"rectangle": dict(witness["rectangle"], unit={unit[0]: unit[1]}, digit=int(s))},
                                [(c, t) for c in roof]))
                            break
    empty = [c for c in range(81) if cands[c]]
    triples = [c for c in empty if len(cands[c]) == 3]
    if len(triples) == 1 and all(len(cands[c]) in (2, 3) for c in empty):
        c = triples[0]
        for d in sorted(cands[c]):
            if all(sum(d in cands[o] for o in UNIT_INDEX[u]) == 3 for u in CELL_UNITS[c]):
                out.append(_deduction({"kind": "bug_plus_one"}, {"bug": {"cell": c, "digit": int(d)}},
                                      placements=[(c, d)]))
    return out


# ---------------------------------------------------------------- chains (AIC)


def _chain_graph(cands: list[frozenset[str]]):
    """Nodes (digit, cells) and their strong and weak links."""
    nodes: list[tuple[str, frozenset[int]]] = []
    index: dict[tuple[str, frozenset[int]], int] = {}

    def node(d: str, cells) -> int:
        key = (d, frozenset(cells))
        if key not in index:
            index[key] = len(nodes)
            nodes.append(key)
        return index[key]

    for c in range(81):
        for d in sorted(cands[c]):
            node(d, [c])
    # Grouped nodes: two or three candidates in one box-line intersection.
    for d in DIGITS:
        for box in range(9):
            for line_of in (lambda c: c // 9, lambda c: c % 9):
                groups: dict[int, list[int]] = {}
                for c in BOXES[box]:
                    if d in cands[c]:
                        groups.setdefault(line_of(c), []).append(c)
                for cells in groups.values():
                    if len(cells) >= 2:
                        node(d, cells)
    strong: list[list[tuple[int, Any]]] = [[] for _ in nodes]
    for c in range(81):
        if len(cands[c]) == 2:
            x, y = sorted(cands[c])
            a, b = index[(x, frozenset([c]))], index[(y, frozenset([c]))]
            strong[a].append((b, ("cell", c)))
            strong[b].append((a, ("cell", c)))
    by_digit: dict[str, list[int]] = {}
    for i, (d, cells) in enumerate(nodes):
        by_digit.setdefault(d, []).append(i)
    for kind, uindex, cells in UNITS:
        for d in DIGITS:
            spots = frozenset(c for c in cells if d in cands[c])
            if len(spots) < 2:
                continue
            for i in by_digit.get(d, []):
                part = nodes[i][1]
                if not part < spots:
                    continue
                j = index.get((d, spots - part))
                if j is not None and i < j:
                    strong[i].append((j, (kind, uindex)))
                    strong[j].append((i, (kind, uindex)))
    weak: list[list[int]] = [[] for _ in nodes]
    for i, (d, cells) in enumerate(nodes):
        if len(cells) == 1:
            (c,) = cells
            for e in cands[c]:
                if e != d:
                    weak[i].append(index[(e, cells)])
        for j in by_digit[d]:
            other = nodes[j][1]
            if j != i and not (cells & other) and all(o in PEER_SET[c] for c in cells for o in other):
                weak[i].append(j)
    return nodes, strong, weak


def _linked_to(candidate: tuple[int, str], node: tuple[str, frozenset[int]]) -> bool:
    """True when the candidate being true makes the node false (a weak link)."""
    c, d = candidate
    nd, cells = node
    if c in cells:
        return nd != d and len(cells) == 1
    return nd == d and all(o in PEER_SET[c] for o in cells)


def chains(board: str, values: list[str], max_nodes: int = 20) -> list[dict[str, Any]]:
    cands = _cands(board, values)
    nodes, strong, weak = _chain_graph(cands)
    candidates = [(c, d) for c in range(81) for d in sorted(cands[c])]
    found: dict[tuple, tuple[int, dict[str, Any]]] = {}
    for start in range(len(nodes)):
        if not strong[start]:
            continue
        # State (node, last_link_strong). Start needs a strong link first.
        parent: dict[tuple[int, bool], tuple[int, bool] | None] = {(start, False): None}
        queue = deque([((start, False), 1)])
        while queue:
            (cur, last_strong), length = queue.popleft()
            if length >= max_nodes:
                continue
            nxt = [j for j, _ in strong[cur]] if not last_strong else weak[cur]
            for j in nxt:
                state = (j, not last_strong)
                if state in parent:
                    continue
                parent[state] = (cur, last_strong)
                queue.append((state, length + 1))
                if last_strong:
                    continue
                path = [state]
                while parent[path[-1]] is not None:
                    path.append(parent[path[-1]])
                seq = [n for n, _ in reversed(path)]
                if len(seq) < 4:
                    continue  # one strong link alone is a basic technique
                first, end = nodes[start], nodes[j]
                placements, elim = [], []
                if j == start:
                    if len(first[1]) != 1:
                        continue
                    placements = [(next(iter(first[1])), first[0])]
                else:
                    elim = [x for x in candidates if _linked_to(x, first) and _linked_to(x, end)]
                if not elim and not placements:
                    continue
                key = (tuple(sorted(elim)), tuple(placements))
                if key in found and found[key][0] <= len(seq):
                    continue
                chain_nodes = [{"digit": int(nodes[n][0]), "cells": sorted(nodes[n][1])} for n in seq]
                found[key] = (len(seq), _deduction({"kind": _chain_kind(seq, nodes)},
                                                   {"chain": {"nodes": chain_nodes}}, elim, placements))
    return [d for _, d in found.values()]


def _chain_kind(seq: list[int], nodes) -> str:
    if len({nodes[n][0] for n in seq}) == 1:
        return "x_chain"
    if all(len(nodes[n][1]) == 1 for n in seq) and all(
        nodes[seq[i]][1] == nodes[seq[i + 1]][1] for i in range(0, len(seq) - 1, 2)
    ):
        return "xy_chain"
    return "aic"


# ---------------------------------------------------------------- ALS-XZ


def _all_als(cands: list[frozenset[str]], max_size: int = 4):
    seen = set()
    out = []
    for kind, index, cells in UNITS:
        empty = [c for c in cells if cands[c]]
        for size in range(1, min(max_size, len(empty)) + 1):
            for group in combinations(empty, size):
                digits = frozenset().union(*(cands[c] for c in group))
                if len(digits) != size + 1:
                    continue
                key = frozenset(group)
                if key in seen:
                    continue
                seen.add(key)
                out.append(((kind, index), key, digits))
    return out


def als_xz(board: str, values: list[str]) -> list[dict[str, Any]]:
    cands = _cands(board, values)
    sets = _all_als(cands)
    out = []
    seen_keys = set()
    for (ua, a, da), (ub, b, db) in combinations(sets, 2):
        if a & b:
            continue
        common = da & db
        if len(common) < 2:
            continue
        for x in sorted(common):
            xa = [c for c in a if x in cands[c]]
            xb = [c for c in b if x in cands[c]]
            if not all(q in PEER_SET[p] for p in xa for q in xb):
                continue
            for z in sorted(common - {x}):
                zs = [c for c in a | b if z in cands[c]]
                elim = [(c, z) for c in range(81) if z in cands[c] and c not in a and c not in b and sees_all(c, zs)]
                if not elim:
                    continue
                key = (a, b, x, z)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                out.append(_deduction({"kind": "als_xz"}, {"als": {
                    "a": {"unit": {ua[0]: ua[1]}, "cells": sorted(a)},
                    "b": {"unit": {ub[0]: ub[1]}, "cells": sorted(b)},
                    "x": int(x), "z": int(z)}}, elim))
    return out


# ---------------------------------------------------------------- contradiction
#
# Bitmask search: a state is (board digits 0-9, candidate masks). Steps are
# kept as tuples during the search and turned into deduction dicts only for
# the result: ("n", cell, digit) naked single, ("h", cell, digit, unit) hidden
# single, ("x", cell, digit, steps, reason) nested contradiction.

UNIT_CELLS = [cells for _, _, cells in UNITS]
UNIT_KEYS = [{kind: index} for kind, index, _ in UNITS]
FULL = 0x1FF


def _place(board: list[int], masks: list[int], cell: int, digit: int) -> None:
    bit = 1 << (digit - 1)
    board[cell] = digit
    masks[cell] = 0
    for p in PEERS[cell]:
        masks[p] &= ~bit


def _scan(board: list[int], masks: list[int]):
    """("broken", reason) or ("n"/"h", step) or (None, None)."""
    naked = None
    for c in range(81):
        if board[c] == 0:
            m = masks[c]
            if m == 0:
                return "broken", {"cell": c}
            if naked is None and m & (m - 1) == 0:
                naked = ("n", c, m.bit_length())
    hidden = None
    for u, cells in enumerate(UNIT_CELLS):
        ones = twos = placed = 0
        for c in cells:
            if board[c]:
                placed |= 1 << (board[c] - 1)
            else:
                m = masks[c]
                twos |= ones & m
                ones |= m
        missing = FULL & ~(ones | placed)
        if missing:
            return "broken", {"unit": UNIT_KEYS[u], "digit": (missing & -missing).bit_length()}
        if hidden is None and naked is None:
            only = ones & ~twos & ~placed
            if only:
                bit = only & -only
                cell = next(c for c in cells if masks[c] & bit)
                hidden = ("h", cell, bit.bit_length(), u)
    if naked:
        return "n", naked
    if hidden:
        return "h", hidden
    return None, None


def _refute(board, masks, level: int, limit: int = 400):
    """(steps, reason) leading from the state to a broken board, else None."""
    steps = []
    while len(steps) < limit:
        kind, item = _scan(board, masks)
        if kind == "broken":
            return steps, item
        if kind is None:
            if level <= 1:
                return None
            item = _find(board, masks, level - 1)
            if item is None:
                return None
            masks[item[1]] &= ~(1 << (item[2] - 1))
        else:
            _place(board, masks, item[1], item[2])
        steps.append(item)
    return None


def _order(board, masks) -> list[tuple[int, int]]:
    return sorted(((c, d) for c in range(81) if board[c] == 0 for d in range(1, 10) if masks[c] >> (d - 1) & 1),
                  key=lambda x: (bin(masks[x[0]]).count("1"), x[0], x[1]))


def _find(board, masks, level: int):
    """The first refutable candidate at this nesting level, as an "x" step."""
    for c, d in _order(board, masks):
        b, m = list(board), list(masks)
        _place(b, m, c, d)
        result = _refute(b, m, level)
        if result is not None:
            return ("x", c, d, result[0], result[1])
    return None


def _step_dict(step) -> dict[str, Any]:
    if step[0] == "n":
        _, c, d = step
        return {"technique": {"kind": "naked_single"}, "placements": [{"cell": c, "digit": d}], "eliminations": [],
                "witness": {"unit": {"unit": {"row": c // 9}, "cells": [c], "digits": [d]}}}
    if step[0] == "h":
        _, c, d, u = step
        return {"technique": {"kind": "hidden_single"}, "placements": [{"cell": c, "digit": d}], "eliminations": [],
                "witness": {"unit": {"unit": dict(UNIT_KEYS[u]), "cells": [c], "digits": [d]}}}
    _, c, d, steps, reason = step
    return {"technique": {"kind": "contradiction"}, "placements": [], "eliminations": [{"cell": c, "digit": d}],
            "witness": {"contradiction": {"assume": {"cell": c, "digit": d},
                                          "steps": [_step_dict(s) for s in steps], "reason": reason}}}


def _state(board: str, values: list[str]):
    b = [int(ch) for ch in board]
    m = [0 if b[c] else sum(1 << (int(d) - 1) for d in values[c]) for c in range(81)]
    return b, m


def contradictions(board: str, values: list[str], max_level: int = 8) -> list[dict[str, Any]]:
    """Level 1 (singles only): every shortest contradiction. Deeper levels
    (nested contradictions inside the assumption): the first one found."""
    b0, m0 = _state(board, values)
    found = []
    for c, d in _order(b0, m0):
        b, m = list(b0), list(m0)
        _place(b, m, c, d)
        result = _refute(b, m, 1)
        if result is not None:
            found.append(("x", c, d, result[0], result[1]))
    if found:
        shortest = min(len(f[3]) for f in found)
        return [_step_dict(f) for f in found if len(f[3]) == shortest]
    for level in range(2, max_level + 1):
        step = _find(b0, m0, level)
        if step is not None:
            return [_step_dict(step)]
    return []


FINDERS = {
    "finned_fish": finned_fish,
    "wing": wings,
    "uniqueness": uniqueness,
    "chain": chains,
    "als": als_xz,
    "contradiction": contradictions,
}
