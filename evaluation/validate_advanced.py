"""Independent checks for the advanced techniques (see ``sudoku_advanced.py``).

Written against the definitions, not the finders: each check recomputes what
the witness proves from the candidate grid and requires the deduction's
placements and eliminations to be exactly that. Called by
``validate_sudoku_deduction_dataset.validate_witness``.
"""

from __future__ import annotations

from typing import Any, Callable

ADVANCED_KINDS = {
    "finned_fish", "xy_wing", "xyz_wing", "w_wing", "unique_rectangle", "bug_plus_one",
    "x_chain", "xy_chain", "aic", "als_xz", "contradiction",
}
# Steps allowed inside a contradiction. Uniqueness arguments are not valid in
# a hypothetical (possibly unsolvable) state, so only singles and nested
# contradictions are accepted.
CONTRADICTION_STEP_KINDS = {"naked_single", "hidden_single", "contradiction"}
MAX_CONTRADICTION_DEPTH = 8


def _row(c: int) -> int:
    return c // 9


def _col(c: int) -> int:
    return c % 9


def _box(c: int) -> int:
    return (c // 27) * 3 + (c % 9) // 3


def _sees(a: int, b: int) -> bool:
    return a != b and (_row(a) == _row(b) or _col(a) == _col(b) or _box(a) == _box(b))


def _cells(value: Any) -> list[int]:
    if not isinstance(value, list) or not value or not all(isinstance(c, int) and 0 <= c < 81 for c in value):
        raise ValueError("bad cell list")
    if len(set(value)) != len(value):
        raise ValueError("duplicate cells")
    return value


def _digit(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 9:
        raise ValueError("bad digit")
    return str(value)


def _same(actual_elims, actual_places, elims, places, what: str) -> None:
    got_e = {(e["cell"], e["digit"]) for e in actual_elims}
    got_p = {(p["cell"], p["digit"]) for p in actual_places}
    want_e = {(c, int(d)) for c, d in elims}
    want_p = {(c, int(d)) for c, d in places}
    if not want_e and not want_p:
        raise ValueError(f"{what} proves nothing")
    if got_e != want_e or got_p != want_p or len(actual_elims) != len(got_e) or len(actual_places) != len(got_p):
        raise ValueError(f"{what} conclusion does not match its witness")


def validate_advanced(board: list[str], candidates: list[set[str]], deduction: dict[str, Any],
                      unit_cells: Callable[[dict[str, Any]], list[int]],
                      validate_witness: Callable[..., None], depth: int = 0) -> None:
    kind = deduction["technique"]["kind"]
    technique = deduction["technique"]
    witness = deduction["witness"]
    elims = deduction.get("eliminations", [])
    places = deduction.get("placements", [])
    has = lambda c, d: d in candidates[c]  # noqa: E731
    empty = [c for c in range(81) if board[c] == "0"]

    if kind == "finned_fish":
        info = witness["fish"]
        d = _digit(info.get("digit"))
        size, orientation = technique.get("size"), technique.get("orientation")
        bases, covers, fins = info.get("base_units"), info.get("cover_units"), _cells(info.get("fins"))
        if orientation not in ("row", "column") or not isinstance(size, int) or not 2 <= size <= 4:
            raise ValueError("bad finned fish header")
        if (not isinstance(bases, list) or not isinstance(covers, list) or len(set(bases)) != size
                or len(set(covers)) != size or not all(isinstance(u, int) and 0 <= u < 9 for u in bases + covers)):
            raise ValueError("bad finned fish units")
        line = _row if orientation == "row" else _col
        cross = _col if orientation == "row" else _row
        base_cells = [c for c in range(81) if line(c) in bases and has(c, d)]
        expected_fins = sorted(c for c in base_cells if cross(c) not in covers)
        if sorted(fins) != expected_fins or len({_box(f) for f in fins}) != 1:
            raise ValueError("fins must be every base candidate outside the covers, in one box")
        for b in bases:
            if not any(line(c) == b and cross(c) in covers for c in base_cells):
                raise ValueError("each base needs a candidate in the covers")
        fin_box = _box(fins[0])
        expected = [(c, d) for c in empty if has(c, d) and cross(c) in covers and line(c) not in bases
                    and _box(c) == fin_box]
        _same(elims, places, expected, [], "finned fish")
        return

    if kind in ("xy_wing", "xyz_wing"):
        info = witness["wing"]
        p = info.get("pivot")
        a, b = _cells(info.get("pincers")) if len(info.get("pincers", [])) == 2 else (None, None)
        z = _digit(info.get("digit"))
        if a is None or not isinstance(p, int) or p in (a, b) or board[p] != "0":
            raise ValueError("bad wing cells")
        cp, ca, cb = candidates[p], candidates[a], candidates[b]
        if not (_sees(p, a) and _sees(p, b)) or len(ca) != 2 or len(cb) != 2 or ca & cb != {z}:
            raise ValueError("wing pincers are invalid")
        if kind == "xy_wing":
            if len(cp) != 2 or cp != (ca | cb) - {z}:
                raise ValueError("xy-wing pivot does not match pincers")
            targets = (a, b)
        else:
            if len(cp) != 3 or cp != ca | cb:
                raise ValueError("xyz-wing pivot does not match pincers")
            targets = (p, a, b)
        expected = [(c, z) for c in empty if has(c, z) and c not in (p, a, b) and all(_sees(c, t) for t in targets)]
        _same(elims, places, expected, [], kind)
        return

    if kind == "w_wing":
        info = witness["wing"]
        a, b = _cells(info.get("cells"))
        y = _digit(info.get("digit"))
        link = info.get("link", {})
        x = _digit(link.get("digit"))
        p, q = _cells(link.get("cells"))
        if candidates[a] != {x, y} or candidates[b] != {x, y} or x == y or _sees(a, b):
            raise ValueError("w-wing cells must be equal bivalue cells that do not see each other")
        unit = unit_cells(link.get("unit"))
        if sorted(c for c in unit if has(c, x)) != sorted((p, q)) or {p, q} & {a, b}:
            raise ValueError("w-wing link is not a strong link")
        if not (_sees(p, a) and _sees(q, b)):
            raise ValueError("w-wing link ends must see the cells")
        expected = [(c, y) for c in empty if has(c, y) and c not in (a, b) and _sees(c, a) and _sees(c, b)]
        _same(elims, places, expected, [], "w-wing")
        return

    if kind == "unique_rectangle":
        info = witness["rectangle"]
        cells = _cells(info.get("cells"))
        x, y = (_digit(v) for v in info.get("digits", [None, None]))
        rows, cols = {_row(c) for c in cells}, {_col(c) for c in cells}
        if (len(cells) != 4 or len(rows) != 2 or len(cols) != 2 or len({_box(c) for c in cells}) != 2
                or x == y or any(board[c] != "0" or not {x, y} <= candidates[c] for c in cells)):
            raise ValueError("not a unique rectangle")
        floor = [c for c in cells if candidates[c] == {x, y}]
        roof = [c for c in cells if candidates[c] != {x, y}]
        rtype = technique.get("type")
        if rtype == 1:
            if len(floor) != 3:
                raise ValueError("type 1 needs three bivalue corners")
            expected = [(roof[0], x), (roof[0], y)]
        elif rtype == 2:
            z = _digit(info.get("extra"))
            if len(floor) != 2 or any(candidates[c] != {x, y, z} for c in roof):
                raise ValueError("type 2 roof must be xy plus the same extra digit")
            expected = [(c, z) for c in empty if has(c, z) and c not in roof and all(_sees(c, r) for r in roof)]
        elif rtype == 4:
            s = _digit(info.get("digit"))
            if len(floor) != 2 or s not in (x, y):
                raise ValueError("type 4 needs two bivalue corners")
            unit = unit_cells(info.get("unit"))
            if not all(r in unit for r in roof) or sorted(c for c in unit if has(c, s)) != sorted(roof):
                raise ValueError("type 4 roof needs a strong link")
            t = y if s == x else x
            expected = [(c, t) for c in roof]
        else:
            raise ValueError("unsupported unique rectangle type")
        _same(elims, places, expected, [], "unique rectangle")
        return

    if kind == "bug_plus_one":
        info = witness["bug"]
        c, d = info.get("cell"), _digit(info.get("digit"))
        if not isinstance(c, int) or board[c] != "0" or len(candidates[c]) != 3 or d not in candidates[c]:
            raise ValueError("bad BUG cell")
        if any(len(candidates[o]) != 2 for o in empty if o != c):
            raise ValueError("BUG needs every other unsolved cell bivalue")
        for unit in ({"row": _row(c)}, {"column": _col(c)}, {"box": _box(c)}):
            if sum(has(o, d) for o in unit_cells(unit)) != 3:
                raise ValueError("BUG digit must appear three times in each unit of the cell")
        _same(elims, places, [], [(c, d)], "BUG+1")
        return

    if kind in ("x_chain", "xy_chain", "aic"):
        raw = witness["chain"].get("nodes")
        if not isinstance(raw, list) or len(raw) < 4 or len(raw) % 2:
            raise ValueError("a chain needs an even number of nodes, at least four")
        nodes = []
        for n in raw:
            d, cells = _digit(n.get("digit")), _cells(n.get("cells"))
            if not all(has(c, d) for c in cells):
                raise ValueError("chain node is not a candidate")
            if len(cells) > 1 and not (len({_box(c) for c in cells}) == 1
                                       and (len({_row(c) for c in cells}) == 1 or len({_col(c) for c in cells}) == 1)):
                raise ValueError("grouped node must lie in one box and one line")
            nodes.append((d, frozenset(cells)))
        units = ([{"row": i} for i in range(9)] + [{"column": i} for i in range(9)]
                 + [{"box": i} for i in range(9)])

        def strong(a, b) -> bool:
            (da, ca), (db, cb) = a, b
            if da != db:
                return len(ca) == 1 and ca == cb and candidates[next(iter(ca))] == {da, db}
            if ca & cb:
                return False
            for unit in units:
                cells = set(unit_cells(unit))
                if ca | cb <= cells and {c for c in cells if has(c, da)} == ca | cb:
                    return True
            return False

        def weak(a, b) -> bool:
            (da, ca), (db, cb) = a, b
            if da != db:
                return len(ca) == 1 and ca == cb
            return not (ca & cb) and all(_sees(p, q) for p in ca for q in cb)

        for i in range(len(nodes) - 1):
            if not (strong if i % 2 == 0 else weak)(nodes[i], nodes[i + 1]):
                raise ValueError(f"chain link {i + 1} is not a {'strong' if i % 2 == 0 else 'weak'} link")
        first, last = nodes[0], nodes[-1]
        if first == last:
            if len(first[1]) != 1:
                raise ValueError("a looped chain must start at one cell")
            expected_p, expected = [(next(iter(first[1])), first[0])], []
        else:
            expected_p = []
            expected = [(c, d) for c in empty for d in candidates[c]
                        if weak(((d, frozenset([c]))), first) and weak((d, frozenset([c])), last)]
        digits = {d for d, _ in nodes}
        if kind == "x_chain" and len(digits) != 1:
            raise ValueError("an x-chain uses one digit")
        if kind == "xy_chain" and not all(len(nodes[i][1]) == 1 and nodes[i][1] == nodes[i + 1][1]
                                          for i in range(0, len(nodes), 2)):
            raise ValueError("an xy-chain uses bivalue cells only")
        _same(elims, places, expected, expected_p, kind)
        return

    if kind == "als_xz":
        info = witness["als"]
        sets = []
        for key in ("a", "b"):
            part = info.get(key, {})
            cells = _cells(part.get("cells"))
            unit = set(unit_cells(part.get("unit")))
            digits = set().union(*(candidates[c] for c in cells))
            if not set(cells) <= unit or any(board[c] != "0" for c in cells) or len(digits) != len(cells) + 1:
                raise ValueError("not an almost locked set")
            sets.append((set(cells), digits))
        (a, da), (b, db) = sets
        x, z = _digit(info.get("x")), _digit(info.get("z"))
        if a & b or x == z or not {x, z} <= da & db:
            raise ValueError("ALS-XZ needs two disjoint sets sharing x and z")
        if not all(_sees(p, q) for p in a if has(p, x) for q in b if has(q, x)):
            raise ValueError("x is not a restricted common digit")
        zs = [c for c in a | b if has(c, z)]
        expected = [(c, z) for c in empty if has(c, z) and c not in a | b and all(_sees(c, o) for o in zs)]
        _same(elims, places, expected, [], "ALS-XZ")
        return

    if kind == "contradiction":
        if depth >= MAX_CONTRADICTION_DEPTH:
            raise ValueError("contradiction nested too deeply")
        info = witness["contradiction"]
        assume = info.get("assume", {})
        cell, d = assume.get("cell"), _digit(assume.get("digit"))
        if not isinstance(cell, int) or not 0 <= cell < 81 or board[cell] != "0" or d not in candidates[cell]:
            raise ValueError("assumption is not a candidate")
        hb, hc = list(board), [set(s) for s in candidates]

        def place(c: int, digit: str) -> None:
            hb[c] = digit
            hc[c] = set()
            for o in range(81):
                if _sees(c, o):
                    hc[o].discard(digit)

        def broken() -> bool:
            if any(hb[c] == "0" and not hc[c] for c in range(81)):
                return True
            for unit in units_all:
                cells = unit_cells(unit)
                for digit in "123456789":
                    if not any(hb[c] == digit or digit in hc[c] for c in cells):
                        return True
            return False

        units_all = ([{"row": i} for i in range(9)] + [{"column": i} for i in range(9)]
                     + [{"box": i} for i in range(9)])
        place(cell, d)
        steps = info.get("steps")
        if not isinstance(steps, list):
            raise ValueError("contradiction steps must be a list")
        for step in steps:
            if broken():
                raise ValueError("contradiction continues after the board broke")
            if step.get("technique", {}).get("kind") not in CONTRADICTION_STEP_KINDS:
                raise ValueError("step kind is not allowed inside a contradiction")
            values = [hb[c] if hb[c] != "0" else "".join(sorted(hc[c])) for c in range(81)]
            validate_witness("".join(hb), values, step, depth=depth + 1)
            for e in step.get("eliminations", []):
                hc[e["cell"]].discard(str(e["digit"]))
            for p in step.get("placements", []):
                place(p["cell"], str(p["digit"]))
        reason = info.get("reason", {})
        if "cell" in reason:
            c = reason["cell"]
            ok = isinstance(c, int) and 0 <= c < 81 and hb[c] == "0" and not hc[c]
        else:
            digit = _digit(reason.get("digit"))
            cells = unit_cells(reason.get("unit"))
            ok = not any(hb[c] == digit or digit in hc[c] for c in cells)
        if not ok:
            raise ValueError("the stated contradiction does not hold")
        _same(elims, places, [(cell, d)], [], "contradiction")
        return

    raise ValueError(f"unsupported deduction type: {kind}")
