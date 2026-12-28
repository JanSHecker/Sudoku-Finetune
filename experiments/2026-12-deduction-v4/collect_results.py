"""Turn the deduction-v4 metrics into ``RESULTS.md`` (safe to run at any time).

Missing results show as "—". Comparisons are paired: the same benchmark
states or loop puzzles, tested with an exact McNemar test. E1 (the v3 winner)
is the reference; its results come from the deduction-v3 folder.

    python experiments/2026-12-deduction-v4/collect_results.py [--smoke]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
EXP = Path(__file__).resolve().parent
FAMILIES = ("single", "subset", "locked", "fish")
COLUMNS = ("single", "subset", "locked", "fish", "beyond")
PHASES = ("50+", "40-49", "30-39", "20-29", "0-19")
ARMS = [("E7-v4", "Qwen, v4 evidence format"), ("E10-v4think", "Qwen, v4 evidence in the thinking block"),
        ("E11-lfm3-v4think", "LFM3, v4 evidence in the thinking block (no warm start)")]


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()] if path.exists() else []


def pct(value: float | None, digits: int = 1) -> str:
    return "—" if value is None else f"{100 * value:.{digits}f}%"


def frac(k: int | None, n: int | None) -> str:
    return "—" if k is None or not n else f"{k}/{n}"


def table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    return "\n".join(out + ["| " + " | ".join(r) + " |" for r in rows])


def mcnemar(a: dict[str, bool], b: dict[str, bool]) -> str:
    """Exact two-sided McNemar on the shared ids: 'a-only/b-only, p'."""
    ids = set(a) & set(b)
    if not ids:
        return "—"
    x = sum(a[i] and not b[i] for i in ids)
    y = sum(b[i] and not a[i] for i in ids)
    n = x + y
    if n == 0:
        return "0/0, p=1"
    tail = sum(math.comb(n, k) for k in range(0, min(x, y) + 1)) / 2**n
    return f"{x}/{y}, p={min(1.0, 2 * tail):.3g}"


def per_state_sound(path: Path) -> dict[str, bool]:
    return {r["id"]: bool(r["sound_deduction"]) for r in jsonl(path)}


def per_puzzle_solved(path: Path, budget: int | None = None) -> dict[str, bool]:
    """Solved, and (with a budget) every step accepted within that many attempts."""
    out = {}
    for r in jsonl(path):
        ok = r["solved"]
        if budget is not None:
            ok = ok and all(s.get("accepted", s["sound"]) and s["attempts"] <= budget for s in r["log"])
        out[r["id"]] = ok
    return out


def solved_budget(metrics: dict | None, k: int, column: str = "overall") -> str:
    if not metrics:
        return "—"
    budgets = metrics.get("attempt_budgets") or {}
    key = str(min(k, max(map(int, budgets)))) if budgets else None
    if key is None:
        return "—"
    b = budgets[key][column]
    return frac(b["solved"], b["puzzles"])


def solved(metrics: dict | None, column: str = "overall") -> str:
    if not metrics:
        return "—"
    b = metrics["by_hardest_family"][column]
    return frac(b["solved"], b["puzzles"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    suffix = "-smoke" if args.smoke else ""
    res = ROOT / f"artifacts/results/deduction-v4{suffix}"
    v3 = ROOT / "artifacts/results/deduction-v3"
    data = ROOT / "artifacts/datasets/deduction-v4"
    state = EXP / f"state{suffix}"
    m = lambda name: load(res / f"{name}.metrics.json")  # noqa: E731
    lines = [f"# Deduction-v4 results", "",
             f"Generated {datetime.now().isoformat(timespec='minutes')} by `collect_results.py`. "
             "Reasoning and decision rules: [PLAN.md](PLAN.md).", ""]

    # ---- diagnostics
    lines += ["## Diagnostics", "", "### X1: E1 in the lenient loop (conclusion check, up to 4 attempts)", ""]
    x1 = m("X1-E1.loop-lenient")
    strict_e1 = load(v3 / "L1-best.validator.budgets.metrics.json") or load(v3 / "L1-best.validator.metrics.json")
    rows = []
    for k in (1, 2, 3, 4, 5):
        rows.append([str(k), solved_budget(strict_e1, k), solved_budget(x1, k)])
    lines += [table(["attempts", "E1 strict (v3 run)", "E1 lenient"], rows), ""]

    lines += ["### X3: untrained Qwen3.5-2B, thinking off vs on (conclusion only)", ""]
    rows = []
    for t in ("off", "on"):
        x = m(f"X3-base.think-{t}")
        if not x:
            rows.append([t, "—", "—", "—"])
            continue
        cats = x.get("by_category", {})
        rows.append([t, pct(x["overall"]["true_conclusion_rate"]), pct(x["overall"]["parse_rate"]),
                     " · ".join(f"{f} {pct(cats.get(f, {}).get('true_conclusion_rate'), 0)}" for f in FAMILIES)])
    lines += [table(["thinking", "true conclusion", "parseable", "by state family"], rows), "",
              "Chance for an unsound answer was 32–41% in the v3 analysis; a true conclusion here needs no witness.", ""]

    manifest = load(data / f"train-v4mix{suffix}-manifest.json")
    if manifest:
        own = manifest["own_states"]
        first = next(iter(manifest["outputs"].values()))
        lines += ["### Training data", "",
                  f"Own states (unique by tier): {json.dumps(own['unique_states'])}; rows used: "
                  f"{json.dumps(own['rows_by_tier'])}. Rows by source: {json.dumps(first['by_source'])}; "
                  f"by phase: {json.dumps(first['by_band'])}; by family: {json.dumps(first['by_category'])}.", ""]

    decision = load(res / "E11-selection.json")
    if decision:
        rows = [[t["name"], f"{t['learning_rate']:g}", pct(t["sound"]), pct(t["hidden"]),
                 pct(t["evidence"]), f"{t['eval_loss']:.5f}" if t["stable"] else "unstable"]
                for t in decision["trials"]]
        lines += ["## LFM3 learning-rate selection", "",
                  f"Selected **{decision['winner']}** at step {decision['step']} on "
                  f"{decision['validation_count']} validation states including {decision['hidden_count']} "
                  "with hidden-single targets. Any sound deduction counts.", "",
                  table(["pilot", "peak LR", "sound", "hidden states", "evidence", "eval loss"], rows), ""]
        if decision.get("manual"):
            lines += [f"**{decision['note']}** The selection rule did not run; "
                      "E11a's weak pilot (48.6% at step 1500) was the only data point.", ""]
        lines += ["E11 runtime below covers the continuation only. See the queue log for pilot times.", ""]
    # ---- single steps
    lines += ["## Single steps (B1 natural, B2 isolated)", ""]
    rows = []
    refs = [("E1 (v3 run)", load(v3 / "E1-hardmix-warm.B1.metrics.json"), load(v3 / "E1-hardmix-warm.B2.metrics.json"))]
    refs += [(name, m(f"{name}.B1"), m(f"{name}.B2")) for name, _ in ARMS]
    for name, b1, b2 in refs:
        if not b1:
            continue
        phases = b1.get("by_phase", {})
        cats = (b2 or {}).get("by_category", {})
        rows.append([name, pct(b1["overall"]["sound_deduction_rate"]), pct(b1["overall"].get("true_conclusion_rate")),
                     pct(b1["overall"].get("evidence_correct_rate")),
                     pct(phases.get("50+", {}).get("sound_deduction_rate")),
                     pct(phases.get("40-49", {}).get("sound_deduction_rate")),
                     pct((b2 or {}).get("overall", {}).get("sound_deduction_rate")),
                     " / ".join(pct(cats.get(f, {}).get("sound_deduction_rate"), 0) for f in FAMILIES)])
    lines += [table(["arm", "B1 sound", "B1 true concl.", "B1 evidence", "B1 50+ empty", "B1 40–49",
                     "B2 sound", "B2 single/subset/locked/fish"], rows), ""]
    # E10 vs E7: the thinking block. E11 vs E10: the model. E7 vs E1: v4 as a whole.
    pairs = [("E10-v4think", "E7-v4"), ("E11-lfm3-v4think", "E10-v4think"), ("E7-v4", "E1")]
    sound = {"E1": per_state_sound(v3 / "E1-hardmix-warm.B1.predictions.jsonl")}
    for name, _ in ARMS:
        sound[name] = per_state_sound(res / f"{name}.B1.predictions.jsonl")
    lines += ["B1 paired (first only / second only, McNemar): " + "; ".join(
        f"{a} vs {b}: {mcnemar(sound[a], sound[b])}" for a, b in pairs), ""]

    # ---- loops
    lines += ["## Whole puzzles (500 loop puzzles, 100 per hardest family)", ""]
    loop_refs = [("E1 (v3 run)", strict_e1, x1, load(v3 / "L1-best.free.metrics.json"))]
    loop_refs += [(name, m(f"{name}.loop-strict"), m(f"{name}.loop-lenient"), m(f"{name}.loop-free")) for name, _ in ARMS]
    rows = []
    for name, st, le, fr in loop_refs:
        if not (st or le or fr):
            continue
        rows.append([name, solved_budget(st, 1), solved(st), solved_budget(le, 1), solved(le), solved(fr),
                     " / ".join(solved_budget(st, 1, c).split("/")[0] for c in COLUMNS)])
    lines += [table(["arm", "strict, 1 attempt", "strict, 5", "lenient, 1", "lenient, 4", "free",
                     "strict 1-attempt by column (single/subset/locked/fish/beyond)"], rows), ""]
    vote = m("V1-best.loop-free-vote5")
    if vote:
        lines += [f"Free mode with a 5-sample majority vote ({vote.get('adapter')}): {solved(vote)} "
                  f"(by column: {' / '.join(solved(vote, c).split('/')[0] for c in COLUMNS)}).", ""]
    loops = {
        "strict@1": {"E1": per_puzzle_solved(v3 / "L1-best.validator.predictions.jsonl", 1)},
        "free": {"E1": per_puzzle_solved(v3 / "L1-best.free.predictions.jsonl")},
    }
    for name, _ in ARMS:
        loops["strict@1"][name] = per_puzzle_solved(res / f"{name}.loop-strict.predictions.jsonl", 1)
        loops["free"][name] = per_puzzle_solved(res / f"{name}.loop-free.predictions.jsonl")
    for metric, data_ in loops.items():
        lines += [f"{metric} paired: " + "; ".join(f"{a} vs {b}: {mcnemar(data_[a], data_[b])}" for a, b in pairs)]
    lines += [""]

    # ---- learning curve, runs, GPU
    curve = [(s, m(f"E7-v4.ckpt{s}.B1")) for s in (1500, 3000, 4500)] + [(6000, m("E7-v4.B1"))]
    if any(c for _, c in curve):
        lines += ["## E7 learning curve (B1 sound)", "",
                  table(["step"] + [str(s) for s, _ in curve], [["B1"] + [pct(c["overall"]["sound_deduction_rate"]) if c else "—"
                                                                    for _, c in curve]]), ""]
    rows = []
    for name, desc in ARMS:
        metrics = load(ROOT / f"artifacts/checkpoints/deduction-v4{suffix}/{name}/metrics.json")
        if metrics:
            t = metrics.get("training", metrics)
            rows.append([name, desc, str(t.get("global_step", "—")),
                         f"{t.get('train_runtime', 0) / 3600:.2f} h" if t.get("train_runtime") else "—",
                         f"{t.get('train_samples_per_second', 0):.1f}" if t.get("train_samples_per_second") else "—"])
    if rows:
        lines += ["## Training runs", "", table(["arm", "format", "steps", "runtime", "samples/s"], rows), ""]
    gpu = state / "gpu.csv"
    if gpu.exists():
        util = [float(r["util_percent"]) for r in csv.DictReader(gpu.open(encoding="utf-8")) if r["util_percent"]]
        if util:
            lines += [f"GPU utilisation over {len(util)} samples: mean {statistics.mean(util):.0f}%, "
                      f"median {statistics.median(util):.0f}%.", ""]
    (EXP / f"RESULTS{suffix}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {EXP / f'RESULTS{suffix}.md'}")


if __name__ == "__main__":
    main()
