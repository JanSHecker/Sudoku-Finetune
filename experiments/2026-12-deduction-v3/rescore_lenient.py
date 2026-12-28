"""Re-score saved single-step predictions with the lenient (conclusion-only) view.

Recomputes ``score_prediction`` from each saved ``raw_output``, which now also
reports ``true_conclusion``: is the claimed placement or elimination true,
whatever the witness says? No model is loaded, so this runs on the CPU.

Writes ``<arm>.<bench>.lenient.json`` next to the predictions and prints a table.

Usage: python rescore_lenient.py [ARM ...]   (default: all v3 arms)
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evaluation"))

from evaluate_sudoku_deductions import score_prediction  # noqa: E402

RESULTS = ROOT / "artifacts" / "results" / "deduction-v3"
DATASETS = ROOT / "artifacts" / "datasets" / "deduction-v3"
BENCHES = {"B1": "bench-natural.jsonl", "B2": "bench-isolated.jsonl"}
ARMS = ["E1-hardmix-warm", "E4-hardmix-warm-r128", "E2-hardmix-base", "E5-hardmix-base-4bit",
        "E3-natural-warm", "E6-lfm3-hardmix-base"]


def rescore(arm: str, bench: str) -> dict:
    rows = {}
    for line in open(DATASETS / BENCHES[bench], encoding="utf-8"):
        row = json.loads(line)
        rows[row["id"]] = row
    groups: dict[str, list[dict]] = defaultdict(list)
    for line in open(RESULTS / f"{arm}.{bench}.predictions.jsonl", encoding="utf-8"):
        pred = json.loads(line)
        scored = score_prediction(rows[pred["id"]], pred["raw_output"], pred["model_id"])
        if scored["sound_deduction"] != pred["sound_deduction"]:
            raise SystemExit(f"{arm} {bench} {pred['id']}: re-scored soundness differs from the saved one")
        for key in ("overall", rows[pred["id"]]["category"]):
            groups[key].append(scored)
    summary = {
        key: {
            "count": len(group),
            "sound": sum(s["sound_deduction"] for s in group),
            "true_conclusion": sum(s["true_conclusion"] for s in group),
        }
        for key, group in groups.items()
    }
    out = RESULTS / f"{arm}.{bench}.lenient.json"
    out.write_text(json.dumps({"arm": arm, "bench": bench, "groups": summary}, indent=2) + "\n", encoding="utf-8")
    return summary


def main(arms: list[str]) -> None:
    print("arm | bench | sound | true conclusion | per family (sound -> true)")
    for arm in arms:
        for bench in BENCHES:
            s = rescore(arm, bench)
            o = s["overall"]
            fams = " · ".join(
                f"{fam} {100 * s[fam]['sound'] / s[fam]['count']:.1f}->{100 * s[fam]['true_conclusion'] / s[fam]['count']:.1f}"
                for fam in ("single", "subset", "locked", "fish") if fam in s
            )
            print(f"{arm} | {bench} | {100 * o['sound'] / o['count']:.1f}% | "
                  f"{100 * o['true_conclusion'] / o['count']:.1f}% | {fams}")


if __name__ == "__main__":
    main(sys.argv[1:] or ARMS)
