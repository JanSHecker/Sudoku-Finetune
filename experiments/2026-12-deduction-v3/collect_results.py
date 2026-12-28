"""Turn every deduction-v3 metrics file into ``RESULTS.md`` (and copy the small files into git).

Safe to run at any time; missing results are shown as "not run". Usage::

    python experiments/2026-12-deduction-v3/collect_results.py [--smoke]
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import statistics
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
EXP = Path(__file__).resolve().parent
FAMILIES = ("single", "subset", "locked", "fish")
COLUMNS = ("single", "subset", "locked", "fish", "beyond")
MODELS = [
    ("E0-base", "Qwen3.5-2B, no adapter"),
    ("E0-warm-v2", "previous best (warm-v2, QLoRA)"),
    ("E0-lfm3", "LFM3-1.7B, no adapter"),
    ("E1-hardmix-warm", "hard mix · reading warm start · r32 · bf16"),
    ("E3-natural-warm", "natural mix · reading warm start · r32 · bf16"),
    ("E2-hardmix-base", "hard mix · from base · r32 · bf16"),
    ("E6-lfm3-hardmix-base", "LFM3-1.7B · hard mix · from base · r32 · bf16"),
    ("E5-hardmix-base-4bit", "hard mix · from base · r32 · 4-bit QLoRA"),
    ("E4-hardmix-warm-r128", "hard mix · reading warm start · r128 · bf16"),
]
ARMS = [m for m, _ in MODELS if not m.startswith("E0")]
V2_GROUPS = {"single": ("naked_single", "hidden_single"),
             "subset": ("naked_pair", "naked_triple", "naked_quad", "hidden_pair", "hidden_triple", "hidden_quad"),
             "locked": ("pointing", "claiming")}


def load(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def pct(value: float | None, count: int | None = None, digits: int = 1) -> str:
    if value is None:
        return "—"
    text = f"{100 * value:.{digits}f}%"
    if count is not None:
        text += f" ({round(value * count)}/{count})"
    return text


def table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(out)


def group(metrics: dict[str, Any], key: str) -> dict[str, Any] | None:
    return (metrics.get("by_category") or {}).get(key)


def v2_family(metrics: dict[str, Any], fam: str) -> tuple[float | None, int]:
    rules = metrics["by_rule"]
    if fam == "fish":
        names = [r for r in rules if r.startswith("fish_")]
    else:
        names = [r for r in rules if r in V2_GROUPS[fam]]
    n = sum(rules[r]["count"] for r in names)
    k = sum(rules[r]["sound_deduction_rate"] * rules[r]["count"] for r in names)
    return (k / n if n else None), n


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    suffix = "-smoke" if args.smoke else ""
    res = ROOT / f"artifacts/results/deduction-v3{suffix}"
    ckpt = ROOT / f"artifacts/checkpoints/deduction-v3{suffix}"
    state = EXP / f"state{suffix}"
    out_md = EXP / f"RESULTS{suffix.upper().replace('-', '_')}.md"
    parts: list[str] = [
        f"# Deduction-v3 results{' (SMOKE TEST — not real results)' if args.smoke else ''}",
        "",
        f"Generated {datetime.now().isoformat(timespec='minutes')} by `collect_results.py` from "
        f"`{res.relative_to(ROOT).as_posix()}`. Reasoning and hypotheses: [PLAN.md](PLAN.md). "
        "Every rate is shown with its count. The interpretation goes in the README history entry, "
        "not here.",
    ]

    # ------------------------------------------------------------ hardware
    probe = load(res / "P0-probe.json")
    jobs = load(state / "jobs.json") or {}
    parts += ["", "## Hardware and schedule", ""]
    if probe:
        parts.append(f"GPU: **{probe['gpu']}** ({probe['total_memory_gib']:.0f} GiB). Fast linear-attention kernels: "
                     f"flash-linear-attention={probe['fast_path']['flash_linear_attention']}, "
                     f"causal-conv1d={probe['fast_path']['causal_conv1d']}.")
        parts += ["", "Throughput probe (warm-start merge, rank 128, 20 steps):", ""]
        parts.append(table(["batch", "grad. checkpointing", "samples/s", "peak VRAM", "result"], [
            [str(c["batch_size"]), "yes" if c["gradient_checkpointing"] else "no",
             f"{c['samples_per_second']:.1f}" if "samples_per_second" in c else "—",
             f"{c['peak_vram_gib']:.1f} GiB" if "peak_vram_gib" in c else "—",
             ("fits" if c.get("fits_budget") else "over budget") if "samples_per_second" in c else c.get("error", "")[:40]]
            for c in probe["candidates"]]))
        parts.append(f"\nChosen: batch {probe['chosen']['batch_size']}, gradient checkpointing "
                     f"{'on' if probe['chosen']['gradient_checkpointing'] else 'off'} (budget "
                     f"{probe['training_memory_budget_gib']:.0f} GiB; the rest is left for the eval lane).")
    gpu_csv = state / "gpu.csv"
    if gpu_csv.exists():
        rows = list(csv.DictReader(gpu_csv.open(encoding="utf-8")))
        if rows:
            util = [float(r["util_percent"]) for r in rows]
            mem = [float(r["memory_used_mib"]) for r in rows]
            both = [float(r["util_percent"]) for r in rows if r["train_job"] and r["eval_job"]]
            train_only = [float(r["util_percent"]) for r in rows if r["train_job"] and not r["eval_job"]]
            idle = sum(1 for r in rows if not r["train_job"] and not r["eval_job"])
            parts += ["", table(["GPU samples (15 s)", "mean util", "median util", "util, both lanes busy",
                                 "util, training only", "peak memory", "samples with no job"], [[
                str(len(rows)), f"{statistics.mean(util):.0f}%", f"{statistics.median(util):.0f}%",
                f"{statistics.mean(both):.0f}% (n={len(both)})" if both else "—",
                f"{statistics.mean(train_only):.0f}% (n={len(train_only)})" if train_only else "—",
                f"{max(mem) / 1024:.1f} GiB", str(idle)]])]
    if jobs:
        def hours(entry: dict[str, Any]) -> str:
            if "started" in entry and "finished" in entry:
                delta = datetime.fromisoformat(entry["finished"]) - datetime.fromisoformat(entry["started"])
                return f"{delta.total_seconds() / 3600:.2f} h"
            return "—"
        parts += ["", "<details><summary>Job log</summary>", "",
                  table(["job", "lane", "status", "attempts", "wall time"],
                        [[k, v.get("lane", ""), v.get("status", ""), str(v.get("attempts", 0)), hours(v)]
                         for k, v in jobs.items()]), "", "</details>"]

    # ------------------------------------------------------------ training
    parts += ["", "## Training runs", ""]
    rows = []
    for arm in ARMS:
        m = load(ckpt / arm / "metrics.json")
        if not m:
            rows.append([arm, "not run"] + [""] * 7)
            continue
        cfg = m["configuration"]
        evals = [e["eval_loss"] for e in m.get("log_history", []) if "eval_loss" in e]
        losses = [e["loss"] for e in m.get("log_history", []) if "loss" in e]
        rows.append([
            arm, Path(m["input_files"][0]).name, str(cfg["initial_adapter_mode"] if cfg["initial_adapter"] else "base"),
            f"r{cfg['lora_rank']} · {cfg['precision']}",
            str(cfg["max_steps"]),
            f"{m['runtime_seconds'] / 3600:.2f} h", f"{m['training']['train_samples_per_second']:.1f}",
            f"{m['peak_vram_gib']:.1f} GiB",
            f"{losses[-1]:.4f} / {evals[-1]:.4f}" if losses and evals else f"— / {m['validation']['eval_loss']:.4f}",
        ])
    parts.append(table(["arm", "data", "init", "LoRA", "steps", "runtime", "samples/s", "peak VRAM",
                        "final train / val loss"], rows))

    # ------------------------------------------------------------ B1 / B2 / V2
    def bench_rows(bench: str, cols: list[str], getter) -> list[list[str]]:
        out = []
        for model, label in MODELS:
            m = load(res / f"{model}.{bench}.metrics.json")
            if not m:
                out.append([f"**{model}** · {label}"] + ["not run"] + [""] * (len(cols) - 1))
                continue
            out.append([f"**{model}** · {label}"] + getter(m))
        return out

    parts += ["", "## B1: natural solve-path states (first-try soundness, the Stage 4 predictor)", "",
              "One state per test puzzle, sampled uniformly from easiest-first solve paths. Greedy decoding. "
              "Columns split states by the easiest family available in them.", ""]
    cols = ["parse", "sound (all)"] + [f"sound · {f} states" for f in FAMILIES]
    parts.append(table(["model"] + cols, bench_rows("B1", cols, lambda m: [
        pct(m["overall"]["parse_rate"]), pct(m["overall"]["sound_deduction_rate"], m["overall"]["count"])] + [
        pct(group(m, f)["sound_deduction_rate"], group(m, f)["count"]) if group(m, f) else "—" for f in FAMILIES])))

    parts += ["", "## B2: technique-isolated states (does the model know each technique?)", "",
              "Each row's state has exactly one easiest family X available, so nothing easier exists. A sound "
              "answer on a fish state is necessarily a fish. Sound = passes the independent validator. "
              "Exact = the engine's canonical easiest deduction.", ""]
    cols = [f"{f} sound" for f in FAMILIES] + ["macro sound", "exact (all)"]

    def b2(m):
        vals = [group(m, f) for f in FAMILIES]
        present = [v["sound_deduction_rate"] for v in vals if v]
        return [pct(v["sound_deduction_rate"], v["count"]) if v else "—" for v in vals] + [
            pct(sum(present) / len(present)) if present else "—", pct(m["overall"]["exact_target_rate"])]
    parts.append(table(["model"] + cols, bench_rows("B2", cols, b2)))

    parts += ["", "## Continuity: benchmark-v2 (1,094 rows, the table on the progress site)", "",
              "Kept so the new arms sit on the same scale as every earlier snapshot. Caveat from PLAN.md: "
              "96–99% of its subset/locked/fish rows also contain a single, so its per-family columns mostly "
              "measure singles.", ""]
    cols = ["parse", "sound (all)"] + [f"sound · {f} target" for f in FAMILIES]
    parts.append(table(["model"] + cols, bench_rows("V2", cols, lambda m: [
        pct(m["overall"]["parse_rate"]), pct(m["overall"]["sound_deduction_rate"], m["overall"]["count"])] + [
        pct(*v2_family(m, f)) if v2_family(m, f)[1] else "—" for f in FAMILIES])))

    # ------------------------------------------------------------ learning curves
    parts += ["", "## Learning curves (intermediate checkpoints)", "",
              "Checkpoints at 25/50/75% of training, plus the final adapter. Confounded with the cosine "
              "learning-rate schedule, so treat this as a trend, not a clean data-scaling law.", ""]
    rows = []
    for arm in ARMS:
        steps = sorted({int(p.name.split(".ckpt")[1].split(".")[0]) for p in res.glob(f"{arm}.ckpt*.B2.metrics.json")})
        points = [(f"ckpt {s}", f"{arm}.ckpt{s}") for s in steps] + [("final", arm)]
        if not steps:
            continue
        for label, prefix in points:
            b1 = load(res / f"{prefix}.B1.metrics.json")
            b2m = load(res / f"{prefix}.B2.metrics.json")
            rows.append([arm, label, pct(b1["overall"]["sound_deduction_rate"]) if b1 else "—"] + [
                pct(group(b2m, f)["sound_deduction_rate"]) if b2m and group(b2m, f) else "—" for f in FAMILIES])
    parts.append(table(["arm", "point", "B1 sound"] + [f"B2 {f}" for f in FAMILIES], rows) if rows else "Not run.")

    # ------------------------------------------------------------ loop
    parts += ["", "## Stage 3 / Stage 4 loops (B3, whole puzzles)", "",
              "Columns group puzzles by the hardest family the engine needs to solve them; *beyond* puzzles "
              "stall the engine (wings, chains, etc. are needed). Stage 3 = validator with up to 4 sampled "
              "retries per state (T=0.7). Stage 4 = greedy, no validator, the final grid must equal the solution.", ""]
    loop_runs = [("L0-warm-v2.validator", "warm-v2 · Stage 3"), ("L1-best.validator", "best arm · Stage 3"),
                 ("L1-best.free", "best arm · Stage 4"), ("L2-second.validator", "runner-up · Stage 3")]
    rows, state_rows = [], []
    for key, label in loop_runs:
        m = load(res / f"{key}.metrics.json")
        if not m:
            rows.append([label, "not run"] + [""] * 6)
            continue
        adapter = Path(m["adapter"]).name if m.get("adapter") else "base"
        bh = m["by_hardest_family"]
        rows.append([f"{label} ({adapter})"] + [
            f"{pct(bh[c]['solve_rate'])} ({bh[c]['solved']}/{bh[c]['puzzles']})" if bh[c]["puzzles"] else "—"
            for c in COLUMNS] + [pct(bh["overall"]["mean_progress"]), pct(bh["overall"]["first_attempt_sound_rate"], None, 2)])
        bs = m["by_state_family"]
        state_rows.append([f"{label} ({adapter})"] + [
            f"{pct(bs[f]['first_attempt_sound_rate'], None, 2)} (n={bs[f]['states']})" if f in bs else "—" for f in FAMILIES
        ] + [pct(m["stage4_projection"]["projected_56_step_solve_rate"], None, 2)])
    parts.append(table(["run"] + [f"solved · {c}" for c in COLUMNS] + ["mean progress", "first-try sound"], rows))
    parts += ["", "First-attempt soundness inside the loop, by the easiest family available in the visited state:", ""]
    parts.append(table(["run"] + [f"{f} states" for f in FAMILIES] + ["projected 56-step Stage 4"], state_rows)
                 if state_rows else "Not run.")

    out_md.write_text("\n".join(parts) + "\n", encoding="utf-8")

    # Copy the small, valuable files into git; predictions stay in artifacts/.
    keep = EXP / f"results{suffix}"
    keep.mkdir(exist_ok=True)
    for path in list(res.glob("*.metrics.json")) + list(res.glob("P0-probe.json")):
        shutil.copy2(path, keep / path.name)
    for arm in ARMS:
        m = ckpt / arm / "metrics.json"
        if m.exists():
            shutil.copy2(m, keep / f"{arm}.training.json")
    for name in ("jobs.json", "gpu.csv"):
        if (state / name).exists():
            shutil.copy2(state / name, keep / name)
    print(f"wrote {out_md.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
