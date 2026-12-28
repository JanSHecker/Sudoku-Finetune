"""Select the E11 continuation using generation on validation puzzles only."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

RATES = {"E11a": 1e-4, "E11b": 2e-4, "E11c": 4e-4}
SELECTION = "E11-selection.json"


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def select(ckpt: Path, res: Path, validation: Path, steps: int, pause: int, limit: int | None) -> dict:
    rows = [json.loads(line) for line in validation.read_text(encoding="utf-8").splitlines()][:limit]
    if not rows or any(r["split"] != "validation" or r["answer_format"] != "v4think" for r in rows):
        raise ValueError("Expected v4think validation rows only")
    hidden = sum(r["target_rule"] == "hidden_single" for r in rows)
    if limit is None and (len(rows), hidden) != (510, 135):
        raise ValueError("Unexpected validation split")
    digest = hashlib.sha256()
    for r in rows:
        digest.update(f"{r['id']}|{r['puzzle']}|{r['target_rule']}\n".encode())
    trials = []
    fingerprints = set()
    for name, rate in RATES.items():
        pilot = read(ckpt / name / "pilot.json")
        config = pilot["configuration"]
        checkpoint = ckpt / name / f"checkpoint-{pause}"
        state = read(checkpoint / "trainer_state.json")
        metrics = read(res / f"{name}.validation.metrics.json")
        fingerprints.add((pilot["dataset_fingerprint"], pilot["model_revision"], config["batch_size"],
                          config["gradient_accumulation"], config["warmup_steps"], config["seed"]))
        if (pilot["training"]["global_step"] != pause or state["global_step"] != pause
                or config["learning_rate"] != rate or config["pause_at_step"] != pause
                or state["max_steps"] != steps or config["max_steps"] != steps
                or config["lr_scheduler"] != "cosine" or pilot["validation"]["step"] != pause
                or Path(metrics["dataset"]) != validation or Path(metrics["adapter"]) != checkpoint
                or metrics["dataset_sha256"] != digest.hexdigest() or metrics["answer_format"] != "v4think"
                or metrics["model_revision"] != pilot["model_revision"] or metrics["model_id"] != pilot["model"]
                or metrics["overall"]["count"] != len(rows)
                or metrics["by_rule"].get("hidden_single", {}).get("count", 0) != hidden):
            raise ValueError(f"Inconsistent pilot, schedule or validation results for {name}")
        loss = pilot["validation"]["eval_loss"]
        stable = math.isfinite(loss) and all(
            math.isfinite(record[k]) for record in pilot["log_history"]
            for k in ("loss", "grad_norm", "eval_loss") if k in record
        )
        scores = [metrics["overall"]["sound_deduction_rate"],
                  metrics["by_rule"].get("hidden_single", {}).get("sound_deduction_rate", 0),
                  metrics["overall"]["evidence_correct_rate"]]
        if not all(isinstance(v, (int, float)) and 0 <= v <= 1 for v in scores):
            raise ValueError(f"Invalid rates for {name}")
        trials.append(dict(name=name, learning_rate=rate, stable=stable, eval_loss=loss if stable else None,
                           sound=scores[0], hidden=scores[1], evidence=scores[2]))
    if len(fingerprints) != 1:
        raise ValueError("Pilots used different training configurations or datasets")
    eligible = [t for t in trials if t["stable"]]
    if not eligible:
        raise ValueError("All E11 pilots were unstable")
    winner = max(eligible, key=lambda t: (t["sound"], t["hidden"], t["evidence"], -t["eval_loss"],
                                          t["name"] == "E11b", -t["learning_rate"]))
    return dict(winner=winner["name"], trials=trials, step=pause, validation_count=len(rows),
                hidden_count=hidden, dataset_sha256=digest.hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--res", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--pause", type=int, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    decision = select(**vars(args))
    dest = args.res / SELECTION
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(decision, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(dest)
    print(json.dumps(decision, indent=2))
