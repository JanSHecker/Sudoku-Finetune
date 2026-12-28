"""Unattended job queue for the deduction-v3 GPU session.

Two lanes share one GPU:

* ``train`` runs up to ``LANE_CAPACITY["train"]`` training jobs at a time.
  Measured on the RTX 5090: one trainer is bound by Python kernel dispatch
  (one CPU core at 100 %, GPU busy ~50 %), so two concurrent arms raise
  throughput. With two trainers each uses per-device batch 16 with gradient
  checkpointing (about 10 GB; same effective batch 32 via accumulation);
  with one, the batch comes from the throughput probe (job P0).
* ``eval`` runs one evaluation at a time, concurrently with training. HF
  generation is latency-bound and leaves most of the GPU's compute idle, so
  overlapping it with training raises total utilisation. Intermediate
  checkpoints are evaluated as soon as they are written, while the run that
  produced them is still training.

Every job has a ``done`` file (its metrics JSON). Re-running this script
skips finished jobs and resumes training from the newest checkpoint, so a
preempted or rebooted instance loses at most one checkpoint interval. GPU
utilisation and memory are sampled every 15 s into ``state/gpu.csv`` and
summarised in the results report, which is regenerated at the end.

Usage (from the repository root)::

    python experiments/2026-12-deduction-v3/run_experiments.py --dry-run
    python experiments/2026-12-deduction-v3/run_experiments.py
    python experiments/2026-12-deduction-v3/run_experiments.py --smoke   # tiny local end-to-end test
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[2]
EXP = Path(__file__).resolve().parent
PY = sys.executable

DATA = Path("artifacts/datasets/deduction-v3")
OLD_BENCH = Path("artifacts/datasets/validation/deduction/sudoku-deduction-benchmark-v2.jsonl")
CANDIDATE_LITE = Path("artifacts/checkpoints/representation/sudoku-representation-qwen3.5-2b-qlora-candidate-lite-v1")
WARM_V2 = Path("artifacts/checkpoints/deduction/sudoku-deduction-qwen3.5-2b-qlora-warm-v2")

QWEN = "Qwen/Qwen3.5-2B"
LFM3 = "LiquidAI/LFM3-1.7B"
# LFM3 needs transformers >= 5.12, so it runs in its own environment, which
# setup_vast.sh creates with only transformers changed. The Qwen arms keep
# the verified versions.
LFM3_ENV = ROOT / ".venv-lfm3"


def env_python(model: str) -> str:
    if model != LFM3:
        return PY
    for candidate in (LFM3_ENV / "bin" / "python", LFM3_ENV / "Scripts" / "python.exe"):
        if candidate.exists():
            return str(candidate)
    raise FileNotFoundError(f"LFM3 environment missing: run setup_vast.sh (expected {LFM3_ENV})")


TRAIN_ROWS = 64_000
EFFECTIVE_BATCH = 32
LANE_CAPACITY = {"train": 2, "eval": 1}  # concurrent jobs per lane (see module docstring)
PARALLEL_TRAIN_BATCH = 16
EPOCHS = 2
TOTAL_STEPS = math.ceil(TRAIN_ROWS / EFFECTIVE_BATCH) * EPOCHS  # 4000
CURVE_EVERY = TOTAL_STEPS // 4  # Checkpoints at 25/50/75% feed the learning curve.
# Resumable checkpoints are written more often than the curve needs: on an
# interruptible instance a pause loses at most this many steps (1/16 of an arm;
# halved from 1/8 after the first mid-training preemption lost ~450 steps).
SAVE_EVERY = TOTAL_STEPS // 16

# Training arms. See PLAN.md for the hypothesis each one tests.
TRAIN_ARMS = {
    "E1-hardmix-warm": {"data": "train-hardmix.jsonl", "init": "merge", "rank": 32, "precision": "bf16",
                        "curve": True},
    "E3-natural-warm": {"data": "train-natural.jsonl", "init": "merge", "rank": 32, "precision": "bf16",
                        "curve": True},
    "E2-hardmix-base": {"data": "train-hardmix.jsonl", "init": None, "rank": 32, "precision": "bf16",
                        "curve": True},
    # Same recipe as E2 with a different model: E6 vs E2 is a pure model comparison.
    # No reading warm start exists for LFM3 (candidate-lite is a Qwen adapter).
    "E6-lfm3-hardmix-base": {"data": "train-hardmix.jsonl", "init": None, "rank": 32, "precision": "bf16",
                             "curve": True, "model": LFM3},
    "E5-hardmix-base-4bit": {"data": "train-hardmix.jsonl", "init": None, "rank": 32, "precision": "4bit",
                             "curve": False},
    "E4-hardmix-warm-r128": {"data": "train-hardmix.jsonl", "init": "merge", "rank": 128, "precision": "bf16",
                             "curve": False},
}
BENCHES = {
    "B1": DATA / "bench-natural.jsonl",
    "B2": DATA / "bench-isolated.jsonl",
    "V2": OLD_BENCH,
}


@dataclass
class Job:
    id: str
    lane: str
    argv: Callable[[], list[str]]
    done: Path
    deps: list[str] = field(default_factory=list)
    ready: list[Path] = field(default_factory=list)
    # Wait until each of these has finished, successfully or not.
    after: list[str] = field(default_factory=list)
    note: str = ""


def gpu_memory_gib() -> float:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return float(out.splitlines()[0]) / 1024
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return 0.0


class Config:
    def __init__(self, smoke: bool):
        self.smoke = smoke
        suffix = "-smoke" if smoke else ""
        self.ckpt = Path(f"artifacts/checkpoints/deduction-v3{suffix}")
        self.res = Path(f"artifacts/results/deduction-v3{suffix}")
        self.state = EXP / f"state{suffix}"
        self.steps = 6 if smoke else TOTAL_STEPS
        self.save_every = 3 if smoke else SAVE_EVERY
        self.curve_every = 3 if smoke else CURVE_EVERY
        self.eval_limit = ["--limit", "12"] if smoke else []
        self.loop_limit_small = ["--limit", "1"] if smoke else ["--limit", "40"]
        self.loop_limit_full = ["--limit", "1"] if smoke else []
        # Evaluation shares the card with training: scale its batch to the
        # memory left over (~28% of the card after the probe's training budget).
        big = gpu_memory_gib() >= 60
        self.eval_batch = "8" if smoke else ("64" if big else "32")
        self.loop_batch = "16" if smoke else ("128" if big else "64")


def probe_settings(cfg: Config) -> dict:
    if cfg.smoke:
        return {"batch_size": 2, "gradient_checkpointing": True}
    return json.loads((cfg.res / "P0-probe.json").read_text(encoding="utf-8"))["chosen"]


def train_argv(cfg: Config, name: str, arm: dict) -> Callable[[], list[str]]:
    def build() -> list[str]:
        probe = probe_settings(cfg)
        batch = min(probe["batch_size"], EFFECTIVE_BATCH)
        if LANE_CAPACITY["train"] > 1 and not cfg.smoke:
            # Two trainers plus an evaluation must share the card: batch 16
            # with checkpointing peaked at 9.8 GB in the probe (rank 128).
            batch = min(batch, PARALLEL_TRAIN_BATCH)
            probe = dict(probe, gradient_checkpointing=True)
        model = arm.get("model", QWEN)
        argv = [
            env_python(model), "train_sudoku.py", "run",
            "--model-id", model,
            "--input", str(DATA / arm["data"]),
            "--output-dir", str(cfg.ckpt / name),
            "--precision", arm["precision"],
            "--lora-rank", str(arm["rank"]),
            "--epochs", str(EPOCHS),
            "--max-steps", str(cfg.steps),
            "--batch-size", str(batch),
            "--gradient-accumulation", str(max(1, EFFECTIVE_BATCH // batch)),
            "--learning-rate", "2e-4",
            "--warmup-ratio", "0.03",
            "--lr-scheduler", "cosine",
            "--save-steps", str(cfg.save_every),
            "--eval-steps", str(cfg.curve_every // 2 or 1),
            "--dataloader-workers", "4",
            "--resume",
            # Same loss; only completion positions are projected to the vocabulary.
            "--answer-only-logits",
        ]
        if not probe["gradient_checkpointing"]:
            argv.append("--no-gradient-checkpointing")
        if arm["init"] == "merge":
            argv += ["--initial-adapter", str(CANDIDATE_LITE), "--initial-adapter-mode", "merge"]
        if cfg.smoke:
            argv += ["--max-train-rows", "64", "--max-validation-rows", "16"]
        return argv
    return build


def eval_argv(cfg: Config, adapter: Path | None, precision: str, bench: Path, out: str,
              model: str = QWEN) -> Callable[[], list[str]]:
    def build() -> list[str]:
        argv = [
            env_python(model), "evaluation/evaluate_sudoku_deductions.py",
            "--model-id", model,
            "--dataset", str(bench),
            "--predictions", str(cfg.res / f"{out}.predictions.jsonl"),
            "--metrics", str(cfg.res / f"{out}.metrics.json"),
            "--precision", precision,
            "--batch-size", cfg.eval_batch,
            "--max-new-tokens", "320",
            "--resume",
            *cfg.eval_limit,
        ]
        if adapter is not None:
            argv += ["--adapter", str(adapter)]
        return argv
    return build


def best_arm(cfg: Config, exclude: str | None = None) -> str:
    """Arm with the highest first-try soundness on B1 (the Stage 4 predictor)."""
    scores = {}
    for name in TRAIN_ARMS:
        path = cfg.res / f"{name}.B1.metrics.json"
        if path.exists() and name != exclude:
            scores[name] = json.loads(path.read_text(encoding="utf-8"))["overall"]["sound_deduction_rate"]
    if not scores:
        raise RuntimeError("no B1 results to choose from")
    return max(scores, key=scores.get)


def loop_argv(cfg: Config, pick: Callable[[], tuple[Path | None, str, str]], mode: str, out: str,
              limit: list[str]) -> Callable[[], list[str]]:
    def build() -> list[str]:
        adapter, precision, model = pick()
        argv = [
            env_python(model), "evaluation/evaluate_sudoku_loop.py",
            "--model-id", model,
            "--puzzles", str(DATA / "bench-loop.jsonl"),
            "--mode", mode,
            "--predictions", str(cfg.res / f"{out}.predictions.jsonl"),
            "--metrics", str(cfg.res / f"{out}.metrics.json"),
            "--precision", precision,
            "--batch-size", cfg.loop_batch,
            "--retries", "4",
            "--temperature", "0.7",
            "--resume",
            *limit,
        ]
        if adapter is not None:
            argv += ["--adapter", str(adapter)]
        return argv
    return build


def build_jobs(cfg: Config) -> list[Job]:
    jobs: list[Job] = []
    res = cfg.res
    if not cfg.smoke:
        jobs.append(Job(
            "P0-probe", "train",
            lambda: [PY, str(EXP / "probe_throughput.py"), "--input", str(DATA / "train-hardmix.jsonl"),
                     "--output", str(res / "P0-probe.json"), "--candidate-adapter", str(CANDIDATE_LITE)],
            res / "P0-probe.json", note="Pick the fastest batch / checkpointing setting that fits."))

    # Baselines run in the eval lane as soon as the probe is done, before any
    # training finishes. They wait for the probe so its memory and speed
    # measurement is not distorted by a concurrent evaluation.
    probe_wait = [] if cfg.smoke else ["P0-probe"]
    for bench in ("B1", "B2", "V2"):
        jobs.append(Job(f"E0-base.{bench}", "eval", eval_argv(cfg, None, "bf16", BENCHES[bench], f"E0-base.{bench}"),
                        res / f"E0-base.{bench}.metrics.json", after=probe_wait, note="Untrained Qwen3.5-2B."))
        jobs.append(Job(f"E0-warm-v2.{bench}", "eval",
                        eval_argv(cfg, WARM_V2, "4bit", BENCHES[bench], f"E0-warm-v2.{bench}"),
                        res / f"E0-warm-v2.{bench}.metrics.json", after=probe_wait,
                        note="Previous best deduction adapter (QLoRA)."))
        jobs.append(Job(f"E0-lfm3.{bench}", "eval",
                        eval_argv(cfg, None, "bf16", BENCHES[bench], f"E0-lfm3.{bench}", model=LFM3),
                        res / f"E0-lfm3.{bench}.metrics.json", after=probe_wait, note="Untrained LFM3-1.7B."))
    jobs.append(Job("L0-warm-v2.validator", "eval",
                    loop_argv(cfg, lambda: (WARM_V2, "4bit", QWEN), "validator", "L0-warm-v2.validator",
                              ["--limit", "1"] if cfg.smoke else ["--limit", "20"]),
                    res / "L0-warm-v2.validator.metrics.json", after=probe_wait, note="Stage 3 baseline."))

    probe_dep = [] if cfg.smoke else ["P0-probe"]
    for name, arm in TRAIN_ARMS.items():
        out_dir = cfg.ckpt / name
        # The train lane already runs arms one at a time, in this order; a
        # failed arm must not block the others.
        jobs.append(Job(name, "train", train_argv(cfg, name, arm), out_dir / "metrics.json",
                        deps=probe_dep, note=json.dumps(arm)))
        for bench in ("B1", "B2", "V2"):
            jobs.append(Job(f"{name}.{bench}", "eval", eval_argv(cfg, out_dir, arm["precision"], BENCHES[bench],
                                                                 f"{name}.{bench}", arm.get("model", QWEN)),
                            res / f"{name}.{bench}.metrics.json", deps=[name]))
        if arm["curve"]:
            for step in range(cfg.curve_every, cfg.steps, cfg.curve_every):
                checkpoint = out_dir / f"checkpoint-{step}"
                for bench in ("B1", "B2"):
                    tag = f"{name}.ckpt{step}.{bench}"
                    # Ready as soon as the checkpoint is fully written, while training continues.
                    jobs.append(Job(tag, "eval", eval_argv(cfg, checkpoint, arm["precision"], BENCHES[bench], tag,
                                                           arm.get("model", QWEN)),
                                    res / f"{tag}.metrics.json", ready=[checkpoint / "trainer_state.json"]))

    b1_jobs = [f"{name}.B1" for name in TRAIN_ARMS]

    def pick(name: str) -> tuple[Path, str, str]:
        arm = TRAIN_ARMS[name]
        return cfg.ckpt / name, arm["precision"], arm.get("model", QWEN)

    def pick_best() -> tuple[Path, str, str]:
        return pick(best_arm(cfg))

    def pick_second() -> tuple[Path, str, str]:
        return pick(best_arm(cfg, exclude=best_arm(cfg)))

    jobs += [
        Job("L1-best.validator", "eval", loop_argv(cfg, pick_best, "validator", "L1-best.validator", cfg.loop_limit_full),
            res / "L1-best.validator.metrics.json", after=b1_jobs, note="Stage 3, all 500 loop puzzles."),
        Job("L1-best.free", "eval", loop_argv(cfg, pick_best, "free", "L1-best.free", cfg.loop_limit_full),
            res / "L1-best.free.metrics.json", after=b1_jobs, note="Stage 4, all 500 loop puzzles."),
        Job("L2-second.validator", "eval",
            loop_argv(cfg, pick_second, "validator", "L2-second.validator", cfg.loop_limit_small),
            res / "L2-second.validator.metrics.json", after=b1_jobs, note="Stage 3 on the runner-up, 40 per column."),
    ]
    return jobs


# ---------------------------------------------------------------- scheduler


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Scheduler:
    def __init__(self, cfg: Config, jobs: list[Job]):
        self.cfg = cfg
        self.jobs = {job.id: job for job in jobs}
        self.order = [job.id for job in jobs]
        cfg.state.mkdir(parents=True, exist_ok=True)
        (ROOT / cfg.res).mkdir(parents=True, exist_ok=True)
        self.state_path = cfg.state / "jobs.json"
        self.state = json.loads(self.state_path.read_text(encoding="utf-8")) if self.state_path.exists() else {}
        self.running: dict[str, tuple[str, subprocess.Popen, object]] = {}
        self.stop_monitor = threading.Event()

    def save(self) -> None:
        self.state_path.write_text(json.dumps(self.state, indent=2) + "\n", encoding="utf-8")

    def is_done(self, job_id: str) -> bool:
        return (ROOT / self.jobs[job_id].done).exists()

    def failed(self, job_id: str) -> bool:
        return self.state.get(job_id, {}).get("status") in ("failed", "skipped")

    def ready(self, job: Job) -> bool:
        if self.is_done(job.id) or self.failed(job.id) or job.id in self.running:
            return False
        if any(not self.is_done(dep) for dep in job.deps):
            return False
        if any(not (self.is_done(dep) or self.failed(dep)) for dep in job.after):
            return False
        return all((ROOT / path).exists() for path in job.ready)

    def blocked_forever(self, job: Job) -> bool:
        return any(self.failed(dep) for dep in job.deps)

    def start(self, job: Job) -> None:
        argv = job.argv()
        log_path = self.cfg.state / "logs" / f"{job.id}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log = log_path.open("a", encoding="utf-8")
        log.write(f"\n==== {now()} {' '.join(argv)}\n")
        log.flush()
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
                   TOKENIZERS_PARALLELISM="false")
        proc = subprocess.Popen(argv, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env)
        self.running[job.id] = (job.lane, proc, log)
        entry = self.state.setdefault(job.id, {})
        entry.update({"status": "running", "lane": job.lane, "argv": argv, "log": str(log_path.relative_to(ROOT)),
                      "note": job.note})
        entry.setdefault("attempts", 0)
        entry["attempts"] += 1
        entry["started"] = now()
        self.save()
        print(f"[{now()}] start {job.id} ({job.lane})", flush=True)

    def reap(self) -> None:
        for job_id, (lane, proc, log) in list(self.running.items()):
            code = proc.poll()
            if code is None:
                continue
            log.close()
            del self.running[job_id]
            entry = self.state[job_id]
            entry["finished"] = now()
            entry["returncode"] = code
            entry["status"] = "done" if code == 0 and self.is_done(job_id) else "failed"
            if entry["status"] == "failed":
                # One automatic retry (training resumes from its last
                # checkpoint): transient CUDA errors after a container restart
                # must not need an operator.
                entry["failures"] = entry.get("failures", 0) + 1
                if entry["failures"] < 2:
                    entry["status"] = "retry"
            self.save()
            print(f"[{now()}] {'failed (will retry)' if entry['status'] == 'retry' else entry['status']} "
                  f"{job_id} (exit {code})", flush=True)

    def monitor_gpu(self) -> None:
        path = self.cfg.state / "gpu.csv"
        new = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            if new:
                writer.writerow(["time", "util_percent", "memory_used_mib", "memory_total_mib", "power_w",
                                 "train_job", "eval_job"])
            while not self.stop_monitor.wait(15):
                try:
                    out = subprocess.run(
                        ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw",
                         "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
                    util, used, total, power = [x.strip() for x in out.splitlines()[0].split(",")]
                except (OSError, subprocess.SubprocessError, ValueError, IndexError):
                    continue
                lanes: dict[str, list[str]] = {}
                for job_id, (lane, _, _) in self.running.items():
                    lanes.setdefault(lane, []).append(job_id)
                writer.writerow([now(), util, used, total, power,
                                 "+".join(lanes.get("train", [])), "+".join(lanes.get("eval", []))])
                stream.flush()

    def run(self) -> None:
        if shutil.which("nvidia-smi"):
            threading.Thread(target=self.monitor_gpu, daemon=True).start()
        try:
            while True:
                self.reap()
                for job_id in self.order:
                    job = self.jobs[job_id]
                    if not self.is_done(job_id) and not self.failed(job_id) and self.blocked_forever(job):
                        self.state.setdefault(job_id, {})["status"] = "skipped"
                        self.save()
                        print(f"[{now()}] skip {job_id}: a dependency failed", flush=True)
                busy: dict[str, int] = {}
                for lane, _, _ in self.running.values():
                    busy[lane] = busy.get(lane, 0) + 1
                for job_id in self.order:
                    job = self.jobs[job_id]
                    capacity = 1 if job.id == "P0-probe" or self.cfg.smoke else LANE_CAPACITY[job.lane]
                    if busy.get(job.lane, 0) < capacity and self.ready(job):
                        self.start(job)
                        busy[job.lane] = busy.get(job.lane, 0) + 1
                pending = [j for j in self.order if not self.is_done(j) and not self.failed(j)]
                if not pending and not self.running:
                    break
                if not self.running and not any(self.ready(self.jobs[j]) for j in pending):
                    print(f"[{now()}] nothing can run; waiting jobs: {pending}", flush=True)
                    break
                time.sleep(10)
        finally:
            self.stop_monitor.set()
        subprocess.run([PY, str(EXP / "collect_results.py")] + (["--smoke"] if self.cfg.smoke else []), cwd=ROOT)
        summary = {s: sum(1 for j in self.order if self.state.get(j, {}).get("status") == s or
                          (s == "done" and self.is_done(j))) for s in ("done", "failed", "skipped")}
        (self.cfg.state / "DONE").write_text(json.dumps({"finished": now(), **summary}) + "\n", encoding="utf-8")
        print(f"[{now()}] queue finished: {summary}", flush=True)
        if not self.cfg.smoke:
            stop_this_instance()


def stop_this_instance() -> None:
    """Stop the vast.ai instance so GPU billing ends; disk and results are kept."""
    container, key = os.environ.get("CONTAINER_ID"), os.environ.get("CONTAINER_API_KEY")
    if not (container and key and shutil.which("vastai")):
        print(f"[{now()}] not on vast.ai (or no CLI); leaving the machine running", flush=True)
        return
    result = subprocess.run(["vastai", "stop", "instance", container, "--api-key", key],
                            capture_output=True, text=True)
    print(f"[{now()}] stop instance {container}: exit {result.returncode} {result.stdout.strip()[:200]}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", action="store_true", help="Tiny end-to-end run into separate *-smoke folders.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--retry-failed", action="store_true", help="Clear failed/skipped marks before starting.")
    args = parser.parse_args()
    cfg = Config(args.smoke)
    jobs = build_jobs(cfg)
    if args.dry_run:
        for job in jobs:
            deps = ", ".join(job.deps + [f"~{a}" for a in job.after] + [str(p) for p in job.ready]) or "-"
            print(f"{job.lane:5}  {job.id:38}  after: {deps}")
        print(f"{len(jobs)} jobs; training steps per arm: {cfg.steps}")
        return
    scheduler = Scheduler(cfg, jobs)
    if args.retry_failed:
        for entry in scheduler.state.values():
            if entry.get("status") in ("failed", "skipped"):
                entry["status"] = "retry"
        scheduler.save()
    scheduler.run()


if __name__ == "__main__":
    main()
