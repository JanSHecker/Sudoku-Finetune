"""Unattended job queue for the deduction-v4 GPU session.

The reasoning is in PLAN.md. In order:

1. **Own-state collection** (train lane, it blocks training): E1 runs the
   strict and lenient loops on 1000 *training* puzzles with
   ``--record-states``. Meanwhile the eval lane runs the diagnostics X1
   (E1 lenient loop on the 500 benchmark puzzles) and X3 (untrained Qwen with
   thinking off vs. on).
2. **Training data**: ``build_deduction_v4.py train-data`` labels the own
   states with the engine and writes the same rows in every answer format.
3. **Probe**, then the arms, one at a time by default (last session two
   parallel trainers reached only ~7.5 samples/s each vs 29.6 for E1 alone):
   E7 (v4 format), E10 (v4 evidence in the thinking block) and E11 (E10's
   format on LFM3-1.7B in ``.venv-lfm3``). E11 continues the best of
   three quarter-length pilots selected on the validation split.
4. **Evaluation** in the eval lane as soon as an arm is done: B1, B2, and the
   strict, lenient and free loops on all 500 benchmark puzzles. Then a
   majority-vote free loop (5 samples) on the arm with the most strict
   one-attempt solves.

Every job has a ``done`` file. Re-running skips finished jobs and resumes
training from the newest checkpoint.

Usage (from the repository root)::

    python experiments/2026-12-deduction-v4/run_experiments.py --dry-run
    python experiments/2026-12-deduction-v4/run_experiments.py [--train-lanes 2]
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

from e11_sweep import RATES, SELECTION, read

ROOT = Path(__file__).resolve().parents[2]
EXP = Path(__file__).resolve().parent
PY = sys.executable

DATA3 = Path("artifacts/datasets/deduction-v3")
DATA4 = Path("artifacts/datasets/deduction-v4")
CANDIDATE_LITE = Path("artifacts/checkpoints/representation/sudoku-representation-qwen3.5-2b-qlora-candidate-lite-v1")
E1 = Path("artifacts/checkpoints/deduction-v3/E1-hardmix-warm")
LOOP_PUZZLES = DATA3 / "bench-loop.jsonl"
QWEN = "Qwen/Qwen3.5-2B"
LFM3 = "LiquidAI/LFM3-1.7B"
# LFM3 needs transformers >= 5.12, so it runs in its own environment, which
# setup_vast.sh creates with --system-site-packages (only transformers differs).
LFM3_ENV = ROOT / ".venv-lfm3"


def python_for(model: str) -> str:
    if model != LFM3:
        return PY
    for candidate in (LFM3_ENV / "bin" / "python", LFM3_ENV / "Scripts" / "python.exe"):
        if candidate.exists():
            return str(candidate)
    raise FileNotFoundError(f"LFM3 environment missing: run setup_vast.sh (expected {LFM3_ENV})")


TRAIN_ROWS = 96_000
EFFECTIVE_BATCH = 32
EPOCHS = 2
TOTAL_STEPS = math.ceil(TRAIN_ROWS / EFFECTIVE_BATCH) * EPOCHS  # 6000
CURVE_EVERY = TOTAL_STEPS // 4
SAVE_EVERY = TOTAL_STEPS // 16
MAX_LENGTH = 1280  # v4 rows reach ~900 tokens; v3 rows ~680.
LANE_CAPACITY = {"train": 1, "eval": 1}
PARALLEL_TRAIN_BATCH = 16
NEW_TOKENS = {"v3": 320, "v4": 512, "v4think": 512}
LOOP_NEW_TOKENS = {"v3": 384, "v4": 512, "v4think": 512}

# Same states, rank and final steps. E11 tunes the peak learning rate.
# E7 vs E10: the thinking block (same model, same warm start).
# E10 vs E11: the model. LFM3 has no warm start (candidate-lite is a Qwen
# adapter), so E11 also differs from E10 by that (+1-3 points for Qwen in v3).
TRAIN_ARMS = {
    "E7-v4": {"format": "v4", "curve": True, "model": QWEN, "init": CANDIDATE_LITE},
    "E10-v4think": {"format": "v4think", "curve": False, "model": QWEN, "init": CANDIDATE_LITE},
    "E11-lfm3-v4think": {"format": "v4think", "curve": False, "model": LFM3, "init": None},
}
LOOP_MODES = {"strict": ("validator", 4), "lenient": ("lenient", 3), "free": ("free", 0)}


@dataclass
class Job:
    id: str
    lane: str
    argv: Callable[[], list[str]]
    done: Path
    deps: list[str] = field(default_factory=list)
    ready: list[Path] = field(default_factory=list)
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
    def __init__(self, smoke: bool, train_lanes: int, *, dry_run: bool = False):
        self.smoke = smoke
        suffix = "-smoke" if smoke else ""
        self.ckpt = Path(f"artifacts/checkpoints/deduction-v4{suffix}")
        self.res = Path(f"artifacts/results/deduction-v4{suffix}")
        self.state = EXP / f"state{suffix}"
        self.steps = 6 if smoke else TOTAL_STEPS
        self.save_every = 3 if smoke else SAVE_EVERY
        self.curve_every = 3 if smoke else CURVE_EVERY
        self.eval_limit = ["--limit", "12"] if smoke else []
        self.loop_limit = ["--limit", "1"] if smoke else []
        self.collect_limit = ["--limit", "2"] if smoke else []
        big = not dry_run and gpu_memory_gib() >= 60
        self.eval_batch = "8" if smoke else ("64" if big else "32")
        self.loop_batch = "16" if smoke else ("128" if big else "64")
        # Smoke data gets its own name so it never stands in for the real files.
        self.data_name = "v4mix-smoke" if smoke else "v4mix"
        self.arms = dict(TRAIN_ARMS)
        LANE_CAPACITY["train"] = train_lanes


def probe_settings(cfg: Config) -> dict:
    if cfg.smoke:
        return {"batch_size": 2, "gradient_checkpointing": True}
    return json.loads((cfg.res / "P0-probe.json").read_text(encoding="utf-8"))["chosen"]


def train_file(cfg: Config, fmt: str) -> Path:
    return DATA4 / f"train-{cfg.data_name}.{fmt}.jsonl"


def train_argv(cfg: Config, name: str, arm: dict) -> Callable[[], list[str]]:
    def build() -> list[str]:
        rate = RATES.get(name, 2e-4)
        extra = []
        if name in RATES:
            extra = ["--pause-at-step", str(cfg.curve_every)]
        elif arm["model"] == LFM3:
            winner = read(ROOT / cfg.res / SELECTION)["winner"]
            rate = RATES[winner]
            extra = ["--resume-from", str(cfg.ckpt / winner / f"checkpoint-{cfg.curve_every}")]
        if not arm["curve"]:
            extra += ["--save-total-limit", "2"]
        probe = probe_settings(cfg)
        batch = min(probe["batch_size"], EFFECTIVE_BATCH)
        if LANE_CAPACITY["train"] > 1 and not cfg.smoke:
            batch = min(batch, PARALLEL_TRAIN_BATCH)
            probe = dict(probe, gradient_checkpointing=True)
        argv = [
            python_for(arm["model"]), "train_sudoku.py", "run",
            "--model-id", arm["model"],
            "--input", str(train_file(cfg, arm["format"])),
            "--output-dir", str(cfg.ckpt / name),
            "--precision", "bf16",
            "--lora-rank", "128",
            "--epochs", str(EPOCHS),
            "--max-steps", str(cfg.steps),
            "--max-length", str(MAX_LENGTH),
            "--batch-size", str(batch),
            "--gradient-accumulation", str(max(1, EFFECTIVE_BATCH // batch)),
            "--learning-rate", str(rate),
            "--warmup-ratio", "0.03",
            "--lr-scheduler", "cosine",
            "--save-steps", str(cfg.save_every),
            "--eval-steps", str(cfg.curve_every // 2 or 1),
            "--dataloader-workers", "4",
            "--resume",
            "--answer-only-logits",
            *extra,
        ]
        if arm["init"] is not None:
            argv += ["--initial-adapter", str(arm["init"]), "--initial-adapter-mode", "merge"]
        if not probe["gradient_checkpointing"]:
            argv.append("--no-gradient-checkpointing")
        if cfg.smoke:
            argv += ["--max-train-rows", "64", "--max-validation-rows", "16"]
        return argv
    return build


def eval_argv(cfg: Config, adapter: Path | None, bench: Path, out: str, fmt: str,
              extra: list[str] = (), new_tokens: int | None = None, model: str = QWEN) -> Callable[[], list[str]]:
    def build() -> list[str]:
        argv = [
            python_for(model), "evaluation/evaluate_sudoku_deductions.py",
            "--model-id", model,
            "--dataset", str(bench),
            "--predictions", str(cfg.res / f"{out}.predictions.jsonl"),
            "--metrics", str(cfg.res / f"{out}.metrics.json"),
            "--precision", "bf16",
            "--batch-size", cfg.eval_batch,
            "--max-new-tokens", str(new_tokens or NEW_TOKENS.get(fmt, 320)),
            "--answer-format", fmt,
            "--resume",
            *cfg.eval_limit,
            *extra,
        ]
        if adapter is not None:
            argv += ["--adapter", str(adapter)]
        return argv
    return build


def loop_argv(cfg: Config, pick: Callable[[], tuple[Path, str, str]], mode: str, retries: int, out: str,
              puzzles: Path = LOOP_PUZZLES, limit: list[str] | None = None,
              extra: list[str] = ()) -> Callable[[], list[str]]:
    def build() -> list[str]:
        adapter, fmt, model = pick()
        return [
            python_for(model), "evaluation/evaluate_sudoku_loop.py",
            "--model-id", model,
            "--adapter", str(adapter),
            "--puzzles", str(puzzles),
            "--mode", mode,
            "--answer-format", fmt,
            "--predictions", str(cfg.res / f"{out}.predictions.jsonl"),
            "--metrics", str(cfg.res / f"{out}.metrics.json"),
            "--precision", "bf16",
            "--batch-size", cfg.loop_batch,
            "--max-new-tokens", str(LOOP_NEW_TOKENS[fmt]),
            "--retries", str(retries),
            "--temperature", "0.7",
            "--resume",
            *(cfg.loop_limit if limit is None else limit),
            *extra,
        ]
    return build


def strict_one_attempt_solves(cfg: Config, name: str) -> int:
    metrics = json.loads((cfg.res / f"{name}.loop-strict.metrics.json").read_text(encoding="utf-8"))
    return metrics["attempt_budgets"]["1"]["overall"]["solved"]


def sweep_jobs(cfg: Config, arm: dict, deps: list[str]) -> list[Job]:
    jobs = []
    validations = []
    validation = DATA4 / f"validation-{cfg.data_name}.v4think.jsonl"
    for name, rate in RATES.items():
        pilot = cfg.ckpt / name
        jobs.append(Job(name, "train", train_argv(cfg, name, arm), pilot / "pilot.json", deps=deps,
                        note=f"Peak LR {rate}, pause at {cfg.curve_every} of {cfg.steps}"))
        tag = f"{name}.validation"
        validations.append(tag)
        checkpoint = pilot / f"checkpoint-{cfg.curve_every}"
        jobs.append(Job(tag, "eval", eval_argv(cfg, checkpoint, validation, tag, "v4think", model=LFM3),
                        cfg.res / f"{tag}.metrics.json", deps=[name]))
    jobs.append(Job("E11-select", "train", lambda: [
        PY, str(EXP / "e11_sweep.py"), "--ckpt", str(cfg.ckpt), "--res", str(cfg.res),
        "--validation", str(validation), "--steps", str(cfg.steps), "--pause", str(cfg.curve_every),
        *cfg.eval_limit,
    ], cfg.res / SELECTION, deps=validations))
    return jobs


def build_jobs(cfg: Config) -> list[Job]:
    jobs: list[Job] = []
    res = cfg.res
    e1 = lambda: (E1, "v3", QWEN)  # noqa: E731

    # 1. Own-state collection (blocks training) and diagnostics (eval lane).
    collect = []
    for mode, retries in (("validator", 4), ("lenient", 3)):
        tag = f"C1-collect.{mode}"
        jobs.append(Job(tag, "train", loop_argv(cfg, e1, mode, retries, tag, puzzles=DATA4 / "collect-loop.jsonl",
                                                limit=cfg.collect_limit, extra=["--record-states"]),
                        res / f"{tag}.metrics.json", note="E1 on 1000 training puzzles; states are logged."))
        collect.append(tag)
    jobs.append(Job("X1-E1.loop-lenient", "eval", loop_argv(cfg, e1, "lenient", 3, "X1-E1.loop-lenient"),
                    res / "X1-E1.loop-lenient.metrics.json", note="Lenient loop on E1 (built, never run)."))
    for thinking, tokens in (("off", 160), ("on", 64 if cfg.smoke else 4096)):
        tag = f"X3-base.think-{thinking}"
        jobs.append(Job(tag, "eval", eval_argv(
            cfg, None, DATA4 / "bench-x3.jsonl", tag, "answer", new_tokens=tokens,
            extra=["--thinking", thinking, "--system-prompt-file", str(EXP / "x3-system-prompt.txt")]),
            res / f"{tag}.metrics.json", note="Untrained Qwen3.5-2B; does its own thinking help?"))

    # 2. Training data from the own states.
    data_done = DATA4 / f"train-{cfg.data_name}-manifest.json"
    jobs.append(Job("D1-train-data", "train", lambda: [
        PY, "evaluation/build_deduction_v4.py", "train-data", "--output-dir", str(DATA4), "--name", cfg.data_name,
        *[a for tag in collect for a in ("--own-states", str(res / f"{tag}.predictions.jsonl"))],
        *(["--rows", "640"] if cfg.smoke else [])],
        data_done, deps=collect, note="Own states labelled by the engine; every answer format."))

    # 3. Probe and training.
    if not cfg.smoke:
        jobs.append(Job("P0-probe", "train",
                        lambda: [PY, str(EXP / "probe_throughput.py"), "--input", str(train_file(cfg, "v4")),
                                 "--output", str(res / "P0-probe.json"), "--candidate-adapter", str(CANDIDATE_LITE),
                                 "--max-length", str(MAX_LENGTH)],
                        res / "P0-probe.json", deps=["D1-train-data"],
                        after=["X1-E1.loop-lenient", "X3-base.think-off", "X3-base.think-on"],
                        note="Fastest batch / checkpointing setting on the longest (v4) rows."))
    train_dep = ["D1-train-data"] if cfg.smoke else ["P0-probe"]
    strict_jobs = []
    for name, arm in cfg.arms.items():
        fmt, model = arm["format"], arm["model"]
        out_dir = cfg.ckpt / name
        deps = train_dep
        if model == LFM3:
            jobs.extend(sweep_jobs(cfg, arm, train_dep))
            deps = ["E11-select"]
        jobs.append(Job(name, "train", train_argv(cfg, name, arm), out_dir / "metrics.json", deps=deps,
                        note=json.dumps(arm, default=str)))
        for bench, file in (("B1", "bench-natural"), ("B2", "bench-isolated")):
            jobs.append(Job(f"{name}.{bench}", "eval", eval_argv(cfg, out_dir, DATA4 / f"{file}.{fmt}.jsonl",
                                                                 f"{name}.{bench}", fmt, model=model),
                            res / f"{name}.{bench}.metrics.json", deps=[name]))
        for label, (mode, retries) in LOOP_MODES.items():
            tag = f"{name}.loop-{label}"
            jobs.append(Job(tag, "eval", loop_argv(cfg, lambda d=out_dir, f=fmt, m=model: (d, f, m), mode, retries, tag),
                            res / f"{tag}.metrics.json", deps=[name], note=f"{mode} loop, all 500 puzzles."))
        strict_jobs.append(f"{name}.loop-strict")
        if arm["curve"]:
            for step in range(cfg.curve_every, cfg.steps, cfg.curve_every):
                checkpoint = out_dir / f"checkpoint-{step}"
                tag = f"{name}.ckpt{step}.B1"
                jobs.append(Job(tag, "eval", eval_argv(cfg, checkpoint, DATA4 / f"bench-natural.{fmt}.jsonl", tag, fmt, model=model),
                                res / f"{tag}.metrics.json", ready=[checkpoint / "trainer_state.json"]))

    # 4. Majority vote on the arm with the most strict one-attempt solves.
    def pick_best() -> tuple[Path, str, str]:
        scores = {}
        for name in cfg.arms:
            try:
                scores[name] = strict_one_attempt_solves(cfg, name)
            except (OSError, KeyError, ValueError):
                continue
        if not scores:
            raise RuntimeError("no strict loop results to choose from")
        best = max(scores, key=scores.get)
        return cfg.ckpt / best, cfg.arms[best]["format"], cfg.arms[best]["model"]

    jobs.append(Job("V1-best.loop-free-vote5", "eval",
                    loop_argv(cfg, pick_best, "free", 0, "V1-best.loop-free-vote5", extra=["--vote", "5"]),
                    res / "V1-best.loop-free-vote5.metrics.json", after=strict_jobs,
                    note="Stage 4 with a 5-sample majority vote (no outside check)."))
    return jobs


# ---------------------------------------------------------------- scheduler


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Scheduler:
    def __init__(self, cfg: Config, jobs: list[Job]):
        self.cfg = cfg
        self.jobs = {job.id: job for job in jobs}
        # Give ready pilot evaluations priority over long puzzle loops so
        # the training lane can resume the winner without an avoidable wait.
        self.order = sorted(self.jobs, key=lambda name: not name.endswith(".validation"))
        cfg.state.mkdir(parents=True, exist_ok=True)
        (ROOT / cfg.res).mkdir(parents=True, exist_ok=True)
        self.state_path = cfg.state / "jobs.json"
        self.state = json.loads(self.state_path.read_text(encoding="utf-8")) if self.state_path.exists() else {}
        self.running: dict[str, tuple[str, subprocess.Popen, object]] = {}
        self.stop_monitor = threading.Event()

    def save(self) -> None:
        temp = self.state_path.with_suffix(".tmp")
        temp.write_text(json.dumps(self.state, indent=2) + "\n", encoding="utf-8")
        temp.replace(self.state_path)

    def is_done(self, job_id: str) -> bool:
        return job_id not in self.running and (ROOT / self.jobs[job_id].done).exists()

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
                time.sleep(1 if self.cfg.smoke else 10)
        finally:
            self.stop_monitor.set()
        report = subprocess.run([PY, str(EXP / "collect_results.py")] + (["--smoke"] if self.cfg.smoke else []), cwd=ROOT)
        summary = {s: sum(1 for j in self.order if self.state.get(j, {}).get("status") == s or
                          (s == "done" and self.is_done(j))) for s in ("done", "failed", "skipped")}
        print(f"[{now()}] queue finished: {summary}", flush=True)
        if report.returncode or not all(self.is_done(j) and not self.failed(j) for j in self.order):
            raise SystemExit("Queue incomplete. Inspect jobs.json and logs before retrying.")
        (self.cfg.state / "DONE").write_text(json.dumps({"finished": now(), **summary}) + "\n", encoding="utf-8")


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
    parser.add_argument("--train-lanes", type=int, default=1, help="Concurrent training jobs.")
    parser.add_argument("--retry-failed", action="store_true", help="Clear failed/skipped marks before starting.")
    args = parser.parse_args()
    cfg = Config(args.smoke, args.train_lanes, dry_run=args.dry_run)
    jobs = build_jobs(cfg)
    if args.dry_run:
        for job in jobs:
            deps = ", ".join(job.deps + [f"~{a}" for a in job.after] + [str(p) for p in job.ready]) or "-"
            print(f"{job.lane:5}  {job.id:34}  after: {deps}")
        print(f"{len(jobs)} jobs; training steps per arm: {cfg.steps}; arms: {', '.join(cfg.arms)}")
        print(f"E11: {RATES}, pause at {cfg.curve_every}/{cfg.steps}, resume validation winner")
        return
    scheduler = Scheduler(cfg, jobs)
    if args.retry_failed:
        for entry in scheduler.state.values():
            if entry.get("status") in ("failed", "skipped"):
                entry["status"] = "retry"
        scheduler.save()
    try:
        scheduler.run()
    finally:
        if not cfg.smoke:
            stop_this_instance()


if __name__ == "__main__":
    main()
