# Deduction-v3: runbook

Step by step, from the local machine to results in the README. The reasoning
is in [PLAN.md](PLAN.md). All commands run from the repository root.

## 0. Local preparation (done 2026-12-12; repeat only to rebuild)

```bash
./sudoku-generator/target/release/sudoku-generator.exe --count 300000 --seed 2026121201 --threads 12 \
  --output artifacts/datasets/pools/pool-2026121201.tsv --metadata artifacts/datasets/pools/pool-2026121201.jsonl
python evaluation/grade_puzzles.py --input artifacts/datasets/pools/pool-2026121201.jsonl \
  --output artifacts/datasets/pools/pool-2026121201.graded.jsonl --workers 12
cd evaluation
python build_deduction_v3.py --pool ../artifacts/datasets/pools/pool-2026121201.graded.jsonl \
  --exclude <every older dataset JSONL, see manifest.json "excluded_sources"> \
  --output-dir ../artifacts/datasets/deduction-v3 \
  --train-variant hardmix:single=0.45,subset=0.25,locked=0.18,fish=0.12:64000 \
  --train-variant natural:natural:64000 --workers 12
cd ..
```

Checks that passed locally:

* `python evaluation/test_sudoku_engine.py`: the engine matches all 21,495 trace states.
* `python evaluation/test_sudoku_loop.py`: an oracle solves exactly the engine-solvable puzzles in Stage 3 mode.
* `python experiments/2026-12-deduction-v3/run_experiments.py --smoke`: the whole queue end to end on the RTX 4070 (tiny sizes).

## 1. Pack

```bash
bash experiments/2026-12-deduction-v3/pack_for_vast.sh
```

This writes `vast-bundle.tar.gz` with the code, datasets, old benchmark and
the two adapters. Note its SHA-256.

## 2. Rent

On vast.ai, filter for:

* GPU: **1× RTX 5090 32 GB** (best value; see PLAN.md §7). Fallback:
  A100 80 GB, which needs no kernel compilation. H100 and H200 work but cost
  more per experiment.
* Template: a PyTorch **devel** image with **torch ≥ 2.7 and CUDA ≥ 12.8**.
  Blackwell needs this, and the devel image provides nvcc in case
  causal-conv1d has to compile. On an A100, any PyTorch image with
  CUDA ≥ 12.4 works.
* Disk: **≥ 80 GB** (model cache ≈ 5 GB, checkpoints ≈ 10–20 GB, predictions ≈ 2 GB).
* Reliability ≥ 99%. Use **on-demand**, not interruptible. The queue does
  resume after interruption, but a preempted instance also stops the clock
  on the evaluation lane.
* At least 8 vCPUs and 32 GB RAM. Data loading is light; everything heavy
  on the CPU side was done locally.

## 3. Upload and set up

```bash
scp -P <PORT> vast-bundle.tar.gz root@<HOST>:/workspace/
ssh -p <PORT> root@<HOST>
cd /workspace && mkdir -p Finetune && tar xzf vast-bundle.tar.gz -C Finetune && cd Finetune
bash experiments/2026-12-deduction-v3/setup_vast.sh 2>&1 | tee setup.log
```

`setup_vast.sh` installs the pinned packages and the fast linear-attention
kernels, caches the base model and runs the CPU checks. It **stops with an
error** in two cases:

* The torch build has no kernels for the GPU. On a 5090 this means torch
  < 2.7 or CUDA < 12.8: pick another template or upgrade torch, as the
  error message says.
* Qwen3.5's fast path is not active, or a real forward + backward pass
  fails on the GPU.

`ALLOW_SLOW_PATH=1 bash ...` continues anyway, but training is then several
times slower. Check P0's samples/s against the budget (step 5).

## 4. Run

```bash
tmux new -s v3
python experiments/2026-12-deduction-v3/run_experiments.py 2>&1 | tee -a experiments/2026-12-deduction-v3/queue.log
# detach: Ctrl-b d    reattach: tmux attach -t v3
```

If anything stops (SSH drop, reboot, crash), run the same command again.
Finished jobs are skipped and training resumes from its newest checkpoint.
After fixing a failed job: add `--retry-failed`.

## 5. Watch

```bash
tail -f experiments/2026-12-deduction-v3/queue.log                 # job starts/ends
tail -f experiments/2026-12-deduction-v3/state/logs/<job>.log      # one job
tail -3 experiments/2026-12-deduction-v3/state/gpu.csv             # utilisation, memory, which jobs
python experiments/2026-12-deduction-v3/collect_results.py && less experiments/2026-12-deduction-v3/RESULTS.md
```

**Budget check after P0** (about 10 minutes in): read
`artifacts/results/deduction-v3/P0-probe.json`. Per-arm hours ≈ 128,000 /
chosen samples_per_second / 3600. If 5 arms will not fit the budget,
remove the E4 entry, then E5, from `TRAIN_ARMS` in `run_experiments.py`
before they start. The queue reads the file only at launch, so restart it;
finished work is kept.

## 6. Fetch and shut down

```bash
bash experiments/2026-12-deduction-v3/fetch_bundle.sh            # on the instance
scp -P <PORT> root@<HOST>:/workspace/Finetune/deduction-v3-results.tar.gz .   # locally
tar xzf deduction-v3-results.tar.gz                              # locally, at the repo root
```

Verify the SHA-256, open `RESULTS.md` locally, **then destroy the instance**
(stopped instances still bill for storage).

## 7. Document

1. Add a dated history entry to `README.md` for each experiment (per
   `Agent.md`: never overwrite earlier entries). Include the exact numbers
   from `RESULTS.md`, the dataset SHA-256s from `manifest.json`, runtimes,
   cost, and the verdict on each decision rule in PLAN.md §5.
2. Update the progress site (`site/index.html`): the Stage 2 table gets
   B1/B2 rows, Stage 3/4 gets the loop results, and the stage meters move.
3. Commit `experiments/2026-12-deduction-v3/` (RESULTS.md and `results/`,
   which holds every metrics JSON, the probe, the job log and the GPU
   trace).
