# Deduction-v4: runbook

From the local machine to results. Reasons are in [PLAN.md](PLAN.md). All
commands run from the repository root.

## 0. Local preparation (done 13 Dec 2026)

```bash
cd evaluation
python build_deduction_v4.py prepare --pool ../artifacts/datasets/pools/pool-2026121201.graded.jsonl \
  --exclude <every file in ../artifacts/datasets/deduction-v3/manifest.json "excluded_sources"> \
  --v3-dir ../artifacts/datasets/deduction-v3 --output-dir ../artifacts/datasets/deduction-v4
cd ..
```

It ran in 612 s and wrote `artifacts/datasets/deduction-v4/`:

- `path-states.jsonl`: 96,000 training plus 510 validation states;
- `bench-{natural,isolated}.{v3,v4,v4think}.jsonl`: the v3 B1/B2 states in every format;
- `bench-x3.jsonl`: 400 states for X3;
- `collect-loop.jsonl`: 1,000 training puzzles;
- `prepare-manifest.json`: plan, hashes and the leakage check, all 0.

`bench-x3.jsonl` was rebuilt afterwards with the conclusion-only prompt, using
`build_x3`; its manifest entry is updated.

CPU checks that passed:

* `python evaluation/test_deduction_format.py`: about 96k engine deductions round-trip in every format; corrupted evidence is caught.
* `python evaluation/test_sudoku_loop.py`:
  * the v3 checks, plus the v4 oracle solving exactly the engine-solvable puzzles with all evidence correct;
  * a miscopied scan lowers only the evidence score;
  * the majority vote works;
  * recorded states become training rows in every format.
* `python evaluation/test_sudoku_engine.py`, `test_sudoku_deduction_dataset.py`, `test_sudoku_eval.py`, `test_sudoku_openrouter.py`.
* The trainer renders all three formats. With thinking on, the prompt ends in `<think>\n` and the evidence stays in the training text (X4). For LFM3 (E11) the prompt ends in `<think>`; its template copies the answer verbatim, so the trainer passes the opening tag itself (checked on 2026-12-17 against both cached tokenizers; Qwen's text is unchanged). On a 3,000-row sample the longest row was 896 tokens (`--max-length` 1280).
* `python experiments/2026-12-deduction-v4/run_experiments.py --dry-run`: 36 jobs, including E11a/b/c, validation and selection. Dry runs skip GPU detection.
* `.venv-lfm3/Scripts/python.exe experiments/2026-12-deduction-v4/test_e11.py` on Windows verifies selection, scheduling and a bitwise CPU resume comparison with a tiny random model.

Not run locally: the GPU smoke test (`--smoke`). It runs on the instance first (step 4).

## 1. Pack

```bash
bash experiments/2026-12-deduction-v4/pack_for_vast.sh
```

This writes `vast-bundle-v4.tar.gz` (about 0.3 GB). Note its SHA-256.

## 2. Rent

The same as last session:
* 1× RTX 5090 32 GB, on-demand;
* PyTorch devel image with torch ≥ 2.7 / CUDA ≥ 12.8;
* disk ≥ 90 GB for models, data, optimizer states and packaging;
* reliability ≥ 99%.

**Ask before renting.**

Use SSH with the following Vast onstart command. This keeps the two
instance-scoped variables available to the stop timer and SSH launcher.
Do not source `/etc/environment` as a script. The image may set unquoted
CUDA requirements there. Never copy a personal Vast API key to the rental.

```bash
umask 077
printenv | grep -E '^CONTAINER_(ID|API_KEY)=' > /root/.vast-sudoku-env
chmod 600 /root/.vast-sudoku-env
if [ -f /workspace/Finetune/experiments/2026-12-deduction-v4/vast_onstart.sh ]; then
    bash /workspace/Finetune/experiments/2026-12-deduction-v4/vast_onstart.sh
fi
```

## 3. Upload and set up

```bash
scp -P <PORT> vast-bundle-v4.tar.gz root@<HOST>:/workspace/
ssh -p <PORT> root@<HOST>
cd /workspace && sha256sum vast-bundle-v4.tar.gz  # compare with local SHA-256
mkdir -p Finetune && tar xzf vast-bundle-v4.tar.gz -C Finetune && cd Finetune
set -eo pipefail
# Set BILLING_START to the rental start (Unix seconds), USD_PER_HOUR to the actual total rate.
bash experiments/2026-12-deduction-v4/budget_guard.sh "$BILLING_START" "$USD_PER_HOUR"
bash experiments/2026-12-deduction-v4/setup_vast.sh 2>&1 | tee setup.log
```

`setup_vast.sh` installs the pinned packages and the fast kernels, caches the
model, and checks a real forward and backward pass. It runs both CPU tests.
It also builds `.venv-lfm3` (transformers 5.20 plus the torch shim from v3) for E11
and checks one LFM3 forward and backward pass, then writes `state/SETUP_OK`.

The independent stop timer uses $8.50 of the $9 target for estimated running
charges. Check `state/guard.log` and `state/stop-epoch`. The timer reuses the
deadline across restarts. It requires the Vast instance credentials and a
working stop API. It cannot guarantee the invoice. Monitor total charges,
including upload, download and disk. Stop manually if setup or smoke fails.

## 4. Smoke test on the instance (about 10 minutes)

```bash
python experiments/2026-12-deduction-v4/run_experiments.py --smoke
```

The smoke test exercises every job type at tiny sizes:
* collection with recorded states, then D1 with its own `v4mix-smoke` file;
* E7 and E10, then all three E11 pilots in `.venv-lfm3` through step 3
  of 6, validation on 12 rows, selection and continuation to step 6;
* B1/B2, the three loop modes and the vote.

Its output goes to `*-smoke` folders. Only a successful run creates
`state-smoke/DONE`, which the launcher checks before starting training.

## 5. Start the queue

```bash
bash experiments/2026-12-deduction-v4/vast_onstart.sh
tail -f experiments/2026-12-deduction-v4/queue.log
```

X3 is diagnostic. D1 writes the validation split separately. E11a/b/c pause
at 1,500 of 6,000 steps. Inspect `artifacts/results/deduction-v4/E11-selection.json`
for the decision and `artifacts/checkpoints/deduction-v4/E11-lfm3-v4think/metrics.json`
for the final learning rate and resume path. Selection rules are in PLAN.md.
After a container restart run the launcher again. A continuation uses the
latest complete local checkpoint first, then the selected pilot. For a failed
job, inspect its log and use `run_experiments.py --retry-failed` with the same
instance credentials after correcting the cause. Never start overlapping queues.

## 6. Download, then stop or destroy

```bash
bash experiments/2026-12-deduction-v4/fetch_bundle.sh          # on the instance
scp -P <PORT> root@<HOST>:/workspace/Finetune/deduction-v4-results.tar.gz .
sha256sum deduction-v4-results.tar.gz                           # compare
```

The queue requests an instance stop on exit. If needed, briefly restart it
for retrieval and stop it immediately afterwards. **Destroy it only after the
download is verified, and only with the user's OK.**
