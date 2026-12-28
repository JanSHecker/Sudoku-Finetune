# Deduction-v3: experiment plan

Prepared 2026-12-12 for one rented GPU session on vast.ai. This file holds
the reasoning, written before any result exists. [RESULTS.md](RESULTS.md) is
generated from the metrics afterwards. The interpretation goes into the
README history, per `Agent.md`.

## 1. Where we are

| Stage | Task | Best so far |
|---|---|---|
| 1 | Read the board (cell, coordinates, units, peers, candidates) | 98.4% (v2 + candidate-lite) |
| 2 | One sound deduction from a state | 0.91% sound (warm-start v2), benchmark-v2 |
| 3 | Loop with validator, solve whole puzzles | not attempted |
| 4 | Loop without validator | not attempted |

The model can read the board. It can't yet produce a deduction. Stages 2, 3
and 4 are the same task, "given a state, return one sound deduction":
Stage 3 repeats it with a validator and retries, and Stage 4 repeats it with
no safety net. This session trains for that task directly on solve-path
states, then measures all three stages.

## 2. What went wrong before, and why fish stays in

We had considered dropping fish from training ("point 3"). The data shows
the problem was the benchmark, not fish. Fish stays in, and both the
training data and the benchmark are rebuilt so that fish is measured
properly.

**The benchmark could not measure techniques.** Benchmark-v2 labels each row
by its target rule but accepts *any* sound deduction. On 99% of its
"subset" rows, 96% of "locked" rows and 99% of "fish" rows, a single was
also available. A model that only knows singles therefore scores almost the
same in every column. The per-family columns on the progress site measure
singles, not subsets, locked candidates or fish.

**The training targets were inconsistent.** The old training set contained
fish targets (and subset and locked targets) on boards where a single was
also available: 95–100% of such rows. The same kind of board sometimes
required a single and sometimes a fish, with nothing in the input to say
which. The model cannot learn a function that isn't one.

**The fix:**

1. *Canonical targets.* Every target is the engine's canonical easiest
   deduction: lowest family, then smallest size, then naked before hidden,
   then lowest cell. The target is a deterministic function of the state.
2. *Technique-isolated sampling.* A training or benchmark state counts as
   "fish" only if fish is the easiest family available, so no single,
   subset or locked candidate exists. The canonical target there is a fish,
   and a sound answer on such a state is necessarily a fish.
3. *Enough fish.* Fish-requiring puzzles are rare: 0.2% of generated puzzles
   (586 of 300,000), and the generator's difficulty score barely predicts
   them. States where fish is the easiest move also occur inside puzzles
   that later stall beyond the engine, which gives 12,385 such states in
   the 300k pool. That is enough for about 7,700 training rows and a
   250-row fish benchmark without reusing test puzzles.

## 3. Data (built locally before the rental)

| Step | Tool | Result |
|---|---|---|
| Generate 300,000 puzzles | `sudoku-generator --count 300000 --seed 2026121201` | ~60 s |
| Grade by easiest-first solve path | `evaluation/grade_puzzles.py` (12 workers, each step checked against the solution) | 1,302 s |
| Build training sets and benchmarks | `evaluation/build_deduction_v3.py` (seed 20261212) | 445 s; no shortages, no symmetry fill needed, leakage check 0/0/0/0 |

Built files (`artifacts/datasets/deduction-v3/`, the full hashes are in `manifest.json`):

| File | Rows | Puzzles | Composition | SHA-256 (prefix) |
|---|---|---|---|---|
| `train-hardmix.jsonl` | 64,000 train + 511 val | 58,250 | single 29,030 · subset 16,128 · locked 11,612 · fish 7,741 | `d061ddff81749d99` |
| `train-natural.jsonl` | 64,000 train + 511 val | 64,052 | single 61,532 · subset 1,770 · locked 1,150 · fish 59 | `7bcb27fb90540fb9` |
| `bench-natural.jsonl` (B1) | 1,000 | 1,000 | single 898 · subset 47 · locked 54 · fish 1 | `1064a99d43692db8` |
| `bench-isolated.jsonl` (B2) | 1,000 | 969 | 250 per family; fish: 198 X-wings, 51 swordfish, 1 jellyfish | `bb8803e8b7b1f9d7` |
| `bench-loop.jsonl` (B3) | 500 puzzles | 500 | 100 per column, single · subset · locked · fish · beyond | `d13bb8688529cdb3` |

Puzzles per split: train 269,929 · validation 15,096 · test 14,975. Overlap
with the 38 older dataset files: 0 of 300,000. Prompt plus completion
under the Qwen tokenizer: median 474 tokens, maximum 663 (under the
1024-token limit, so nothing is truncated), 30.1M tokens per epoch of
`hardmix`. The canonical fish target is the smallest fish available, so
fish rows are mostly X-wings and swordfish: 6,349 of the 7,741 hardmix fish
rows are size 2.

The engine (`evaluation/sudoku_engine.py`) reproduces the historical trace
engine exactly: same available deductions and same resulting states on all
21,495 trace states, with zero mismatches. The test is
`evaluation/test_sudoku_engine.py`.

Hardest family needed per puzzle in the pool: singles 125,320 · subset 42,938 ·
locked 13,416 · fish 586 · beyond the engine 117,740.

States by easiest available family, over all solve paths: single 12,602,179
(95.4%) · subset 363,210 (2.7%) · locked 235,907 (1.8%) · fish 12,385 (0.09%).

**Splits.** Each puzzle is assigned by a SHA-256 hash of its string: 90/5/5
train/validation/test, except that fish-requiring puzzles use 70/5/25 so the
Stage 3/4 fish column has enough puzzles. Puzzles that appear in any older
dataset (38 files: traces, deduction sets, benchmarks, representation and
candidate sets, eval-v1) are dropped entirely. The builder asserts that no
puzzle appears in two splits.

**Training sets** (64,000 train rows + 512 validation rows each; prompt
format and system prompt unchanged from the warm-start runs):

| Variant | single | subset | locked | fish | Why |
|---|---|---|---|---|---|
| `hardmix` | 45% | 25% | 18% | 12% | Main recipe. Singles stay the largest block because they are 95% of real states and must be close to perfect. Rare families get thousands of examples instead of dozens. |
| `natural` | ≈95.4% | ≈2.7% | ≈1.8% | ≈0.1% | Control: the distribution the loop actually visits. |

Rows are ordered so that every prefix keeps the mix (for data-scaling
cuts). If a family runs short of unique states, symmetry-transformed copies
fill the gap and the manifest reports it: digit relabelling, row and column
permutations within bands and stacks, band and stack permutations,
transpose.

**Benchmarks** (test split only):

| ID | File | Size | What it measures |
|---|---|---|---|
| B1 | `bench-natural.jsonl` | 1,000 states, 1 per puzzle | First-try soundness on the state distribution the loop visits. This predicts Stage 4. |
| B2 | `bench-isolated.jsonl` | 250 per family | Whether the model knows each technique. The easiest family available is exactly X, so a sound answer on a fish state is a fish. |
| B3 | `bench-loop.jsonl` | 100 puzzles per column: single · subset · locked · fish · beyond | Stage 3 and Stage 4 solve rates, grouped by the hardest family each puzzle needs. |
| V2 | `sudoku-deduction-benchmark-v2.jsonl` | 1,094 | Continuity with every earlier snapshot (its per-family caveat applies). |

Metrics: *parse* (valid JSON), *sound* (passes the independent validator:
`validate_witness` + `apply_deduction`; any sound deduction counts), *exact*
(equals the canonical target). Loop metrics: solve rate per column, mean
progress (share of empty cells filled correctly), and first-attempt
soundness per visited state, split by that state's easiest family.

## 4. Experiments

All arms use the same recipe unless stated: LoRA on all linear layers,
alpha = 2 × rank, dropout 0.05, lr 2e-4 with cosine decay and 3% warmup,
effective batch 32, 2 epochs = 4,000 steps, completion-only loss, max
length 1024, seed 42. The *reading warm start* folds the best Stage 1
adapter (candidate-lite) into BF16 base weights, then trains a fresh LoRA
on top. The evaluators rebuild that base automatically
(`merged_base_adapter.json`).

| ID | Change vs E1 | Question | Prediction | What it decides |
|---|---|---|---|---|
| E0 | No training: base model and warm-v2 on B1/B2/V2, plus a Stage 3 loop on warm-v2 | Floor on the new benchmarks | ≈0% everywhere; warm-v2 ≈1% on V2 | The baseline row |
| **E1** | Main: `hardmix`, reading warm start, r32, BF16 | Does consistent, isolated, hard-weighted data teach Stage 2? | B1 sound ≥ 90%; B2 single ≥ 95%, subset and locked ≥ 70%, fish ≥ 40% | Whether we can attempt Stage 3 |
| E3 | `natural` data | Is hard over-sampling needed? | Same or slightly better on B1 and B2-single; far worse on B2 subset, locked, fish | The data mix for the next run |
| E2 | From base, no warm start | Does Stage 1 reading training help deduction? | E1 > E2, mainly early in training (learning curve) | Whether to keep a reading stage |
| E5 | Like E2 but 4-bit QLoRA | Does the historical 4-bit setup cost accuracy? | Within 1–2 pp of E2 | Precision for future runs |
| E4 | r128 | Is r32 too small for subsets and fish? | Gain on B2 hard families only if capacity limits | Rank, or full fine-tuning |
| E6 | LFM3-1.7B instead of Qwen, recipe of E2 (hardmix, from base, r32, BF16) | Is the newer, smaller model better at this task? E6 vs E2 is a pure model comparison | Open. Liquid reports LFM3-1.7B above Qwen3.5-4B on structured output (IFStruct 93.7 vs 87.1), measured with thinking on; we run with thinking off | Which model the next round uses |
| L1/L2 | Stage 3 (validator, ≤4 sampled retries at T=0.7) and Stage 4 (greedy, no validator) on the best arm by B1; Stage 3 on the runner-up | Do per-state skills compose into solves? | Stage 3 ≈ 90% on single/subset/locked columns, lower on fish, 0% on beyond; Stage 4 ≈ B1-sound^56 | Stage 3 → Stage 4 gate |

E1, E3, E2 and E6 also save checkpoints at 25/50/75%, and each one is
evaluated on B1 and B2 as soon as it is written. That gives learning curves
at no extra training cost. They are confounded with the cosine schedule, so
read them as trends.

The arms train in the order E1 → E3 → E2 → E6 → E5 → E4, most informative
first, so an aborted session still answers the main questions.

## 5. Decision rules (fixed now, before seeing results)

* **Stage 2 counts as passed** when the best arm reaches B1 sound ≥ 95% and
  B2 sound ≥ 90% on every engine family. The site's Stage 2 meter shows B1
  sound.
* **Stage 3 → Stage 4.** Gate on first-attempt soundness measured *inside*
  the Stage 3 loop, not on retried success. A median solve has 56 steps, so
  95% Stage 4 solves need about 99.9% per step. Below 99.5%, Stage 4 work
  waits.
* **E3 vs E1.** If natural beats hardmix on B1 by more than 2 pp *and*
  hardmix's B2 gain on hard families is under 10 pp, switch to natural
  plus a small hard-state top-up. Otherwise keep hardmix.
* **E2 vs E1.** If the difference is under 2 pp on B1 and B2 macro, drop
  the warm start (simpler pipeline).
* **E5 vs E2.** Under 2 pp means 4-bit is acceptable, which allows cheaper
  GPUs. Otherwise train in BF16 from now on.
* **E4 vs E1.** A gain of more than 5 pp on any B2 hard family means
  capacity is the limit, so try r256 or full fine-tuning next. Otherwise
  r32 stays.
* **If B1 is high but Stage 3 is much lower:** the loop visits states the
  model never saw (its own earlier choices differ from the canonical path).
  The next data round then adds states from the model's own trajectories,
  DAgger-style.
* **Fish below 40% while subset and locked are above 70%:** raise the fish
  share and add a size curriculum (X-wing first), rather than dropping fish.

## 6. Using the hardware fully

1. **All CPU work happens before the rental.** Generating, grading and
   building is about 45 minutes of 12-core CPU time. It runs on the local
   machine for free; the GPU instance only trains and evaluates.
2. **Two lanes on one GPU.** `run_experiments.py` keeps one training job
   and one evaluation job running at all times. HF generation is
   latency-bound and leaves most of the compute idle, so running it next to
   training raises total utilisation at a small cost to training speed.
   Baselines start in the evaluation lane at minute zero. Checkpoint
   evaluations start the moment a checkpoint is written.
3. **Measured batch size, not guessed.** Job P0 runs short real training
   runs at batch 8/16/32, with and without gradient checkpointing, on the
   heaviest arm (rank 128). It keeps the fastest setting whose peak memory
   stays under 72% of the card, leaving the rest for the evaluation lane.
4. **BF16 instead of 4-bit** for the main arms. The 2B model fits easily
   in BF16 (≈4.6 GB), and skipping dequantisation is faster. E5 keeps one
   4-bit arm to measure what that choice costs.
5. **Fast kernels.** `setup_vast.sh` installs flash-linear-attention and
   causal-conv1d for Qwen3.5's linear-attention layers. Without them
   (as on the local Windows machine) the model takes a slow fallback path.
   The probe records whether they loaded.
6. **No idle time, no lost work.** The queue runs unattended. Training
   resumes from the newest checkpoint after an interruption. The GPU is
   sampled every 15 s, and the results report shows mean utilisation with
   both lanes busy versus training alone.

## 7. Budget

Recommended instance: **RTX 5090 32 GB** ($0.49–0.61/h in a live
vast.ai query on 2026-12-12; verified hosts, reliability ≥ 98%). The best
deep-learning score per dollar among the offers, by vast's DLPerf: about
330 per $/h, against about 140 for an A100 SXM4 at $0.67/h.

*Why 32 GB is enough.* The 2B model in BF16 is about 4.6 GB. LoRA weights
and optimizer are under 1 GB, and activations are small with gradient
checkpointing. The largest item is the output layer over Qwen's 248k-token
vocabulary: about 5 GB of BF16 logits plus about 10 GB for the FP32 loss at
batch 16 × 600 tokens. That gives about 20 GB for training at per-device
batch 16, with the evaluation lane in the rest. The effective batch is 32 on
every card through gradient accumulation, so results do not depend on the
GPU, only the speed does. Nothing in this plan needs 80 GB.

*What is different on Blackwell (sm_120).* Only setup: torch must be
≥ 2.7 built with CUDA ≥ 12.8, and causal-conv1d may compile from source
(a CUDA "devel" image, about 10–20 minutes). `setup_vast.sh` stops with an
error if the torch build lacks kernels for the GPU. It also stops if
transformers' Qwen3.5 fast path is not active or a real forward + backward
pass fails on the GPU. A silent slow path therefore cannot burn money.
Fallback: an A100 80 GB ($0.67/h) needs no compilation.

Time and cost are estimates until the probe: about 1.5–3 h per training
arm × 5 arms, with evaluations overlapping, plus about 1–2 h of loop
evaluation. That is about 9–17 h for the Qwen arms, roughly $5–10 on a 5090.
E6 adds about 1–2.5 h (about $1–2): LFM3 has fewer parameters (1.73B),
half the vocabulary (128k) and 15% fewer tokens per example (median 397
vs 472). H100 and H200
cost 5–7× more per hour, and a model this small cannot use them fully. The
probe's samples/s gives the real per-arm time in the first 10 minutes. If
the projection exceeds the budget, drop E4 first, then E5. E6 stays.

## 8. Out of scope for this session

* Stage 5/6 (free reasoning) and techniques beyond the engine (wings,
  chains, uniqueness, ALS). The *beyond* loop column only measures how far
  the model gets before the engine itself would stall.
* LFM2.5 (superseded by LFM3, which is arm E6).
* Retesting Stage 1 on deduction-trained adapters. Worth one run later;
  the representation evaluator does not rebuild merged bases yet.
* vLLM. It could make the loop evaluation several times faster, but
  hybrid linear-attention plus LoRA support is unverified for Qwen3.5. A
  parity check against HF generation comes first.
