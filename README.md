# Sudoku Fine-Tuning Experiment

Status: the training pipeline and logical validator work, but the current
language model does not generalize Sudoku deduction reliably.

## Objective

The experiment started by testing whether a small language model could solve a
Sudoku by producing a completed 9x9 grid. That one-shot approach was later
abandoned. The current objective is narrower and more verifiable: produce one
sound, structured deduction from a Sudoku state containing its candidate grid.

The model must output JSON describing:

- the deduction technique;
- its witness;
- placements, if any;
- candidate eliminations, if any.

The evaluator independently checks the witness and state transition. It accepts
any sound deduction available in the state, not only the selected training
target.

## Artifact Layout

Generated artifacts are ignored by Git and are organized by role:

- `artifacts/datasets/training/`: datasets used to train or generate training data.
- `artifacts/datasets/validation/`: held-out datasets and immutable evaluation inputs.
- `artifacts/checkpoints/`: model adapters and training checkpoints, grouped by task.
- `artifacts/results/validation/`: validation predictions, metrics, reports, and checks.

The task-specific folders below those categories are `deduction`,
`representation`, `solving`, `candidates`, and `traces` where applicable.

Cold storage: since 2026-12-13, files the code does not read are kept on
`D:\FinetuneArchive\`. That covers resume checkpoints, smoke runs, the one-shot
`solving` and Banking77 checkpoints, the downloaded vast.ai bundles and the
E4/E5 intermediate adapters. Its `README.md` lists every item with its original
path; moving a folder back restores it.

## Hardware And Configuration

- GPU: NVIDIA RTX 4070 with 12 GB VRAM.
- Quantization: 4-bit NF4 with double quantization.
- Compute: BF16.
- LoRA rank: 16.
- LoRA alpha: 32.
- LoRA dropout: 0.05.
- LoRA target modules: `all-linear`.
- Learning rate: `0.0002`.
- Effective batch size in full deduction training: 8.
- Maximum sequence length: 1024.
- Base models:
  - `Qwen/Qwen3.5-2B`, revision `15852e8c16360a2fea060d615a32b45270f8a8fc`.
  - `LiquidAI/LFM2.5-2.6B`, revision `654f9463ce32b05d0429d76fe1f580b27d4c1ac0`.

## Earlier One-Shot Approach

The first Sudoku trainer asked the model to emit the complete solved grid with
no explanation. This established that QLoRA training could run on the local
GPU, but it was not the desired deduction behavior.

### Qwen2.5 full one-shot run

Artifact: `artifacts/checkpoints/solving/sudoku-qwen2.5-1.5b-qlora/metrics.json` (archived to `D:\FinetuneArchive\checkpoints\solving\`)

- Model: `Qwen/Qwen2.5-1.5B-Instruct`.
- Training examples: 12,000.
- Training epochs: 3.
- Training loss: `0.1851`.
- Validation loss: `0.1566`.
- Validation teacher-forced token accuracy: `92.05%`.
- Training runtime: approximately 133 minutes.

These numbers show successful optimization against completed-grid targets. They
do not establish generated Sudoku-solving accuracy, and the one-shot approach
was abandoned in favor of state-level deductions.

### Qwen3.5 and LFM one-shot smoke runs

The newer models also loaded and trained successfully in the old one-shot
pipeline:

| Model | Train speed | Train loss | Validation loss | Validation token accuracy |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-2B | 0.374 samples/s | 0.895 | 0.687 | 72.17% |
| LFM2.5-2.6B | 1.444 samples/s | 3.608 | 3.154 | 35.12% |

LFM was approximately four times faster by sample in these short runs. Its
architecture is optimized for efficient inference, while Qwen was also using a
slower PyTorch fallback because the optional linear-attention kernels were not
installed.

## Sudoku Generator And Data

The deterministic Rust puzzle generator is included in `sudoku-generator/`.
It creates uniquely solvable puzzles and records a reproducible solver-search
difficulty score. The hidden solution is used for validation during generation
and is omitted from model examples except for a SHA-256 hash.

Build and run it with:

```powershell
cd sudoku-generator
cargo run --release -- --count 10 --seed 42 --min-score 1000 --output puzzles.tsv
```

The larger trace artifacts described below were generated during the original
experiment and are intentionally ignored from the public source repository.

The historical trace-capable engine used for the results below supported:

- naked and hidden singles;
- naked and hidden pairs, triples, and quads;
- pointing and claiming;
- basic fish sizes 2 through 8 in row and column orientations.

Finned, sashimi, Franken, Mutant, and Kraken fish are not implemented.

### Training dataset

Artifact: `artifacts/datasets/training/deduction/sudoku-deductions-v1.jsonl`

- Source records: 500 traces.
- Source puzzles: 452.
- Expanded candidate examples before balancing: 707,677.
- Selected examples: 2,143.
- Train rows: 1,678 from 357 puzzles.
- Validation rows: 268 from 53 puzzles.
- Test rows: 197 from 42 puzzles.
- All train, validation, and test puzzle sets are disjoint.

The independent validator confirms all 2,143 examples are sound.

### Held-out benchmark

Artifact: `artifacts/datasets/validation/deduction/sudoku-deduction-benchmark-v1.jsonl`

- Benchmark rows: 1,094.
- Benchmark puzzles: 401.
- 50 examples per rule in most rule categories.
- The benchmark uses separate puzzles and is not read by the trainer.
- The evaluator uses independent witness, candidate, and transition checks.

## Deduction Trainer

`train_sudoku.py` was replaced with a deduction-specific trainer. It:

- reads `artifacts/datasets/training/deduction/sudoku-deductions-v1.jsonl` by default;
- trains only on rows marked `train`;
- validates only on rows marked `validation`;
- excludes the `test` split from training;
- rejects malformed examples and conflicting split puzzles;
- applies completion-only loss to the JSON deduction;
- supports Qwen3.5 and LFM chat templates;
- handles LFM's mandatory `<think>` block;
- saves separate adapters for each model.

The smoke adapters are:

- `artifacts/checkpoints/deduction/sudoku-deduction-qwen3.5-2b-qlora-smoke`;
- `artifacts/checkpoints/deduction/sudoku-deduction-lfm2.5-2.6b-qlora-smoke`.

Both smoke runs completed successfully. The full Qwen adapter is:

- `artifacts/checkpoints/deduction/sudoku-deduction-qwen3.5-2b-qlora`.

## Deduction Training Results

### Smoke training

Both models completed a 10-step smoke run and their adapters loaded through the
deduction evaluator.

| Model | Train loss | Validation loss | Validation token accuracy | Runtime |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-2B | 1.257 | 0.740 | 76.31% | 51.8 s |
| LFM2.5-2.6B | 1.706 | 0.930 | 77.65% | 15.5 s |

The smoke scores only verify the end-to-end pipeline. They are not meaningful
task-quality measurements after ten optimizer steps.

### Full Qwen deduction run

Artifact: `artifacts/checkpoints/deduction/sudoku-deduction-qwen3.5-2b-qlora/metrics.json`

- Training epochs: 3.
- Training loss: `0.2638`.
- Validation loss: `0.2278`.
- Validation teacher-forced token accuracy: `91.10%`.
- Training plus validation runtime: approximately 49 minutes.

The low validation loss and high token accuracy show that the adapter learned
the target JSON format and many token patterns. They do not show that the model
can generate valid deductions freely.

## Held-Out Qwen Evaluation

Artifact: `artifacts/results/validation/deduction/sudoku-deduction-benchmark-v1.qwen.metrics.json`

The adapter was evaluated on all 1,094 held-out benchmark examples using
deterministic generation.

| Metric | Result |
| --- | ---: |
| JSON parse rate | 100.00% |
| Sound deduction rate | 0.457%: 5/1,094 |
| Valid deduction rate | 0.457%: 5/1,094 |
| Valid rule rate | 0.457%: 5/1,094 |
| Exact selected target rate | 0.091%: 1/1,094 |
| Mean generation time | 10.70 s/example |

This is a clear partial success and a clear task failure:

- Success: the model always produced parseable JSON in the expected shape.
- Failure: almost every witness, placement, or elimination was logically wrong.
- The model sometimes produced plausible fish structures with incorrect sizes,
  orientations, cells, or eliminations.
- Some valid outputs used a different deduction from the selected target, which
  is correctly accepted by the evaluator.

The adapter therefore learned formatting much better than Sudoku reasoning.

## Prompt Findings

The current system prompt is:

```text
You are a Sudoku deduction engine. Identify one logically sound deduction from
the supplied state. Do not guess or provide a final solution. Return only the
requested JSON deduction.
```

It defines the role and output intent, but it does not define Sudoku constraints,
techniques, witnesses, or cell indexing. The dataset gives examples of those
fields, but does not provide an explicit rulebook or natural-language
explanation.

Adding a rulebook to the system prompt would be task specification rather than
benchmark leakage, provided the same prompt is used for the base and fine-tuned
models and it contains no puzzle-specific answers.

The first rulebook prompt is stored at
`evaluation/prompts/sudoku-deduction-v2.txt`. It adds Sudoku constraints,
zero-based cell and unit coordinates, definitions for every supported technique,
witness requirements, and the exact JSON contract. The evaluator supports this
as an explicit prompt-file ablation without changing the built-in v1 prompt or
the existing v1 metrics.

The first one-example v2 wiring check produced parseable output and used the
full prompt successfully. The existing Qwen adapter was trained with v1, so a
full v2 run measures the effect of providing the rulebook at evaluation time;
it is not a v2-trained adapter result.

### Full v2 prompt ablation

Artifact: `artifacts/results/validation/deduction/sudoku-deduction-benchmark-v1.qwen-v2.metrics.json`

The existing v1-trained Qwen adapter was evaluated on the same 1,094 examples
with the v2 rulebook prompt:

| Metric | v1 prompt | v2 prompt |
| --- | ---: | ---: |
| JSON parse rate | 100.00% | 77.51% |
| Sound deduction rate | 0.457% | 0.000% |
| Valid deduction rate | 0.457% | 0.000% |
| Valid rule rate | 0.457% | 0.000% |
| Exact target rate | 0.091% | 0.000% |
| Mean generation time | 10.70 s | 9.87 s |

The longer prompt did not transfer usable rule knowledge to the existing
adapter. It instead caused schema drift: outputs omitted technique fields,
omitted fish sizes, or used malformed witness nesting. The v2 prompt should not
be used as a final interface without retraining and re-evaluating the model
with the same prompt.

### V3 prompt

The corrected prompt is stored at
`evaluation/prompts/sudoku-deduction-v3.txt`. It preserves the v1 contract
explicitly: all four top-level keys are required, placements and eliminations
are always arrays, fish size and orientation are required, and every witness
shape is specified using the evaluator's nested fields. It is shorter than v2
and keeps the rulebook concise.

A one-example wiring check completed successfully with the existing adapter.
The full evaluation command is documented in `evaluation/README.md`. The
existing adapter was trained with v1, so this remains a prompt-only ablation;
v3 must also be used during retraining for a final v3 experiment.

The evaluator also supports an external OpenRouter provider. Its request path
uses the same benchmark rows, v3 system prompt, JSON parser, independent
soundness validator, and metrics summary. The API key is read from the
project-root `.env` file and is not recorded in artifacts. The external run is
intended to estimate a practical ceiling for this prompt and benchmark; it is
not directly comparable to local inference speed or deterministic decoding.

## Current Conclusion

> **Update 2026-12-18:** deduction-v4 (evidence-first answers) lifts B1 to
> 90.1% and B2 to 62.0%. LFM3-1.7B with evidence in the thinking block is the
> best whole-puzzle model: 26/500 strict first try, 279/500 lenient, 66/500
> free (78/500 with a 5-vote majority). See
> [2026-12-18: Deduction-v4 results](#2026-12-18-deduction-v4-results).
>
> **Update 2026-12-13:** superseded by the deduction-v3 results. Clean,
> engine-verified targets lifted per-step soundness on natural states from 4%
> to 85.5%, and the best adapter solves 24/500 whole puzzles with the validator
> (50/500 without). See
> [2026-12-13: Deduction-v3 results](#2026-12-13-deduction-v3-results). The
> text below describes the state before that run.

The project has a working and independently validated data pipeline, QLoRA
training pipeline, model adapters, and benchmark evaluator. The current model
result should not be described as successful Sudoku deduction. It should be
described as successful structured-output fine-tuning with very poor logical
generalization.

The next experiment should not simply add more epochs to the unchanged setup.
The recommended sequence is:

1. Evaluate the unfine-tuned base model on the same benchmark.
2. Add a compact formal rulebook and coordinate specification to the prompt.
3. Start with singles and pairs before training triples, quads, locked
   candidates, and fish.
4. Use generated validation soundness, rather than teacher-forced token accuracy,
   as the primary training signal.
5. Consider having the model propose a deduction that the deterministic Sudoku
   engine verifies before accepting it.

## Phase 3: Representation Warm-Up

Phase 3 is an isolated auxiliary-training process. It does not replace or
rewrite the earlier one-shot, v1, v2, or v3 pipelines. The builder creates
examples from the visible board and candidate grid only, with no deductions or
hidden solution values in the targets.

The representation tasks are:

- cell and candidate lookup;
- coordinate-to-cell, row, column, and box conversion;
- listing the cells in a row, column, or box;
- locating a digit in a unit;
- peer and unit relationships;
- scanning for naked singles.

The grid is rendered with row and column labels and explicit 3x3 box
boundaries. The warm-up adapter is saved separately under
`artifacts/checkpoints/representation/sudoku-representation-qwen3.5-2b-qlora/`. The existing deduction
trainer accepts it later through its additive `--initial-adapter` option; a
later deduction dataset must use the same representation format for that
continuation to be meaningful.

The preserved Phase 3 commands are documented in `evaluation/README.md`.

The no-prompt-change Phase 3 follow-up dataset is
`artifacts/datasets/training/representation/sudoku-representation-v2.jsonl`. It keeps the original task wording
while using deterministic box/peer coverage and balanced candidate-location
queries. The representation trainer can continue from the existing adapter
with its additive `--initial-adapter` option.

## Experiment History

This section is the durable summary of completed experiment runs. Detailed
artifacts remain in `artifacts/`, but that directory is ignored by Git.

### 2026-09-17: Representation V2 staged run

Artifact: `artifacts/checkpoints/representation/sudoku-representation-qwen3.5-2b-qlora-v2-scratch-20pct/`

- Dataset: `artifacts/datasets/training/representation/sudoku-representation-v2.jsonl`.
- Dataset fingerprint: `c7956992a2e4de2668ab9f06a87491c5ad0ef34eec9e1aad571b8c89770c86b7`.
- Model: `Qwen/Qwen3.5-2B`, revision `15852e8c16360a2fea060d615a32b45270f8a8fc`.
- Dataset usage: 12,688 training rows and 2,016 validation rows.
- Configuration: batch size 2, gradient accumulation 4, effective batch size 8,
  learning rate `0.0002`, BF16 4-bit QLoRA.
- Checkpoint transition: resumed from `checkpoint-635` and completed at
  `checkpoint-952`.
- Progress: 952 of approximately 1,586 one-epoch optimizer steps, or 60.03%.
- Training loss: `0.00413`.
- Validation loss: `0.00716`.
- Validation teacher-forced token accuracy: `99.73%`.
- Status: completed as the first staged phase at step 952; the run was later
  continued from this checkpoint.

Recorded command:

```powershell
python train_sudoku_representation.py run --model-id Qwen/Qwen3.5-2B --input artifacts\datasets\training\representation\sudoku-representation-v2.jsonl --output-dir artifacts\checkpoints\representation\sudoku-representation-qwen3.5-2b-qlora-v2-scratch-20pct --batch-size 2 --gradient-accumulation 4 --learning-rate 0.0002 --max-steps 952 --save-steps 10 --resume
```

The artifact directory retains the checkpoints from this staged phase. Its name
includes `20pct` because that was the original staged-run label.

### 2026-09-18: Representation V2 full-epoch continuation

The same v2 run continued from `checkpoint-952` to `checkpoint-1586`, completing
one epoch with the unchanged dataset and optimizer configuration.

- Final artifact: `artifacts/checkpoints/representation/sudoku-representation-qwen3.5-2b-qlora-v2-scratch-20pct/`.
- Final checkpoint: `checkpoint-1586`.
- Training loss: `0.00382`.
- Validation loss: `0.00367`.
- Validation teacher-forced token accuracy: `99.86%`.
- Final training epoch: `1.0`.
- Continuation runtime: approximately 2 hours 23 minutes.
- Status: completed.

Held-out free-generation evaluation used the v2 test split without overwriting
earlier evaluation artifacts:

- Dataset: 1,472 test examples from 42 puzzles.
- JSON parse rate: `100.00%`.
- Schema-valid rate: `100.00%`.
- Correct task-label rate: `100.00%`.
- Exact answer rate: `95.52%` (`1,406/1,472`).
- Equal-weight task macro exact rate: `96.97%`.
- Mean generation time: `1.52` seconds per example.
- Candidate-location exact rate: `82.34%`; empty cases `92.39%`, non-empty
  cases `72.28%`.
- Naked-single scan exact rate: `99.46%`.
- Coordinate, cell, unit, and peer tasks: `100.00%` exact individually.

Comparison with the earlier approximately 60%-of-epoch checkpoint evaluation
(`artifacts/results/validation/representation/sudoku-representation-v2-scratch-60pct.test.metrics.json`):

| Metric | 60% checkpoint | Full epoch | Change |
| --- | ---: | ---: | ---: |
| Overall exact answer | 91.98% (1,354/1,472) | 95.52% (1,406/1,472) | +3.53 pp |
| Task-macro exact answer | 94.66% | 96.97% | +2.31 pp |
| Candidate-location exact | 67.93% | 82.34% | +14.40 pp |
| Candidate empty-set exact | 84.24% | 92.39% | +8.15 pp |
| Candidate non-empty exact | 51.63% | 72.28% | +20.65 pp |
| Non-empty mean recall | 83.56% | 91.65% | +8.09 pp |
| Non-empty mean precision | 77.56% | 90.44% | +12.88 pp |
| Non-empty micro recall | 83.80% | 91.53% | +7.72 pp |
| Non-empty micro precision | 75.94% | 89.34% | +13.40 pp |
| Naked-single scan exact | 100.00% | 99.46% | -0.54 pp |

The biggest gain is candidate-location reasoning on non-empty answers: both
recall and precision improved substantially. The small naked-single decrease is
within the expected noise of 184 test examples. Both evaluations retained
100.00% parse, schema, and task-label rates. The 60% and full-epoch evaluations
used the same dataset SHA-256, model revision, deterministic decoding, and
test split; their evaluation batch sizes were 8 and 4 respectively.

Per-task list precision and recall comparison:

| Task | 60% exact | Full exact | Exact change | 60% mean P / R | Full mean P / R | Mean P / R change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Candidate locations | 67.93% | 82.34% | +14.40 pp | 77.56% / 83.56% | 90.44% / 91.65% | +12.88 / +8.09 pp |
| Naked-single scan | 100.00% | 99.46% | -0.54 pp | 100.00% / 100.00% | 99.43% / 100.00% | -0.57 / +0.00 pp |

For candidate locations, micro precision improved from `75.94%` to `89.34%`
(`+13.40 pp`) and micro recall improved from `83.80%` to `91.53%`
(`+7.72 pp`). For naked-single scans, micro recall stayed at `100.00%` while
micro precision decreased from `100.00%` to `99.36%` (`-0.64 pp`). The other
tasks do not have list precision/recall metrics in this evaluator; their exact
accuracy remained `100.00%` for both checkpoints.

The full-epoch candidate-location error profile is 65 failures out of 368
test queries: 39 box queries, 19 column queries, and 7 row queries. By result
size, 31 failures are `few` (2-3 cells), 17 are `many` (4+ cells), 14 are
empty, and 3 contain one cell. The failures include 33 extra-cell-only cases,
20 missing-cell-only cases, and 12 cases with both. This indicates that the
remaining gap is concentrated in unit scanning and exact set enumeration,
especially boxes and multi-cell non-empty results, rather than JSON formatting.

### Recommended Next Representation Experiment

Do not spend another generic epoch on the full mixed dataset. Build a
candidate-location augmentation from training states only, preserving the
existing puzzle-level validation and test split. Sample additional queries
with explicit balance across row, column, and box units and across empty, one,
few, and many result sizes, with extra weight on non-empty box queries and
multi-cell outputs. The v2 builder currently supplies only two candidate
queries per state, one empty and one non-empty.

Continue from the full-epoch adapter in a new output directory with a low
learning rate and a short targeted run. Include a replay fraction of the
original v2 tasks and validate all six tasks, so candidate gains do not trade
away the current 100% performance on cell, coordinate, unit, or peer tasks.
Use the validation split for iteration and reserve the frozen test split for
the final comparison.

An exploratory 12-query-per-state augmentation was built first. It is larger
than needed for a light continuation and is retained only as an alternative:

- Builder: `evaluation/build_candidate_location_augmentation.py`.
- Artifact: `artifacts/datasets/training/representation/sudoku-candidate-location-augmentation-v1.jsonl`.
- Report: `artifacts/results/validation/representation/sudoku-candidate-location-augmentation-v1.report.json`.
- Rows: 19,032 train and 3,024 validation.
- States: 1,586 train and 252 validation.
- Queries per state: 12.
- Test states excluded: 184.
- All 12 unit/result-size categories are represented; non-empty box categories
  receive twice the base sampling weight.

Build command:

```powershell
python evaluation\build_candidate_location_augmentation.py --input artifacts\datasets\training\representation\sudoku-representation-v2.jsonl --output artifacts\datasets\training\representation\sudoku-candidate-location-augmentation-v1.jsonl --report artifacts\results\validation\representation\sudoku-candidate-location-augmentation-v1.report.json --queries-per-state 12 --seed 42
```

The augmentation is intentionally separate from the frozen v2 dataset. For an
apples-to-apples light continuation, use a train-only 4-query-per-state
artifact below. It adds 6,344 train rows, making the combined input 19,032
train rows while the original v2 validation set remains unchanged at 2,016
rows. The original v2 tasks still provide replay and the historical validation
comparison remains valid:

- Artifact: `artifacts/datasets/training/representation/sudoku-candidate-location-augmentation-lite-v1.train.jsonl`.
- Report: `artifacts/results/validation/representation/sudoku-candidate-location-augmentation-lite-v1.train.report.json`.
- Queries per state: 4.
- Test states excluded: 184.

Build command:

```powershell
python evaluation\build_candidate_location_augmentation.py --input artifacts\datasets\training\representation\sudoku-representation-v2.jsonl --output artifacts\datasets\training\representation\sudoku-candidate-location-augmentation-lite-v1.train.jsonl --report artifacts\results\validation\representation\sudoku-candidate-location-augmentation-lite-v1.train.report.json --queries-per-state 4 --seed 42 --split train
```

The two-split light artifact remains available for targeted validation
diagnostics, but it should not replace the original v2 validation protocol.

Train the light augmentation from the full-epoch adapter in a new directory:

```powershell
python train_sudoku_representation.py run --model-id Qwen/Qwen3.5-2B --input artifacts\datasets\training\representation\sudoku-representation-v2.jsonl --input artifacts\datasets\training\representation\sudoku-candidate-location-augmentation-lite-v1.train.jsonl --initial-adapter artifacts\checkpoints\representation\sudoku-representation-qwen3.5-2b-qlora-v2-scratch-20pct --output-dir artifacts\checkpoints\representation\sudoku-representation-qwen3.5-2b-qlora-candidate-lite-v1 --batch-size 2 --gradient-accumulation 4 --learning-rate 0.00005 --max-steps 400 --save-steps 10 --save-total-limit 3
```

### Candidate-Lite Result

The light continuation completed at checkpoint 400 from the full-epoch v2
adapter. It used the unchanged v2 validation set and the frozen v2 test
protocol.

- Training loss: `0.00983`.
- Validation loss: `0.00108`.
- Validation teacher-forced token accuracy: `99.97%`.
- Overall exact test accuracy: `98.44%` (`1,449/1,472`), up from `95.52%`.
- Task-macro exact accuracy: `98.91%`, up from `96.97%`.
- Candidate-location exact accuracy: `94.02%`, up from `82.34%`.
- Candidate non-empty mean precision/recall: `98.62%` / `98.19%`, up from
  `90.44%` / `91.65%`.
- Candidate non-empty micro precision/recall: `98.11%` / `97.74%`, up from
  `89.34%` / `91.53%`.
- Candidate box exact accuracy: `93.22%`, up from `66.95%`.
- Parse, schema, and task-label rates: `100.00%`.
- Other task exact accuracy remained `100.00%`, except naked-single scan at
  `99.46%`.

Evaluation artifacts:
`artifacts/results/validation/representation/sudoku-representation-v2.candidate-lite.test.metrics.json` and
`artifacts/results/validation/representation/sudoku-representation-v2.candidate-lite.test.predictions.jsonl`.

Evaluation artifacts:
`artifacts/results/validation/representation/sudoku-representation-v2.scratch-20pct.test.metrics.json` and
`artifacts/results/validation/representation/sudoku-representation-v2.scratch-20pct.test.predictions.jsonl`.

### Deduction Prompt-Format V2 Preparation

The representation adapter was trained on a labeled, box-separated grid. The
original deduction dataset used plain nine-row prompts, so separate v2 prompt
copies were created without changing the old artifacts:

- Training/validation/test dataset:
  `artifacts/datasets/training/deduction/sudoku-deductions-v2.jsonl`.
- Matching held-out benchmark:
  `artifacts/datasets/validation/deduction/sudoku-deduction-benchmark-v2.jsonl`.
- Prompt format: `sudoku-representation-v2` with `c1`-`c9` labels and explicit
  3x3 box separators.
- Deduction dataset rows: 1,678 train, 268 validation, 197 test.
- Benchmark rows: 1,094 across 401 puzzles.
- All IDs, targets, splits, puzzle counts, and logical validation results match
  the v1 copies. The v1 files remain unchanged.

The new files pass `evaluation/validate_sudoku_deduction_dataset.py`. The
converter is `evaluation/format_sudoku_deduction_prompts.py`.

Warm-start smoke command:

```powershell
python train_sudoku.py smoke --model-id Qwen/Qwen3.5-2B --input artifacts\datasets\training\deduction\sudoku-deductions-v2.jsonl --initial-adapter artifacts\checkpoints\representation\sudoku-representation-qwen3.5-2b-qlora-candidate-lite-v1 --batch-size 2 --gradient-accumulation 4
```

The planned full warm-start run should use a new output directory and the v2
deduction dataset. Its benchmark evaluation must use the matching v2 benchmark
copy, not the old prompt-format benchmark.

Recorded continuation command:

```powershell
python train_sudoku_representation.py run --model-id Qwen/Qwen3.5-2B --input artifacts\datasets\training\representation\sudoku-representation-v2.jsonl --output-dir artifacts\checkpoints\representation\sudoku-representation-qwen3.5-2b-qlora-v2-scratch-20pct --batch-size 2 --gradient-accumulation 4 --learning-rate 0.0002 --max-steps 1586 --save-steps 10 --save-total-limit 3 --resume
```

Recorded evaluation command:

```powershell
python evaluation\evaluate_sudoku_representation.py --dataset artifacts\datasets\training\representation\sudoku-representation-v2.jsonl --adapter artifacts\checkpoints\representation\sudoku-representation-qwen3.5-2b-qlora-v2-scratch-20pct --split test --predictions artifacts\results\validation\representation\sudoku-representation-v2.scratch-20pct.test.predictions.jsonl --metrics artifacts\results\validation\representation\sudoku-representation-v2.scratch-20pct.test.metrics.json --batch-size 4 --overwrite
```

### Dataset-overlap audit

On 2026-09-18, `evaluation/analyze_dataset_overlap.py` checked deduction and
representation training data against both the deduction benchmark and the
1,000-puzzle final benchmark. Exact puzzle, digit-renamed puzzle, complete
state, normalized prompt, and solution-hash overlap were all zero. The 500
deduction benchmark source traces also had zero overlap with all 452 training
puzzles. Internal train/validation/test puzzle overlap was zero for both
datasets.

The earlier resume error was an operational path mismatch: it targeted the v1
representation run while the latest checkpoint belonged to the v2 scratch run.
The v1 run also had a different dataset fingerprint, so the resume guard
correctly rejected it. No checkpoint was corrupted.

### 2026-09-20: Representation warm-start deduction run

The latest representation adapter was continued on the v2 deduction dataset,
whose prompts use the labeled, box-separated grid format:

- Adapter: `artifacts/checkpoints/deduction/sudoku-deduction-qwen3.5-2b-qlora-warm-v2/`.
- Initial adapter: `artifacts/checkpoints/representation/sudoku-representation-qwen3.5-2b-qlora-candidate-lite-v1/`.
- Dataset: `artifacts/datasets/training/deduction/sudoku-deductions-v2.jsonl`.
- Configuration: 3 epochs, batch size 2, gradient accumulation 4, effective batch size 8, learning rate `0.0002`.
- Training loss: `0.24172`; validation loss: `0.20112`; validation token accuracy: `92.37%`.
- Benchmark: `artifacts/datasets/validation/deduction/sudoku-deduction-benchmark-v2.jsonl`, 1,094 examples.
- Parse rate: `100.00%`.
- Sound/valid deduction rate: `0.914%` (`10/1,094`).
- Exact target rate: `0.00%`.
- Status: completed and evaluated.

The warm-start doubled the valid-deduction rate of the earlier plain-prompt
Qwen deduction adapter (`0.457%`, 5/1,094), while improving parse reliability
from the representation-only adapter. It still does not reliably perform
deduction: all ten valid outputs came from simple or subset techniques, with no
valid pointing, claiming, or fish deductions. The adapter therefore improved
format adherence and produced a small reasoning signal, but is not yet usable
as a Sudoku deduction engine.

### 2026-10-27: Full-grid OpenRouter evaluation preparation

- Added an OpenRouter path to `evaluation/evaluate_sudoku.py`, preserving the
  frozen `sudoku-zero-shot-v1` direct prompt and existing full-grid scoring.
- Planned models: `openai/gpt-6-luna` and `inception/mercury-3`, 100 cases each.
- Dataset: `artifacts/datasets/validation/sudoku-eval-v1/eval-v1.metadata.jsonl`.
  Balanced sampling with seed 42 selects the same 25 cases per difficulty band
  for both models. Selected dataset fingerprint:
  `15b5dc2d917b27745b4a4ce735bfd7528dbc9952907eabb82264cf2af5a41e6c`.
- Configuration: one request at a time, medium reasoning, maximum 8,192 billed
  output tokens including reasoning. No checkpoint or training transition.
- Existing dataset-overlap audit (2026-09-18, above) found zero overlap with
  local training data. This does not establish absence from external models'
  pretraining data.
- Public catalog estimates for 200 input / 2,048 output tokens per case:
  Luna `$0.1044`, Mercury `$0.07368`, total `$0.17808`. At the output cap and
  the same input assumption: `$0.70032` total, excluding retries and fees.
- Status: integration and no-inference price checks completed; paid model
  evaluation has not been run. Reproduction commands and separate output paths
  are documented under “Full-Grid OpenRouter Evaluation” in
  `evaluation/README.md`. Earlier results have not been overwritten.

### 2026-10-27: Full-grid OpenRouter 100-case comparison launched

- User approved the paid evaluation after reviewing the estimates above.
- Launched both commands from “Full-Grid OpenRouter Evaluation” in
  `evaluation/README.md`, using `--resume`, medium reasoning, output cap 8,192,
  batch size 1 per model, balanced sampling, seed 42, and limit 100.
- Both use the selected dataset fingerprint recorded in the preparation entry
  and the unchanged direct full-grid prompt. No training/checkpoint changes.
- Prediction artifacts:
  `artifacts/results/validation/solving/predictions.openrouter.gpt-6-luna.balanced100.jsonl`
  and `artifacts/results/validation/solving/predictions.openrouter.mercury-3.balanced100.jsonl`.
- Metrics artifacts use matching `metrics.openrouter.<model>.balanced100.json`
  names in the same directory. Token usage and reported cost will be recorded
  from the API, rather than inferred from the estimate.
- Status: launched; completion and results pending. Existing results are
  preserved. External-model pretraining overlap remains unknown.

### 2026-10-27: Mercury-3 full-grid comparison completed

- Model: `inception/mercury-3`, served by Inception through OpenRouter.
- Completed the 100-case balanced run launched above: 25 cases per band,
  seed 42, unchanged direct prompt, medium reasoning, maximum 8,192 output
  tokens per request, batch size 1. No checkpoint/training transition.
- Dataset fingerprint:
  `15b5dc2d917b27745b4a4ce735bfd7528dbc9952907eabb82264cf2af5a41e6c`.
- Metrics: `artifacts/results/validation/solving/metrics.openrouter.mercury-3.balanced100.json`.
- Predictions: `artifacts/results/validation/solving/predictions.openrouter.mercury-3.balanced100.jsonl`.
- Runtime: 986.74 seconds (approximately 16.45 minutes).
- Parse rate, valid-with-clues rate, and exact solution accuracy: all `0/100`.
  Exact-accuracy Wilson 95% interval: `0–3.70%`.
- All 100 responses finished with `length`; 99 contained no answer text and
  one contained a truncated reasoning narrative rather than a solution grid.
  Treat this as an output-budget/protocol failure, not evidence that the model
  could never solve these puzzles with a different reasoning allowance.
- Reported usage: 11,639 input tokens; 797,890 completion tokens including
  789,955 reasoning tokens. Reported API cost: `$0.28041694` (all 100 responses
  included cost). Failed/retried request charges, if any, are not included.
- Status: completed without automatic retries for empty/truncated responses.
  Reproduction command is unchanged from the launch entry and
  `evaluation/README.md`. Local training overlap was zero in the earlier audit;
  external-model pretraining overlap is unknown. Luna results remain pending.

### 2026-10-27: GPT-6 Luna full-grid comparison completed

- Model: `openai/gpt-6-luna` through OpenRouter, the second half of the
  100-case balanced comparison launched above: 25 cases per band, seed 42,
  unchanged direct prompt, medium reasoning, maximum 8,192 output tokens per
  request, batch size 1. No checkpoint/training transition.
- Dataset fingerprint:
  `15b5dc2d917b27745b4a4ce735bfd7528dbc9952907eabb82264cf2af5a41e6c`.
- Metrics: `artifacts/results/validation/solving/metrics.openrouter.gpt-6-luna.balanced100.json`.
- Predictions: `artifacts/results/validation/solving/predictions.openrouter.gpt-6-luna.balanced100.jsonl`.
- Runtime: 8,872.53 seconds (approximately 2 hours 28 minutes).
- Parse rate, valid-with-clues rate, and exact solution accuracy: all `0/100`.
- All 100 responses finished with `length` after spending the full 8,192-token
  budget on reasoning (819,200 reasoning tokens in total); none contained
  answer text. As with Mercury-3, this is an output-budget/protocol failure,
  not evidence about the model's solving ability with a larger allowance.
- Reported usage: 10,400 input tokens; 819,200 completion tokens. Reported API
  cost: `$0.41064` (all 100 responses included cost).
- Status: completed. Both external full-grid runs are now finished; neither
  produced a single answer within the 8,192-token cap.

### 2026-12-12: Representation V1 held-out evaluation (backfilled)

The first representation adapter (2026-09-15, 160 steps, approximately 10% of
one epoch) had never been evaluated by free generation. Its held-out test was
run now, using the command documented under "Representation Generation
Benchmark" in `evaluation/README.md`. No training or checkpoint transition.

- Adapter: `artifacts/checkpoints/representation/sudoku-representation-qwen3.5-2b-qlora/` (final weights from `checkpoint-160`).
- Dataset: `artifacts/datasets/training/representation/sudoku-representation-v1.jsonl`,
  test split, 1,472 examples from 42 puzzles. SHA-256:
  `7df70ae6a5c85e56dc9eb61f4483100bbb178eb0afe3eba96d3a46858723d381`.
- Model: `Qwen/Qwen3.5-2B`, revision `15852e8c16360a2fea060d615a32b45270f8a8fc`.
- Decoding: deterministic, batch size 4, maximum 256 new tokens.
- Runtime: 2,211 seconds (approximately 37 minutes); mean 1.50 s/example.
- Parse, schema, and task-label rates: `100.00%`.
- Exact answer rate: `83.56%` (`1,230/1,472`); task-macro exact `83.11%`.

| Task | Exact |
| --- | ---: |
| Cell lookup | 98.37% (362/368) |
| Coordinate lookup | 71.47% (263/368) |
| Unit cells | 93.48% (172/184) |
| Peer relation | 90.22% (166/184) |
| Naked-single scan | 92.93% (171/184) |
| Candidate locations | 52.17% (96/184) |

- Candidate locations: empty answers `92.23%` (95/103), non-empty answers
  `1.23%` (1/81), box queries `46.03%` (29/63).
- Coordinate lookup errors were box-index errors: row and column fields were
  `100%`, box field `73.37%`. Peer-relation errors were in `same_box`
  (`90.22%`).
- The v1 test split uses the plain grid and a different task mix from v2
  (368 cell and 368 coordinate questions, 184 candidate questions), so compare
  rates with the v2 runs rather than counts.
- Metrics: `artifacts/results/validation/representation/sudoku-representation-v1.test.metrics.json`.
- Predictions: `artifacts/results/validation/representation/sudoku-representation-v1.test.predictions.jsonl`.
- Status: completed. The 2026-09-18 overlap audit covered representation data
  and found zero overlap between the train, validation, and test puzzles.

### 2026-12-12: Deduction-v3 preparation (data, benchmarks, GPU queue)

No training. This entry prepares the next GPU session. The full reasoning,
hypotheses and decision rules are in
`experiments/2026-12-deduction-v3/PLAN.md`; the procedure is in
`RUNBOOK.md` in the same folder.

- **Benchmark-v2 finding.** On 99% of benchmark-v2's subset-target rows,
  96% of its locked-target rows and 99% of its fish-target rows, a single is
  also available, and any sound deduction is accepted. So its per-family
  columns mostly measure singles. The old training set had the same
  pattern: 95–100% of its harder-family targets sat on boards that also had
  a single, which made the targets contradictory. Fish is therefore kept,
  not dropped, and is measured on technique-isolated states instead.
- **Engine.** `evaluation/sudoku_engine.py` (singles, subsets, pointing and
  claiming, basic fish 2–8). It reproduces the historical trace engine
  exactly: the same available deductions and resulting states on all 21,495
  trace states (`evaluation/test_sudoku_engine.py`).
- **Pool.** 300,000 puzzles, `sudoku-generator --count 300000 --seed 2026121201`,
  graded by `evaluation/grade_puzzles.py` (1,302 s, 12 workers; every solve
  step is checked against the known solution).
  - Hardest family needed: singles 125,320 · subset 42,938 · locked 13,416 ·
    fish 586 · beyond the engine 117,740.
  - States by easiest available family: single 95.4% · subset 2.7% ·
    locked 1.8% · fish 0.09% (12,385 states).
  - The generator's difficulty score does not separate these classes.
- **Datasets.** `evaluation/build_deduction_v3.py`, output
  `artifacts/datasets/deduction-v3/` with `manifest.json`.
  - Targets are the canonical easiest deduction. Puzzles are split by
    SHA-256: 90/5/5, but 70/5/25 for fish-requiring puzzles.
  - Overlap with the 38 older dataset files: 0. Cross-split leakage: 0.
  - `train-hardmix` (45/25/18/12% single/subset/locked/fish; SHA prefix
    `d061ddff81749d99`) and `train-natural` (`7bcb27fb90540fb9`): 64,000
    train + 511 validation rows each. Max length 663 tokens.
  - Benchmarks: B1 natural states, 1,000 rows (`1064a99d43692db8`). B2
    isolated, 250 per family (`bb8803e8b7b1f9d7`). B3 loop puzzles, 100 per
    column single/subset/locked/fish/beyond (`d13bb8688529cdb3`).
- **Code changes** (all additive; defaults reproduce the earlier runs):
  - `train_sudoku.py`: `--precision bf16`, `--lora-rank`,
    `--initial-adapter-mode merge`, `--max-steps`, `--save-steps`,
    `--eval-steps`, `--resume`, warmup and scheduler options, and an
    over-length check.
  - `evaluate_sudoku_deductions.py`: `--precision`, per-category
    summaries, and automatic rebuild of merged warm-start bases.
  - New `evaluation/evaluate_sudoku_loop.py` for Stage 3 (validator,
    sampled retries) and Stage 4 (no validator), checked with an oracle in
    `evaluation/test_sudoku_loop.py`.
- **Queue.** `experiments/2026-12-deduction-v3/run_experiments.py`: a
  throughput probe, baselines E0, arms E1–E5 (2 epochs = 4,000 steps,
  effective batch 32), checkpoint learning curves and Stage 3/4 loops. It
  runs a training lane and an evaluation lane concurrently on one GPU, is
  resumable, and logs GPU utilisation. Results are collected into
  `RESULTS.md`.
- Local note: PEFT rejects the locally installed torchao 0.13 on the BF16
  path. Local smoke runs used a `sitecustomize` shim that disables PEFT's
  torchao check. `setup_vast.sh` uninstalls torchao instead.
- Status: prepared; end-to-end smoke test of the queue on the RTX 4070 below.

### 2026-12-12: Deduction-v3 additions (LFM3 arm, RTX 5090, interruptible rental)

No training. These changes follow the preparation entry above and come
before the GPU session.

- **Arm E6: `LiquidAI/LFM3-1.7B`** (revision `f382538cba9c99c6706a608e91c567c7b530b751`,
  released 2026-12-02, LFM Open License v1.0). Same recipe as E2 (hardmix,
  from base, r32, BF16), so E6 vs E2 is a pure model comparison. An untrained
  LFM3 baseline (E0-lfm3) is added on B1/B2/V2. There is no reading warm start,
  because candidate-lite is a Qwen adapter.
  - LFM3 ships its architecture as repository code (`trust_remote_code`, only
    allowed at the pinned revision). It needs transformers 5.20.0: 5.12.1,
    named in its config, lacks `use_kernel_func_from_hub_with_fallback`. It
    runs in its own `.venv-lfm3` that inherits all other packages, so the Qwen
    arms keep transformers 5.5.0.
  - Tokenization of our prompts: median 397 tokens (Qwen 472), maximum 492.
    With thinking off, the template pre-fills `<think></think>`, so it takes
    the Qwen code path.
  - Locally verified: the model loads and data formatting reaches the
    trainer. Not verified locally: its Triton convolution kernel needs a C
    compiler, which the Windows machine lacks. `setup_vast.sh` tests a
    forward + backward pass on the instance.
  - Trainer fix found by the LFM3 test: transformers 5.20 removed
    `warmup_ratio`. The trainer now converts the ratio to `warmup_steps`
    itself, which gives the same schedule in both environments.
- **GPU choice: RTX 5090 32 GB.** Live vast.ai query: best DLPerf per dollar
  (about 330 vs 140 for an A100 SXM4). Training needs about 20 GB at
  per-device batch 16, and results do not depend on the card. The setup
  script now stops if torch lacks kernels for the GPU (Blackwell needs
  torch ≥ 2.7 / CUDA ≥ 12.8), if the Qwen3.5 fast path is inactive, or if a
  GPU forward + backward pass fails. Evaluation and loop batch sizes scale
  with GPU memory.
- **Interruptible rental support.**
  - `vast_onstart.sh` restarts the queue on every container start; a PID
    file prevents double starts. All five cases were tested locally with a
    dummy queue.
  - Checkpoints are saved every 500 steps (1/8 of an arm); learning-curve
    evaluations stay at 1000/2000/3000.
  - When the queue finishes it writes `state/DONE` and stops the instance.
- Status: prepared; next is the rental.

### 2026-12-12: Deduction-v3 GPU session started (setup fixes, throughput changes)

Instance: vast.ai 65484197, RTX 5090 32 GB, interruptible, $0.367/h, image
`pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel`. The queue started at 17:34 UTC
and was restarted twice, at 18:04 and 18:32, for the two throughput changes
below.

- **Setup fixes found on the instance.**
  - The `flash-linear-attention` meta package forces transformers ≥ 5.6.2 and
    huggingface-hub 2.x, which silently replaced the verified pins and broke
    `datasets`. Setup now installs only the kernel package
    (`fla-core==0.6.1 --no-deps`), re-installs the pins and asserts them.
  - The `.sh` files had CRLF line endings, so setup failed at once on Linux.
    `.gitattributes` now forces LF.
  - transformers 5.20 (LFM3 environment) imports
    `torch.distributed.checkpoint.hf_storage` whenever torch ≥ 2.7, but torch
    2.7 ships it only as the private `_hf_storage`. A lazy import alias inside
    `.venv-lfm3` fixes it; Qwen's environment is untouched.
  - One preemption happened during setup; the instance was restarted.
- **Answer-only logits (`--answer-only-logits`).** With completion-only loss,
  prompt positions contribute nothing, yet the stock path builds
  [batch, length, vocab] logits, and Qwen3.5 has a 248k vocabulary.
  `AnswerOnlyLogitsTrainer` projects only the scored positions. The check
  (`check_answer_only_logits.py`, one real batch;
  `results/deduction-v3/checks/`) gave:
  - identical loss for Qwen3.5-2B and LFM3-1.7B;
  - gradient differences of 1.3–1.7%, the same size as the stock path's own
    run-to-run noise (1.0–1.6%), with cosine 0.99997;
  - extra memory at batch 4 down from 15.0 to 10.0 GiB (Qwen).

  Probe at rank 128 with merge:

  | Setting | Full logits | Answer-only logits |
  |---|---|---|
  | Batch 8 + checkpointing | 4.1 samples/s, 19.7 GiB | 6.7 samples/s, 8.1 GiB |
  | Batch 32 + checkpointing | out of memory | 10.9 samples/s, 13.1 GiB |
- **Two training lanes.** With one trainer the process sat at 100% of one CPU
  core while the GPU was busy only about 49% of the time (210 W): it is
  limited by Python kernel dispatch. The scheduler now runs two arms at once,
  each at per-device batch 16 with checkpointing × accumulation 2 (same
  effective batch 32, same loss normalisation). Measured: 5.4–5.7 s per step
  per arm, so about 2.75 s per step combined, versus 3.5 s for one lane.
  GPU at about 93% and 370 W, 25.6 GB used together with one evaluation.
  E1 and E3 restarted from scratch under this setting, so every arm uses one
  configuration throughout.
- **Baselines so far (B1, 1000 natural states):**

  | Model | Parse rate | Sound deduction | Exact target |
  |---|---|---|---|
  | Qwen3.5-2B base | 42.4% | 0.0% | 0.0% |
  | warm-v2 adapter | 99.9% | 4.0% | 1.1% |
- Known risk: fla warns that Blackwell wants Triton ≥ 3.7.1 (torch 2.7.1
  ships 3.3.1) and that older versions can hit illegal memory accesses.
  Nothing has crashed so far. If an arm fails this way, upgrade Triton and
  run `--retry-failed`.
- **Preemptions and migration (2026-12-12/13).**
  - The interruptible instance was preempted five times in about 8.5 hours.
    The queue resumed from checkpoints each time.
  - Hardening added during the run:
    - A local monitor restarts the instance after a preemption.
    - Checkpoints every 250 steps; arms resumed from older checkpoints keep
      the 500 stored in their `trainer_state.json`.
    - One automatic retry per failed job.
  - Evaluator fix: a model output with a cell index outside the grid crashed
    `score_prediction` with an `IndexError`. Malformed output now counts as
    an unsound deduction. The loop evaluator already handled it.
  - After the fifth preemption the host GPU stayed occupied. The disk of a
    stopped instance remains readable through the host's rsync service
    (`vastai copy`; from Windows via WSL `rsync`).
    - A local backup of results, state and logs is in
      `artifacts/vast-backup-65484197/` (now archived on
      `D:\FinetuneArchive\deduction-v3\`).
    - The workspace (5.9 GB) was copied server-side to on-demand instance
      65549467: RTX 5090, Ryzen 7 7800X3D, South Korea, $0.516/h.
    - Setup was rerun, and E1/E3 resumed from steps 3000/3500.
  - Faster on the new host: 4.0–4.2 s per step per arm, versus 5.4 s. The
    trainers are bound by single-core Python dispatch, and the 5 GHz CPU
    helps directly. The GPU now runs at about 495 W.

### 2026-12-13: Deduction-v3 results

The queue finished at 12:31 UTC: 62 of 62 jobs done, none failed. The instance
then stopped itself. The generated tables, with counts for every rate, are in
[experiments/2026-12-deduction-v3/RESULTS.md](experiments/2026-12-deduction-v3/RESULTS.md).
Metrics, predictions, logs and the final adapters are in
`artifacts/results/deduction-v3/` and `artifacts/checkpoints/deduction-v3/`.
Intermediate adapters of E4 and E5 (steps 500–3500, every 500 steps; these arms had no learning-curve evaluations) are archived in `D:\FinetuneArchive\deduction-v3\e4e5-ckpts.tar.gz`. The other intermediate checkpoints were destroyed with the instance.

**Per-step soundness (greedy, first try):**

| Arm | Change vs. reference | B1 natural (1000) | B2 isolated (4×250) | B2 single / subset / locked / fish | V2 old bench |
|---|---|---|---|---|---|
| E0 Qwen3.5-2B base | – | 0.0% | – | – | – |
| E0 LFM3-1.7B base | – | 0.0% | – | – | – |
| E0 warm-v2 (previous best) | – | 4.0% | 1.1% | – | 1.2% |
| E1 hardmix, warm, r32, bf16 | reference | **85.5%** | 43.5% | 92.4 / 57.2 / 19.2 / 5.2 | 91.4% |
| E3 natural mix | data vs. E1 | 85.4% | 25.0% | 95.2 / 0.8 / 2.8 / 1.2 | 91.8% |
| E2 from base | warm start vs. E1 | 82.7% | 42.1% | 90.8 / 54.4 / 17.6 / 5.6 | 91.3% |
| E5 from base, 4-bit QLoRA | precision vs. E2 | 83.5% | 40.0% | 91.2 / 48.8 / 16.0 / 4.0 | 89.5% |
| E4 rank 128 | rank vs. E1 | 85.4% | **47.5%** | 92.8 / 58.8 / **32.0** / 6.4 | 90.7% |
| E6 LFM3-1.7B from base | model vs. E2 | 63.8% | 25.0% | 75.6 / 20.8 / 2.0 / 1.6 | 73.0% |

B1 learning curves (sound at step 1000 / 2000 / 3000 / 4000): E1 59.4 / 71.2 /
82.6 / 85.5; E3 71.4 / 77.7 / 85.0 / 85.4; E2 57.3 / 68.6 / 82.0 / 82.7; E6
56.0 / 57.6 / 61.4 / 63.8.

**Whole-puzzle loops (B3; L1 uses 500 puzzles, 100 per hardest family):**

| Run | Single | Subset | Locked | Fish | Beyond | Total |
|---|---|---|---|---|---|---|
| L0 warm-v2, validator (100 puzzles) | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 | 0/100 |
| L1 E1, validator (greedy + 4 retries at T=0.7) | 17 | 6 | 1 | 0 | 0 | **24/500** |
| L1 E1, free (greedy, unsound steps applied) | 20 | 11 | 6 | 2 | 11 | **50/500** |
| L2 E3, validator (200 puzzles) | 9/40 | 0/40 | 0/40 | 0/40 | 0/40 | 9/200 |

Paired comparisons use the same benchmark states. The test is a two-sided
McNemar exact test on the states where exactly one arm is sound.

- **The clean v3 targets fixed the core problem.** Per-step soundness on
  natural states rose from 4.0% (warm-v2) to 82–86% for every Qwen arm.
- **Data mix (E1 vs. E3).** The two tie on B1, because 90% of natural states
  are singles. On isolated techniques E3 almost never finds subsets (0.8% vs.
  57.2%) or locked candidates (2.8% vs. 19.2%). Hardmix teaches them at no cost
  on singles.
- **Warm start (E1 vs. E2).** It gives +2.8 points on B1 (61 states only E1
  sound vs. 33 only E2, p = 0.005), and no significant difference on B2
  (p = 0.24) or V2. The reading warm-up helps the model read the board. It
  does not teach patterns.
- **Rank (E4 vs. E1).** Rank 128 gives +4.0 on B2 (96 vs. 56, p = 0.001). Almost
  all of it is locked candidates: 32.0% vs. 19.2% (47 vs. 15, p < 0.001).
  Subsets, fish and B1 are unchanged. It cost about 10% more time per step.
- **4-bit QLoRA (E5 vs. E2).** It costs about 2 points on B2 and V2 and nothing
  on B1. That is fine for local runs, but bf16 is no slower on the 5090, so it
  stays the default there.
- **LFM3 (E6 vs. E2).** It is about 19 points behind on B1. It matched Qwen at
  step 1000, then plateaued while Qwen kept improving. That points to the
  Qwen-tuned hyperparameters rather than capacity. A short learning-rate sweep
  (5e-5 / 1e-4 / 4e-4, LoRA on all linear layers, about 1500 steps each) is
  needed before ruling LFM3 out.
- **V2 no longer separates arms.** All Qwen arms score 89.5–91.8% on it. B1 and
  B2 replace it.
- **Failure analysis** (`analyze_failures.py`, reports in
  `results/deduction-v3/failures/`):
  - About 90% of unsound answers claim a pattern that does not exist on the
    board. Only about 10% have the right pattern with wrong eliminations.
  - The typical case is a hidden single declared unique when the digit has 2–4
    candidate cells in the unit (67 of E1's 88 failures on B1 singles). The
    current witness lists only the chosen cell, so writing it requires no
    check.
  - About half of the failed placements still put the correct digit.
  - When a technique is unknown, the model claims a familiar one instead (E3:
    548 of 750 B2 failures claim a rule not available in that state). It never
    abstains.
  - The targets serialise the conclusion first (`eliminations, placements,
    technique, witness`), so the model commits before it justifies.
- **Whole puzzles.**
  - Validator mode solved 24/500, against 0/100 for warm-v2. The validator
    keeps the board clean: 4,933 of 4,934 filled cells were correct.
  - It gets stuck early. 433 of 476 stuck runs still had 40 or more empty
    cells, and B1 soundness drops from 97–100% at 0–29 empty cells to 76–79%
    at 40–59. Sparse states also have the fewest training rows: 9.9k at 50–59
    empty, against 22.9k at 40–49.
  - Retries rarely rescue a state, because the errors are systematic. 99% of
    visited states needed only a single.
  - **Free mode solved more (50/500), all 50 exactly matching the solution.**
    41 of those 50 contained steps whose witness was invalid but whose
    conclusion was right. The validator rejects such steps, while free mode
    keeps going.
  - The other 450 free runs corrupted the board: 20% of filled digits were
    wrong, and 276 runs made their first unsound step within 5 steps.
  - The independence projection (0.04%) was far too pessimistic: a bad
    justification often still has a correct conclusion.
- **Conclusion.** The model now produces structurally correct deductions and
  is usually right on singles, but its justifications are weaker than its
  answers. It does not check uniqueness, and it fails most on sparse early
  states. Hard techniques matter less than this for whole puzzles, because
  runs rarely get past the opening.
- **Decision rules fixed in advance (PLAN.md), applied:**
  - Stage 2 passed (B1 ≥ 95%, every B2 technique ≥ 90%)? **No.** B1 is 85.5%,
    and only singles reach 90% on B2.
  - Try Stage 4 (first-try loop soundness ≥ 99.5%)? **No.** It is 84%.
  - Natural vs. hardmix: **keep hardmix.** Natural does not win B1 (−0.1), and
    hardmix gains far more than 10 points on hard techniques.
  - Warm start: **keep.** B1 +2.8 is above the 2-point threshold.
  - 4-bit: within 2 points. Not used for training on rented GPUs anyway.
  - Rank: the rule says **keep rank 32**, because the overall B2 gain is +4.0,
    below the 5-point threshold. **Deviation:** the gain is concentrated in
    locked candidates (+12.8, p < 0.001), so the next run uses rank 128
    anyway. This is noted here so the choice is not mistaken for a passed
    rule.
  - Good on B1 but poor in the loop: **triggered.** The next round should
    train on the model's own solve paths. This is item 5 below, moved up to
    run alongside items 1–2.
  - Fish lagging: **triggered.** Raise the fish share and add a size
    curriculum.
- **Recommended next run** (Qwen3.5-2B, warm start, bf16, rank 128):
  1. Witness first, with explicit evidence. For a hidden single, list every
     cell of the unit where the digit is a candidate. For locked candidates
     and fish, list the candidate positions per base unit. Serialise the
     witness before the conclusion. This targets the uniqueness check that
     fails. Check the free-mode solve rate as well, so that tying the answer
     to the written reasoning does not cost solving ability.
  2. More sparse early states (40–60 empty cells) in training. Every puzzle
     starts there.
  3. Shift the mix toward locked candidates and fish. Singles are saturated
     on B2 (92%). Fish needs more distinct puzzles rather than more repeats.
  4. Train longer, about 6000 steps. The curves were still rising.
  5. Train on the model's own solve paths, as required by the loop decision
     rule. Run E1 (or the new model) through the loop, collect the states it
     actually visits, especially the ones it got stuck on, and label them with
     the engine's canonical deduction. Later, use the engine as the reward for
     RL or rejection sampling.
- All improvement ideas, including these five and the later findings about
  assumptions baked into v3, are now kept in
  [`experiments/IDEAS.md`](experiments/IDEAS.md). Future arms are built from
  that list.
- Cost: the vast.ai balance went from $21.98 at 00:06 UTC to $15.37 after the
  run, i.e. $6.61 for the second half. The total for the session was about
  $9–10. Instance 65484197 was destroyed after the migration. Instance
  65549467 was destroyed after the download.

### 2026-12-13: Lenient (conclusion-only) evaluation

Strict validation rejects a step whose witness is wrong, even when its
conclusion is right. Free mode (Stage 4) accepts both, and so solved more
puzzles than Stage 3 (50 vs. 24 of 500). To measure the model's answers
separately from its justifications, the evaluators gained a lenient view.

- **What counts as correct.** A step is correct when its conclusion is true:
  every placement matches the solution and no elimination removes the solution
  digit. Each puzzle has a unique solution, so a true conclusion is one that
  follows from the state. The witness is still checked and logged, so the gap
  to strict validation stays visible. Strict validation remains the main
  metric, because the project's goal is deductions the model can justify, and
  Stages 5–6 have no outside validator. The lenient numbers are a diagnostic.
- **Code.**
  - `evaluate_sudoku_loop.py --mode lenient`: Stage 3 with the conclusion
    check instead of the witness check. Default 3 retries (4 attempts per
    state); retries are sampled at T=0.7.
  - **Attempt budgets.** `validator` and `lenient` metrics now include
    `attempt_budgets`: solved puzzles, mean progress and accepted states for
    every budget of 1 .. retries+1 attempts per state. They are derived from
    the one run. A smaller budget follows exactly the same path until the
    first state that needs more attempts, so a puzzle counts as solved at
    budget k when every state on its path was accepted within k attempts.
  - Each logged step now records `accepted`, `attempt_reasons` (per attempt:
    `ok`, `true_conclusion`, `false_conclusion`, `unsound`, `inapplicable`,
    ...) and `cells_placed`.
  - `evaluate_sudoku_deductions.py` reports `true_conclusion` per prediction
    and `true_conclusion_rate` per group. `sudoku_engine.solve_state` and
    `conclusion_true` provide the check.
  - `test_sudoku_loop.py` covers lenient mode: a lucky guesser with bogus
    witnesses is accepted; a model that is wrong on the first attempt and
    right on the retry is solved at budget 2 but not 1; one that is always
    wrong gets stuck after 4 attempts. All evaluator tests pass.
- **Offline re-scoring of the saved run (no GPU).**
  - Strict L1 by attempt budget, from the saved predictions
    (`L1-best.validator.budgets.metrics.json`):

    | Attempts per state | 1 | 2 | 3 | 4 | 5 |
    |---|---|---|---|---|---|
    | Puzzles solved (of 500) | 9 | 13 | 16 | 18 | 24 |
    | States accepted (of 5,811 visited) | 84.1% | 87.1% | 88.9% | 90.6% | 91.8% |

    With one greedy attempt and the strict check, E1 solves 9; free mode with
    the same single greedy attempt solves 50.
  - L2 (E3) is 9/200, not 9/500 as first reported: it ran on 40 puzzles per
    family. Its 9/40 on singles-only puzzles is in line with E1's 17/100.
    Retries add nothing for E3: all 9 were solved on first attempts.
  - Single-step lenient rates (`rescore_lenient.py`; `<arm>.<bench>.lenient.json`):

    | Arm | B1 sound → true conclusion | B2 sound → true conclusion |
    |---|---|---|
    | E1 | 85.5% → 93.2% | 43.5% → 75.9% |
    | E4 | 85.4% → 94.6% | 47.5% → 79.0% |
    | E2 | 82.7% → 91.7% | 42.1% → 72.7% |
    | E5 | 83.5% → 92.4% | 40.0% → 70.7% |
    | E3 | 85.4% → 92.1% | 25.0% → 55.3% |
    | E6 | 63.8% → 84.1% | 25.0% → 67.2% |

  - **Chance baseline.** For eliminations, "true" is a low bar, because most
    candidates in a cell are not the solution. For E1's unsound answers, a
    conclusion of the same shape with random digits would be true 32–40% of
    the time. The observed rate is 50–58% (E4: 60–71%). So the model does have
    above-chance knowledge of the answer even when its justification is
    invalid. But B2 lenient rates for locked candidates and fish (60–70%)
    are only moderately above that chance level.
- **Next session.** Run `--mode lenient` on the best adapter next to the
  strict validator. The gap between the two solve rates is the measure the
  witness-first format should close.
- **Planned, not run: lenient loop on E1.** About 20 minutes on a rented
  RTX 5090. It can also run on the local RTX 4070: bf16, `--batch-size 32`,
  the torchao shim from the local smoke runs. The 4070 has no `fla` /
  `causal-conv1d` kernels, so the estimate is roughly 4–8× slower than the
  5090: about 20–35 minutes for 100 puzzles (`--limit 20`), 1.5–3 hours for
  all 500. The GPU is fully busy throughout. Start with 100 puzzles; the
  first rounds give the real speed.

  ```powershell
  python evaluation\evaluate_sudoku_loop.py --mode lenient --limit 20 --precision bf16 --batch-size 32 --adapter artifacts\checkpoints\deduction-v3\E1-hardmix-warm --puzzles artifacts\datasets\deduction-v3\bench-loop.jsonl --predictions artifacts\results\deduction-v3\L3-E1.lenient.predictions.jsonl --metrics artifacts\results\deduction-v3\L3-E1.lenient.metrics.json
  ```


### 2026-12-13: Deduction-v4 preparation (CPU only; not run)

Looking back at v3 turned up choices that nobody had made on purpose. The
full list, with evidence, is in [`experiments/IDEAS.md`](experiments/IDEAS.md).
The reasoning, arms and decision rules are in
[`experiments/2026-12-deduction-v4/PLAN.md`](experiments/2026-12-deduction-v4/PLAN.md),
the steps in its `RUNBOOK.md`.

- **Findings that shaped v4.**
  - **Answer key order.** The v3 answer order (`eliminations, placements,
    technique, witness`) came from `json.dumps(sort_keys=True)`.
  - **Witness has no evidence.** The hidden-single witness only restates the
    claim.
  - **Coordinates.** Answers used 0-based cell indices while the prompt labels
    `r1c5`.
  - **Tie-break.** It preferred the lowest cell index. 117 of E1's 855 sound B1
    answers were valid but not the target. Wrong single claims fell before the
    target cell in 41 of 67 cases, against 49.5% for a random cell (p ≈ 0.06).
  - **Mix.** It balanced techniques but not game phase: 9.9k rows at 50–59 empty
    vs 22.9k at 40–49.
  - **E1's learning curve on B1** at steps 1000–4000 was 59.4 / 71.2 / 82.6 /
    85.5%.
- **Code.**
  - **`evaluation/deduction_format.py`** defines the answer formats:
    - `v3`;
    - `v4`: technique, then a `scan` of every empty cell of the unit with its
      candidates, then `positions`, `place` and `eliminate`, in the prompt's
      coordinates;
    - `v4think`: the same evidence inside `<think>`;
    - `answer`: conclusion only, for zero-shot baselines.

    It also holds the converter back to the validator's deduction dict, the
    evidence checker, and the v4 target choice (easiest family, then the
    smallest evidence, ties at random).
  - **`evaluation/build_deduction_v4.py`** has two steps:
    - `prepare` selects phase × family states;
    - `train-data` adds the model's own loop states (stuck ×3) and writes the
      same rows in every format.
  - **Evaluators** gained `--answer-format`, `--thinking`, a per-phase
    breakdown and `evidence_correct`. The loop gained `--record-states` and a
    free-mode majority vote (`--vote`).
  - **`train_sudoku.py`** validates and renders every format. With thinking on,
    the prompt ends in `<think>\n` and the evidence stays in the training text.
- **Data built locally.** `artifacts/datasets/deduction-v4/` holds:
  - 96,000 + 510 engine-path states;
  - B1/B2 in every format (same states and ids as v3);
  - 400 states for the thinking baseline;
  - 1,000 training puzzles for collecting the model's own states.

  Leakage checks are all 0. The `prepare` step took 612 s.
- **Tests.** `test_deduction_format.py` (new) and the extended
  `test_sudoku_loop.py` pass, as do the engine, dataset, eval and OpenRouter
  tests.
- **Planned session.**
  1. E1 collects its own loop states.
  2. Meanwhile: the lenient loop on E1 (X1) and untrained Qwen with thinking
     off vs on (X3).
  3. Two arms on the same states, rank 128, 6,000 steps: **E7** (v4 format)
     and **E9** (v3 format, the control). An optional **E10** puts the v4
     evidence in the thinking block.
  4. B1/B2, then the strict, lenient and free loops on 500 puzzles for each
     arm.
  5. A 5-vote free loop on the arm with the most strict one-attempt solves.

  Estimated 8–9 GPU hours, about $4–5 (with E10 about $5–7). Not rented yet.
- **Not verified locally:** the GPU smoke test. Per the agreement not to use
  the local GPU without asking, it runs first on the rented instance.

### 2026-12-17: Deduction-v4 queue and LFM3 selection prepared on CPU

- Status: preparation only. No rental, GPU training or v4 benchmark results.
  The current queue replaces the proposed E9 control with E10 and E11.
  See [PLAN.md](experiments/2026-12-deduction-v4/PLAN.md) and
  [RUNBOOK.md](experiments/2026-12-deduction-v4/RUNBOOK.md).
- E7 and E10 use Qwen3.5-2B with the candidate-lite merge, E11 uses
  LiquidAI/LFM3-1.7B without Sudoku warm-up. All use BF16, LoRA rank 128,
  effective batch 32, seed 42, 96,000 rows, two epochs and 6,000 steps.
  E7 uses v4 and E10/E11 use v4think. E1 collection and the final data
  build are queued on the rental. No synthetic failed hypotheses.
- E11a/b/c pause at 1,500 of 6,000 steps with peak rates 1e-4/2e-4/4e-4,
  180 warmup steps and cosine decay. A validation-only comparison selects
  the checkpoint to continue under `artifacts/checkpoints/deduction-v4/E11-lfm3-v4think`.
  Results and decision record go under `artifacts/results/deduction-v4`.
- CPU checks: prepared data hashes verified. All 510 v4think validation
  targets round-tripped through the evaluator, including 135 hidden singles.
  These puzzles have zero overlap with the training states, collection
  puzzles or B1/B2/loop benchmarks. The original loop test attempted to
  reset CUDA memory statistics with a mock model. It now skips that call.
  The CPU resume test initially compared different evaluation schedules.
  Matching the evaluation steps yielded identical final adapter weights.
  A tiny CPU integration test also exercised the LFM3 tokenizer, completion
  loss, pilot save and full-state continuation. No real model was trained.
- Queue preview: `python experiments/2026-12-deduction-v4/run_experiments.py --dry-run`.
  The 33-job GPU smoke run must pass before the 36-job full queue starts.

### 2026-12-17: Deduction-v4 rental and setup

- Vast.ai instance 66485307, started 20:44:57 UTC, on-demand RTX 5090,
  Ryzen 9 9950X, 90 GB, $0.59333/h including disk, plus transfer.
  Image `pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel`. The transferred
  archive verified as SHA-256 `d7c4a184c55c311a9930a61195970e8b7f895fa3cfb260e4f5a320847d535060`.
- First attempt to start the budget guard stopped before setup because
  `/etc/environment` contained an unquoted NVIDIA_REQUIRE_CUDA expression.
  Updated budget_guard.sh and vast_onstart.sh locally and on the instance to
  use only the two Vast container variables from the onstart hook. Both
  script hashes matched. The guard started with arguments `1797540297 0.593334`
  and deadline 2026-12-18 11:04:29 UTC. Confirmed the process and checked
  read access to this instance with the container CLI.
- Remote workspace `/workspace/Finetune`. The detached launch script runs
  `setup_vast.sh`, then `python -u experiments/2026-12-deduction-v4/run_experiments.py --smoke --retry-failed`,
  then `vast_onstart.sh` only if both succeeded. Smoke outputs use
  `deduction-v4-smoke` and `state-smoke`. No local GPU jobs.

### 2026-12-17: Deduction-v4 GPU checks and smoke start

- Both pinned models passed forward and backward checks on the rented
  5090 (Qwen loss 2.802, LFM3 loss 3.753). The Qwen fast path is active.
  The kernels warn about Triton 3.3.1 on Blackwell. Kept the torch 2.7.1
  environment from v3 for the smoke test. CPU reference tests on the
  instance passed on 40 puzzles and 66,948 deductions.
- In the isolated LFM3 environment, pip initially selected huggingface_hub
  2.8.0, conflicting with datasets 4.3.0. Installed 1.33.0 before the LFM3
  smoke jobs. The environment passed pip check and SFTTrainer import.
- Smoke queue started 20:52:25 UTC. It builds 640 training rows, uses at
  most 64 for training, batch 2 × accumulation 16, six updates per final
  arm. LFM3 pilots pause after three. No smoke scores are benchmarks.

### 2026-12-17: Deduction-v4 smoke passed and full queue launched

- At 21:05:33 UTC all 33 smoke jobs had completed, with zero skipped
  and zero failed. LFM3 resumed from `E11b/checkpoint-3` at 2e-4 to step
  6. The test data fingerprint was
  `42b2c155ef458ef5f493777ac902de950681e98aab8cb69d93b10a1d87a9d20a`.
  The local smoke summary, decision and DONE record are under
  `artifacts/results/deduction-v4-smoke/`. This test only checks execution.
- The full 36-job queue started at 21:05:33 UTC, via
  `bash experiments/2026-12-deduction-v4/vast_onstart.sh` (one training
  lane and one evaluation lane). Initial jobs: E1 C1-collect.validator
  on the 1,000 training puzzles and X1 on the 500 loop puzzles.
  Full training uses the v4mix split, batch 32 effective, 6,000 steps
  per final arm, and independent E11 selection at 1,500. See PLAN.md
  for the protocol. Final metrics and dataset fingerprint pending.

### 2026-12-18: Deduction-v4 results

The queue finished at 15:17 UTC: 36 of 36 jobs done, none failed, then the
instance stopped itself. It was restarted once to pack the results
(`deduction-v4-results.tar.gz`, SHA-256
`86f76b64a7ed4196ac9064ff4706268fa8e1eb8d8da77ab73ed858f959d4838f`, verified
after download) and then destroyed. Cost about $9.50. Tables with counts:
[experiments/2026-12-deduction-v4/RESULTS.md](experiments/2026-12-deduction-v4/RESULTS.md).
Metric copies are in `experiments/2026-12-deduction-v4/results/`. Predictions,
logs and final adapters are in `artifacts/results/deduction-v4/` and
`artifacts/checkpoints/deduction-v4/`. Intermediate checkpoints were
destroyed with the instance.

**Changes during the run.** The budget guard was extended to 20:23 UTC (full
balance minus a $1 reserve). On user request the LFM3 learning-rate sweep was
cut short: E11a (1e-4) reached only 48.6% sound on the 510 validation states
at step 1500, so E11c (4e-4) was skipped and E11b (2e-4, same rate as E10)
continued straight to step 6000 without its own validation. The selection file
is marked `manual`. Skip markers are kept in `state/skip-markers/`.

**Per-step soundness (greedy):**

| Arm | B1 natural | B2 isolated | B2 single / subset / locked / fish |
|---|---|---|---|
| E1 (v3 best) | 85.5% | 43.5% | 92 / 57 / 19 / 5 |
| E7 Qwen, v4 | **90.1%** | **62.0%** | 96 / 72 / 41 / 39 |
| E10 Qwen, v4 evidence in `<think>` | 88.8% | 60.5% | 94 / 67 / 40 / 40 |
| E11 LFM3, v4 evidence in `<think>`, no warm start | 89.0% | 57.9% | 94 / 55 / 43 / 40 |

**Whole puzzles (500 loop puzzles):**

| Arm | strict@1 | strict@5 | lenient@1 | lenient@4 | free |
|---|---|---|---|---|---|
| E1 (v3 best) | 9 | 24 | 49 | 245 | 50 |
| E7 | 22 | **75** | **64** | 241 | 58 |
| E10 | 15 | 67 | 53 | 245 | 53 |
| E11 | **26** | 69 | 62 | **279** | **66** |

Free mode with a 5-sample majority vote on E11 (best strict@1): **78/500**
(37 / 13 / 10 / 8 / 10 by hardest family).

**Conclusions.**

- v4 works: E7 beats E1 on B1 (McNemar p = 0.0002) and strict@1 (p = 0.004),
  and B2 locked candidates and fish rose from 19% and 5% to about 40%.
- The thinking block does not help Qwen (E10 vs E7: B1 p = 0.19, strict@1
  p = 0.09, both in E7's favour).
- LFM3 is the better whole-puzzle model with the same format: E11 vs E10
  strict@1 26 vs 15 (p = 0.007), lenient@4 279 vs 245, despite no warm start.
  Per step it ties (B1 p = 0.92) and answers in 2.3 s vs 4.2 s. Its weak spot
  is B2 evidence (78% vs 93%).
- Majority vote adds 12 free-mode solves for E11, mostly on harder families.
- E7's B1 curve was still rising at step 6000 (72.9 / 83.3 / 88.0 / 90.1%).
- Claiming remains the weakest single rule (40–46% sound on B1).
- Diagnostics: X1 (E1 lenient) 245/500 with 4 attempts; X3 untrained Qwen
  with its own thinking fails almost completely (0.2% vs 53.8% true
  conclusions without thinking).
- Throughput: one training saturates the 5090 (mean utilisation 98%);
  parallel evaluation slows training, so more lanes on one card do not help.
  Next speed-ups are sequence packing and one job per GPU on a multi-GPU host
  (see experiments/IDEAS.md).

### 2026-12-18: Engine extended to every puzzle (CPU only)

The engine knew four families (singles, subsets, locked candidates, basic
fish); 39% of the 300k pool (117,740 puzzles) and 100 of the 500 loop
benchmark puzzles stalled ("beyond"). New, opt-in families in
`evaluation/sudoku_advanced.py`, easiest first:

| Family | Kinds |
|---|---|
| `finned_fish` | finned and sashimi fish, sizes 2–4 |
| `wing` | `xy_wing`, `xyz_wing`, `w_wing` |
| `uniqueness` | `unique_rectangle` types 1/2/4, `bug_plus_one` (assume one solution) |
| `chain` | alternating inference chains with grouped nodes: `x_chain` (one digit; skyscraper, kite, empty rectangle), `xy_chain`, `aic` |
| `als` | `als_xz` |
| `contradiction` | assume a candidate, derive singles (and nested contradictions) until the board breaks; complete, so every unique-solution puzzle is solvable |

- **Independent checks.** `evaluation/validate_advanced.py` recomputes each
  conclusion from the witness (exact eliminations/placements required) and
  is called by `validate_witness`. Contradiction steps are re-validated
  recursively in the hypothetical state; uniqueness arguments are not
  allowed inside a contradiction.
- **Selectable.** Defaults stay basic, so earlier datasets and benchmarks
  rebuild unchanged (the engine still matches all 21,495 historical trace
  states). `select_techniques(include, exclude)` and the
  `--techniques` / `--exclude-techniques` flags of `grade_puzzles.py`
  choose families and drop families, kinds or rule keys (for example
  `--techniques all --exclude-techniques uniqueness,contradiction`).
- **v4 answer format** for every new kind (`deduction_format.py`): cells with
  candidates as `r1c2:58`, chain nodes as `5@r1c2` or `5@r1c2|r1c3`,
  contradictions as `assume` + `steps` + `broken`. Round-trips exactly and
  passes the evidence check.
- **Results.** All 100 beyond benchmark puzzles, 5,000 beyond puzzles from
  the pool (1,000 of them with every step re-validated) and the hardest
  known puzzles (Easter Monster, AI Escargot, Inkala 2012) solve, with every
  step checked against the known solution. Hardest family over the 5,000:
  chain 2,422, wing 1,121, finned fish 981, uniqueness 227, contradiction
  217, ALS 32. Grading 5,000 took 7.5 min on 8 CPU workers.
- **Caveat for training.** Nested contradictions on extreme puzzles get very
  long (Easter Monster: median 893, max 31,258 characters per answer); a
  dataset builder must cap answer length or exclude `contradiction`.
- Tests: `evaluation/test_sudoku_advanced.py` (validity and truth of every
  enumerated deduction, tampered witnesses rejected, nested contradictions,
  technique selection, v4 round-trip).

### 2026-12-28: Deduction-v5 dataset built (CPU only)

Plan and open decisions: `experiments/2026-12-deduction-v5/HANDOFF.md`.
Builder: `evaluation/build_deduction_v5.py`; outputs in
`artifacts/datasets/deduction-v5/`, in the `v4think` format E11 uses.

- **Pool.** 400,000 new puzzles (`sudoku-generator --count 400000 --seed
  2026122801`), none in an earlier dataset. 23,100 puzzles that stall with the
  basic techniques were solved with finned fish, wings and chains; 94.8% of
  them solve completely.
- **Training set** `train-v5mix-path.v4think.jsonl` (`085926e13893d68b`):
  96,002 train and 516 validation rows from 78,431 training puzzles.

  | | v4 | v5 |
  |---|---|---|
  | 50+ / 40-49 / 30-39 / 20-29 / 0-19 empty | 31 / 28 / 19 / 11 / 12% | 37 / 35 / 16 / 7 / 5% |
  | single / subset / locked / fish | 63 / 17 / 13 / 8% | 60 / 13 / 10 / 5% |
  | chain / wing / finned fish | none | 6 / 3 / 3% |

  Chain targets have at most 10 nodes. 881 rows are symmetry copies, all wings
  at 50+ empty cells (only 540 distinct states there).
- **Stage 2b** `bench-isolated-2b.v4think.jsonl`: the 1,000 B2 rows unchanged,
  then 250 isolated states each for finned fish, wings and chains (chains: 125
  `aic`, 75 `x_chain`, 50 `xy_chain`).
- **Own states are still missing.** `collect-loop.jsonl` holds 1,000 new
  training puzzles for E11's strict and lenient loops (`--record-states`, needs
  a GPU). `train-data --own-states ... --name v5mix` then replaces about a
  quarter of the rows and keeps the mix; tried with E1's v4 logs.
- **Checks.** `build_deduction_v5.py verify` re-checked every row with the
  independent validator (conclusion, evidence, no easier technique available):
  no errors, no duplicate states, no training puzzle in a benchmark,
  validation or earlier dataset. The trainer reads the set; the longest row has
  798 LFM3 tokens (limit 1,280). Tests: `evaluation/test_deduction_v5.py`.

```powershell
python evaluation\grade_puzzles.py --input artifacts\datasets\pools\pool-2026122801.jsonl --output artifacts\datasets\pools\pool-2026122801.graded.jsonl --workers 8
python evaluation\build_deduction_v5.py grade-advanced --graded artifacts\datasets\pools\pool-2026122801.graded.jsonl --output artifacts\datasets\pools\pool-2026122801.advanced.jsonl
python evaluation\build_deduction_v5.py prepare --graded artifacts\datasets\pools\pool-2026122801.graded.jsonl --advanced artifacts\datasets\pools\pool-2026122801.advanced.jsonl
python evaluation\build_deduction_v5.py train-data
python evaluation\build_deduction_v5.py verify
```
