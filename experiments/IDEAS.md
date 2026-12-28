# Improvement backlog

One list of every improvement idea, with the evidence behind it. New training
arms are assembled from these IDs. When an idea goes into an arm, set its
status to `in <arm>` and add the result once it is known. Keep rejected ideas
here with the reason, so they are not re-proposed by accident.

Status values: `idea` (not yet planned), `planned` (chosen for the next
session), `in <arm>`, `done` (diagnostic finished, result noted), `rejected`.

Goal for now: whole-puzzle performance in Stage 3 (strict validator loop) and
Stage 4 (free loop). Baseline is now E11 (deduction-v4, LFM3, evidence in
`<think>`): B1 89.0%, B2 57.9%, strict@1 26/500, strict@5 69/500, lenient@4
279/500, free 66/500 (78/500 with a 5-vote majority). Best Qwen: E7, B1 90.1%,
B2 62.0%, strict@5 75/500. Earlier baseline E1 (v3): B1 85.5%, B2 43.5%,
strict 24/500, free 50/500.

## Format and targets

These change what the model is taught to write. They are corrections to
choices made by accident in v1–v3, not extra data.

| ID | Idea | Evidence | Status |
|---|---|---|---|
| F1 | **Evidence before conclusion.** Set the field order on purpose: technique, evidence, then placements/eliminations. | The current order (`eliminations, placements, technique, witness`) comes from `json.dumps(sort_keys=True)` in `canonical()` (`evaluation/sudoku_engine.py`). Nobody chose it. The model commits to a digit and then justifies it; answers are better than justifications (lenient B1 93.2% vs strict 85.5%). | done: E7 vs E1 B1 90.1 vs 85.5% (p = 0.0002), strict@1 22 vs 9 (with F2/F5/F6/D/T, not isolated) |
| F2 | **Checkable evidence in the witness.** Hidden single: every cell of the unit where the digit is still a candidate (must be exactly one). Locked candidates and fish: candidate positions per base unit. | Today's hidden-single witness only restates the claim: `{"unit":{"cells":[4],"digits":[8],"unit":{"box":1}}}`. 67 of E1's 88 B1 single failures are "hidden single not unique", the check that is never written down. | done (part of v4): B2 locked 19 → 41%, fish 5 → 39% (E1 → E7) |
| F3 | **Evidence inside `<think>`, conclusion JSON after it.** Uses Qwen3.5's own reasoning slot instead of an empty block. Depends on X4. | Thinking has been off since the first commit (`e311e26`, 2026-09-14) without a recorded reason; we pre-fill an empty `<think></think>`. | done: no gain for Qwen (E10 vs E7 B1 88.8 vs 90.1%, strict@1 15 vs 22, p = 0.09). LFM3 with it is the best whole-puzzle arm (E11) |
| F4 | **Evidence as short templated English** (same engine content as F2). Comparison arm only, to test whether English draws on pretraining. | No earlier run trained on natural-language reasoning. Expected: ties or loses slightly, about 2× the tokens. Free-form prose from a teacher model is rejected (see below). | idea |
| F5 | **Choose the target on principle, not by position.** Random among valid deductions of the easiest family, or the one with the smallest evidence. Keeps easiest-family-first. | The tie-break is family, size, naked before hidden, then lowest cell index. 117 of E1's 855 sound B1 answers (14%) were valid but not the target and count as errors in the loss. Wrong single claims pick a cell before the target in 41 of 67 cases vs 49.5% for a random cell (suggestive, p ≈ 0.06). | in E7, E10, E11 (not isolated) |
| F6 | **Answer in the prompt's coordinates** (`r1c5`, `b2`) instead of 0-based cell indices. Part of the v4 format. | The prompt labels rows and columns r1–r9 / c1–c9, but v1–v3 answers used cell indices 0–80 and 0-based units, so the model had to convert. Found while building v4. | in E7, E10, E11 (not isolated) |

## Data

| ID | Idea | Evidence | Status |
|---|---|---|---|
| D1 | **Mix by phase × technique,** not technique alone. Several times more 45–59-empty states; set shares from where loop runs fail. | Hardmix rows: 9.9k at 50–59 empty vs 22.9k at 40–49. Puzzles start at 50–59 empty (499/500 loop puzzles), so that band is each puzzle's first few steps, and hardmix's 55% non-single quota pulls from mid-game. 433 of 476 stuck strict runs had ≥40 empty cells; B1 soundness there is 76–79%. | in E7, E10, E11 (not isolated) |
| D2 | **The model's own loop states,** including stuck ones, labelled by the engine. | Training and benchmarks only use the engine's easiest-first path; loops visit other boards. The deduction-v3 decision rule "good on B1, poor in the loop" triggered. | in E7, E10, E11 (not isolated) |
| D6 | **More claiming.** | Weakest rule on B1 in v4: 40–46% sound (E7/E10/E11) vs 88% hidden singles. | idea |
| D7 | **Advanced techniques in training** (finned fish, wings, uniqueness, chains, ALS, contradiction). | 100/500 loop puzzles and 39% of the pool need them; strict loop solves 1–7/100 there. Engine, validator and v4 format done 2026-12-18 (README); every puzzle is now solvable. Cap answer length; deep contradictions are long. | planned for v5 (dataset built 2026-12-28) |
| D8 | **Singles on sparse boards, round 2.** Own loop states from E11 (v4's came from E1) on fresh training puzzles, failures weighted up; more singles at 40+ empty, fewer states under 30 empty; advanced techniques capped at about 10–15% of rows. | 419 of E11's 431 stuck strict runs ended with a single available, 348 at 40+ empty cells. First-try soundness on single states there is 80–84% vs 97–99% under 30 empty. | planned for v5 (mix built 2026-12-28; E11 states still need a GPU run) |
| D3 | **More locked candidates and fish,** from more distinct puzzles (not symmetry repeats), with a fish size curriculum. | B2: locked 19.2%, fish 5.2%. Decision rule "fish lagging" triggered. Low priority for whole puzzles: 99% of loop states only need a single. | idea |
| D4 | **Boards with a wrong digit** (what free mode produces after an error), with some useful target. | Free mode never recovers from a wrong placement; the model has never seen such a board. Speculative: the right target is unclear. | idea |
| D5 | **Sparser starting puzzles** (60+ empty cells). | The pool has almost none (1 training row). Low priority: the benchmark puzzles start at 50–59. | idea |

## Training setup

| ID | Idea | Evidence | Status |
|---|---|---|---|
| T1 | **Train longer** (~6000 steps), with the extra steps spent on new boards (D1/D2), not a third pass. | E1 B1 soundness at steps 1000/2000/3000/4000: 59.4 / 71.2 / 82.6 / 85.5%. Eval loss 0.0434 → 0.0419 over the last 500 steps; train ≈ eval loss, no overfitting. | done: E7 B1 at 1500/3000/4500/6000 steps 72.9 / 83.3 / 88.0 / 90.1%, still rising |
| T2 | **Rank 128.** | E4 vs E1 on B2: 47.5 vs 43.5%, McNemar 96/56, p = 0.001; locked 32.0 vs 19.2%. | in E7, E10, E11 (not isolated) |
| T3 | **Keep the warm start** (candidate-lite merged), accepting that a new format (F1–F3) must partly be unlearned. | E1 vs E2 on B1: 61/33, p = 0.005. | in E7, E10 (LFM3 has no warm start) |
| T4 | **Larger model, same family.** | Only if F/D/O plateau. ≥2× slower training and inference. | idea |
| T5 | **LFM3 as the main model,** with warm start (a candidate-lite pretraining on LFM3) and a tested learning rate (2e-4 vs 4e-4). | E11 (no warm start) beat E10 on strict@1 26 vs 15 (p = 0.007) and lenient@4 279 vs 245, ties B1 (p = 0.92), 1.8× faster per answer. Warm start gave Qwen +1–3 points in v3. 1e-4 was clearly too low (48.6% at step 1500). | idea |
| T6 | **Sequence packing** (padding-free batches). | v4 rows vary in length; padding costs compute. One training already saturates the 5090 (98% mean), so packing saves time and money, unlike more lanes. Needs a check that loss masking stays correct. | idea |
| T7 | **One job per GPU on a multi-GPU host** (e.g. 3–4× 5090), with a GPU assignment per queue lane. | Arms are independent. Same GPU-hours, about a third of the wall time. Parallel jobs on one card only share it (E7 slowed from 2.6 to 4.8 s/step during an evaluation). | idea |

## Objective

| ID | Idea | Evidence | Status |
|---|---|---|---|
| O1 | **Rejection-sampling fine-tuning:** sample from the best model, keep only answers the engine verifies, train on them. | Errors are systematic: strict solves only go 9 → 24 from 1 to 5 attempts. Stage 4 needs ~99.9% per step vs ~84% first-try now. Supervised fine-tuning alone is unlikely to close that. | idea |
| O2 | **RL (e.g. GRPO) with the engine as reward.** With F2 evidence, each line can be rewarded, not just the conclusion. | As O1; stronger ceiling, more engineering. After O1. | idea |

## Inference (no training)

| ID | Idea | Evidence | Status |
|---|---|---|---|
| I2 | **Majority vote over several samples** (Stage 4). Legitimate: no outside check. | Wrong answers are still true more often than chance (50–71% vs 32–41%), so votes may concentrate on true conclusions. | done (V1 on E11): free 66 → 78/500, gains mostly on harder families |

## Evaluation and measurement

| ID | Idea | Evidence | Status |
|---|---|---|---|
| M1 | **Report B1 by phase,** and add a benchmark that uses the loop's real board mix. | B1 samples every solve step equally, which overweights the endgame (0–29 empty: 97–100%) and hides the opening (76–79%). | done: `by_phase` in the evaluator |
| M2 | **Headline metrics:** strict loop solves at one attempt, the lenient loop, and free mode, next to B1/B2. | B1 picked E1 but tracks whole-puzzle results poorly. | done: in RESULTS.md since v4 |
| M3 | **Track valid-but-not-target answers** (`exact_target` is already in the predictions). | Needed to see whether F5 changes behaviour. | done: `exact_target`, plus `evidence_correct` for v4 |

## Diagnostics to run before or in the next session

| ID | Check | Needs | Status |
|---|---|---|---|
| X1 | Lenient loop on E1 (built, not run). Command in README, 2026-12-13 lenient entry. | GPU (~20–35 min per 100 puzzles on the 4070, ask first) | done: 49 / 101 / 176 / 245 of 500 at 1–4 attempts |
| X2 | Learning curve from the archived E4/E5 checkpoints (steps 500–3500, `D:\FinetuneArchive\`) on B1/B2. E1 already has 1000/2000/3000. | GPU, ~30–45 min | idea |
| X3 | Zero-shot Qwen3.5-2B with thinking on, on a B1/B2 subset: does it reason usefully, and at what token cost? | GPU | done: thinking on fails (0.2% true conclusions, 2.8% parseable at 4096 tokens) vs 53.8% off |
| X4 | Does the Qwen chat template keep `<think>` content in the rendered training text (`format_dataset` in `train_sudoku.py`)? | CPU | done: yes, with `enable_thinking=True` the prompt ends in `<think>\n` and the evidence survives |
| X5 | Do failed singles cluster before the target cell? | CPU | done: 41 of 67 before the target vs 49.5% for a random cell (see F5) |

## Rejected or set aside

| Idea | Why |
|---|---|
| Validator feedback in the retry prompt (was I1) | Cheating: it feeds the outside checker's knowledge into the model's answer, so the score no longer measures the model. |
| Natural (unbalanced) technique mix | E3: B2 25.0% vs 43.5% for hardmix; learned "the answer is a single". |
| More of the same data mix | Volume of the current mix isn't the bottleneck (see T1, D1); spend extra steps on new kinds of boards. |
| Free-form reasoning from a teacher model | Can't be checked line by line, would teach rationalisation; the two outside reasoning models spent all 8,192 tokens and returned no answers. |
| 4-bit QLoRA instead of bf16 | E5 vs E2 (both cold start): B1 83.5 vs 82.7%, B2 40.0 vs 42.1%. Not needed for memory on rented GPUs; keep bf16 unless memory-bound. |

## Arms built from this list

Deduction-v4 (run 2026-12-17/18; results in
[2026-12-deduction-v4/RESULTS.md](2026-12-deduction-v4/RESULTS.md); see
[2026-12-deduction-v4/PLAN.md](2026-12-deduction-v4/PLAN.md)):

| Arm | Ideas | Question it answers |
|---|---|---|
| E7-v4 | F1 F2 F5 D1 D2 T1 T2 T3 | Full v4 |
| E10-v4think | E7 + F3 | Does the thinking block help? |
| E11-lfm3-v4think | E10 on LFM3-1.7B, no warm start, 2e-4 (sweep cut short: 1e-4 pilot 48.6% at step 1500, 4e-4 not run) | Can LFM3 compete? Yes: best whole-puzzle arm |

E8 (format only, v3 data) was dropped: E7 vs E9 already isolated the format.
E9 (v3-format control) was dropped on 2026-12-17 in favour of E10 + E11, so
the v4 format's own effect is not isolated in this run.
