# Deduction-v4: plan

Prepared 13 Dec 2026. Steps to run it: [RUNBOOK.md](RUNBOOK.md). Idea IDs refer
to [../IDEAS.md](../IDEAS.md).

## Goal

Raise whole-puzzle performance: Stage 3 (strict validator loop) and Stage 4
(free loop). Reference is E1 from deduction-v3: B1 85.5%, B2 43.5%, strict
loop 9/500 solved on the first attempt (24/500 with 5 attempts), free loop
50/500.

## Why v3 fell short, and what v4 corrects

The v3 analysis showed that loop runs die in the opening (433 of 476 stuck
strict runs had ≥ 40 empty cells; B1 soundness there is 76–79%), and that
retries rarely help (9 → 24 solves from 1 to 5 attempts), so the errors are
systematic. Looking at the pipeline showed choices that nobody made on
purpose:

| v3 choice | Evidence | v4 |
|---|---|---|
| Conclusion before justification: `eliminations, placements, technique, witness` came from `json.dumps(sort_keys=True)` | Answers are better than justifications (B1 lenient 93.2% vs strict 85.5%) | **F1** technique → evidence → conclusion |
| The witness restates the claim ("in box 1 the 8 only fits cell 4") | 67 of E1's 88 failed B1 singles are "hidden single not unique" | **F2** the model copies every empty cell of the unit with its candidates (`scan`), then names what follows |
| 0-based cell indices in the answer, `r1c5` labels in the prompt | The model had to convert coordinates | v4 answers use the prompt's names (`r1c5`, `b2`) |
| One target per state, ties broken by the lowest cell index | 14% of E1's sound B1 answers were valid but not the target; wrong singles land before the target cell in 41 of 67 cases vs 49.5% by chance | **F5** easiest family first, then the smallest evidence, ties at random |
| Mix balanced by technique only | Opening underweighted: 9.9k rows at 50–59 empty vs 22.9k at 40–49 | **D1** shares per phase band × family |
| Only the engine's own solve paths | The loop visits other boards | **D2** E1's own loop states, stuck ones weighted ×3 |
| Thinking off, never tested | — | Arms E10 and E11 (**F3**); X3 as a diagnostic |

The v4 format, for a hidden single:

```json
{"technique":"hidden_single","unit":"b2","digit":8,
 "scan":["r1c5:28","r1c6:12","r2c6:126","r3c5:26"],
 "positions":["r1c5"],"place":["r1c5=8"],"eliminate":[]}
```

A v4 answer converts back to the v3 deduction, so **soundness is judged by the
same validator for every arm**. Whether the copied evidence is right is
scored separately (`evidence_correct`).

## Arms

All: LoRA rank 128, bf16, 96,000 training rows, 2 epochs = 6,000 steps,
effective batch 32, 3% warmup and cosine decay. Qwen peaks at 2e-4.
**The same states** in every arm. No synthetic rejected hypotheses.

| Arm | Model | Format | Question |
|---|---|---|---|
| **E7-v4** | Qwen3.5-2B, candidate-lite warm start | v4: evidence first, `scan`, prompt coordinates, smallest-evidence target | Main candidate |
| **E10-v4think** | Qwen3.5-2B, candidate-lite warm start | v4 evidence inside `<think>`, conclusion after | Does the thinking block help? (vs E7) |
| **E11-lfm3-v4think** | LiquidAI/LFM3-1.7B, no Sudoku warm start | as E10 | Can LFM3 compete after learning-rate selection? |

Changed on 2026-12-17 at the user's request: E10 and E11 always run, and E9
(v3-format control) was dropped. Consequences:

- **The v4 format is no longer isolated.** E7 vs E1 mixes format, data (D1, D2),
  rank 128 and 6,000 steps. E10 vs E7 still isolates the thinking block.
- **E11 vs E10 is not a pure model comparison:** LFM3 has no warm start
  (candidate-lite is a Qwen adapter). In v3 the warm start was worth 1–3
  points for Qwen (E1 vs E2).
- **Only E11 tunes its learning rate.** This is an additional difference
  from E10. The checkpoint is LiquidAI/LFM3-1.7B, not the -Base variant.
- LFM3 runs in `.venv-lfm3` (transformers 5.20), as E6 did.

### E11 selection rule (fixed before the run)

E11a, E11b and E11c use 1e-4, 2e-4 and 4e-4 respectively. Each pauses
at step 1,500 on the full 6,000-step schedule (180 warmup steps). Each
generates one greedy response per validation state. There are 510 states
from 500 puzzles, including 135 states with hidden-single targets. B1, B2
and the 500 loop puzzles play no part in this choice.

Require three comparable evaluations. Exclude pilots with non-finite logged
losses or gradient norms. Maximize the following in order, breaking ties only:

1. Fraction of sound deductions on all validation states.
2. Fraction sound on hidden-single target states. Any sound move counts.
3. Fraction with correct evidence.
4. Lowest validation loss, then prefer 2e-4, then 1e-4.

Save the comparison in `E11-selection.json`. Resume the chosen checkpoint
with its optimizer, scheduler and random state through step 6,000. Total
LFM3 work is 9,000 updates. Early ranking can miss a late improvement.

## Data

- **Engine-path states:** 96,000 prepared, ordered so that any prefix keeps the
  mix. Phase shares 50+ empty 30%, 40–49 28%, 30–39 20%, 20–29 12%, 0–19 10%.
  Within each phase single 50%, subset 22%, locked 17%, fish 11%. Shortfalls
  are filled with symmetry copies (at most 3 per state), then with singles.
  Only 677 distinct fish states exist at 50+ empty, so they repeat 4×.
- **Own states:** up to 25% of rows (24,000), from E1 running the strict and
  lenient loops on 1,000 *training* puzzles (200 per hardest-family column).
  Stuck states ×3 (original plus two symmetry copies), retried ×2, first-try ×1.
  The engine labels them; states inconsistent with the solution are dropped.
- **Leakage:** no training puzzle (path states or collection puzzles) appears
  in any benchmark or older dataset (checked in `prepare-manifest.json`).

## Jobs, in order

1. **Collection** (train lane, blocks training): E1 strict and lenient loops on
   the 1,000 collection puzzles, with `--record-states`.
   At the same time, in the eval lane:
   - **X1:** E1 lenient loop on the 500 benchmark puzzles.
   - **X3:** untrained Qwen3.5-2B on 400 states (200 B1, 50 per B2 family) with a
     conclusion-only prompt (`{"place":[…],"eliminate":[…]}`), thinking off
     (160 tokens) vs on (4,096 tokens). Measures true conclusions.
2. **D1:** training data from the own states (CPU, a few minutes).
3. **P0:** throughput probe on the v4 rows (the longest).
4. **E7, E10, E11**, one at a time. Last session, two
   parallel trainers reached only ~7.5 samples/s each, against 29.6 for E1
   alone.
5. **Per arm, in the eval lane while the next arm trains:**
   - B1 and B2 in the arm's own format, with soundness, true conclusion,
     evidence and phase breakdown;
   - strict loop (5 attempts, budgets 1–5), lenient loop (4 attempts) and free
     loop, all on 500 puzzles;
   - E7 also gets B1 at steps 1,500 / 3,000 / 4,500 (learning curve).
6. **V1:** free loop with a 5-sample majority vote (I2) on the arm with the
   most strict one-attempt solves.

## Decision rules (fixed before the run)

Main metrics: **strict loop solves at one attempt** and **free-loop solves**,
each on 500 puzzles. Comparisons are paired per puzzle (McNemar).

- **v4 vs E1.** E7 vs E1 measures v4 as a whole (format, data, rank, steps).
  If E7 is not better on strict one-attempt solves, the package did not help;
  without E9 we cannot tell which part failed, so the next step would be the
  v3-format control.
- **E10 vs E7 (thinking block).** Thinking is adopted if E10 has more strict
  one-attempt solves (p < 0.05) and no fewer free-loop solves.
- **Evidence quality.** If E7's evidence is correct far more often than its
  deductions are sound, the model copies well but concludes badly. That points
  to the target and conclusion step, not to reading.
- **Next stage.** The winning arm starts the reward-based stage (O1 rejection
  sampling, then O2 RL). With v4, O2 can reward each evidence line.
- **E11 vs E10 (model).** LFM3 comes back as a main candidate only if E11 is
  at least level with E10 on strict one-attempt solves despite the missing
  warm start. Otherwise Qwen stays the main model.

## Cost and time (RTX 5090 on-demand, about $0.52/h)

| Part | Estimate |
|---|---|
| Setup | ~0.5 h |
| Collection + X1 + X3 (parallel) | ~1–1.5 h |
| D1 + probe | ~0.3 h |
| E7 training (6,000 steps, v4 rows ~40% longer completions) | ~2–2.5 h |
| E10 training (similar length to E7), overlapping E7's evaluation | ~2–2.5 h |
| E11 including pilots, selection and continuation | ~2.5–4.5 h |
| E11 evaluation + vote | ~1.5–2 h |
| **Total** | **~11–14 h, about $5.50–8** |

Target budget $9. Use the actual hourly price and billing start with the
timer in RUNBOOK.md. Check storage and transfer separately.

## Risks

- **Training speed** is the biggest unknown. The probe measures it; if one
  arm alone is far below E1's 29.6 samples/s, try `--train-lanes 2`.
- **Longer outputs** make v4 loops slower (about 84 vs 60 completion tokens on
  average, at most ~340).
- **Collection could yield fewer own states than planned.** The engine-path
  rows fill the rest automatically, and the manifest reports the split.
- **Warm start** (candidate-lite) learned reading, not an answer format, so
  both arms start from the same point.
