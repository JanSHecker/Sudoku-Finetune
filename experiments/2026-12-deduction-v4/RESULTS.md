# Deduction-v4 results

Generated 2026-12-18T18:09 by `collect_results.py`. Reasoning and decision rules: [PLAN.md](PLAN.md).

## Diagnostics

### X1: E1 in the lenient loop (conclusion check, up to 4 attempts)

| attempts | E1 strict (v3 run) | E1 lenient |
|---|---|---|
| 1 | 9/500 | 49/500 |
| 2 | 13/500 | 101/500 |
| 3 | 16/500 | 176/500 |
| 4 | 18/500 | 245/500 |
| 5 | 24/500 | 245/500 |

### X3: untrained Qwen3.5-2B, thinking off vs on (conclusion only)

| thinking | true conclusion | parseable | by state family |
|---|---|---|---|
| off | 53.8% | 89.8% | single 55% · subset 48% · locked 56% · fish 49% |
| on | 0.2% | 2.8% | single 0% · subset 2% · locked 0% · fish 0% |

Chance for an unsound answer was 32–41% in the v3 analysis; a true conclusion here needs no witness.

### Training data

Own states (unique by tier): {"stuck": 1428, "first_try": 35020, "retried": 2442}; rows used: {"stuck": 4284, "retried": 4884, "first_try": 14832}. Rows by source: {"path": 72000, "own": 23987}; by phase: {"50+": 29354, "30-39": 18031, "40-49": 26547, "20-29": 10996, "0-19": 11059}; by family: {"single": 60078, "subset": 16019, "locked": 12308, "fish": 7582}.

## LFM3 learning-rate selection

Selected **E11b** at step 1500 on 510 validation states including 135 with hidden-single targets. Any sound deduction counts.

| pilot | peak LR | sound | hidden states | evidence | eval loss |
|---|---|---|---|---|---|
| E11a | 0.0001 | 48.6% | 65.2% | 64.9% | 0.05168 |

**Set by hand on user request (2026-12-18): E11b (2e-4) continues to 6000 without its own validation; E11c not run.** The selection rule did not run; E11a's weak pilot (48.6% at step 1500) was the only data point.

E11 runtime below covers the continuation only. See the queue log for pilot times.

## Single steps (B1 natural, B2 isolated)

| arm | B1 sound | B1 true concl. | B1 evidence | B1 50+ empty | B1 40–49 | B2 sound | B2 single/subset/locked/fish |
|---|---|---|---|---|---|---|---|
| E1 (v3 run) | 85.5% | — | — | — | — | 43.5% | 92% / 57% / 19% / 5% |
| E7-v4 | 90.1% | 93.3% | 93.8% | 86.7% | 80.7% | 62.0% | 96% / 72% / 41% / 39% |
| E10-v4think | 88.8% | 92.9% | 94.0% | 86.7% | 77.0% | 60.5% | 94% / 67% / 40% / 40% |
| E11-lfm3-v4think | 89.0% | 93.9% | 92.3% | 82.4% | 80.7% | 57.9% | 94% / 55% / 43% / 40% |

B1 paired (first only / second only, McNemar): E10-v4think vs E7-v4: 35/48, p=0.187; E11-lfm3-v4think vs E10-v4think: 51/49, p=0.92; E7-v4 vs E1: 95/49, p=0.000157

## Whole puzzles (500 loop puzzles, 100 per hardest family)

| arm | strict, 1 attempt | strict, 5 | lenient, 1 | lenient, 4 | free | strict 1-attempt by column (single/subset/locked/fish/beyond) |
|---|---|---|---|---|---|---|
| E1 (v3 run) | 9/500 | 24/500 | 49/500 | 245/500 | 50/500 | 7 / 2 / 0 / 0 / 0 |
| E7-v4 | 22/500 | 75/500 | 64/500 | 241/500 | 58/500 | 19 / 1 / 1 / 1 / 0 |
| E10-v4think | 15/500 | 67/500 | 53/500 | 245/500 | 53/500 | 15 / 0 / 0 / 0 / 0 |
| E11-lfm3-v4think | 26/500 | 69/500 | 62/500 | 279/500 | 66/500 | 22 / 3 / 1 / 0 / 0 |

Free mode with a 5-sample majority vote (artifacts/checkpoints/deduction-v4/E11-lfm3-v4think): 78/500 (by column: 37 / 13 / 10 / 8 / 10).

strict@1 paired: E10-v4think vs E7-v4: 3/10, p=0.0923; E11-lfm3-v4think vs E10-v4think: 13/2, p=0.00739; E7-v4 vs E1: 16/3, p=0.00443
free paired: E10-v4think vs E7-v4: 31/36, p=0.625; E11-lfm3-v4think vs E10-v4think: 46/33, p=0.177; E7-v4 vs E1: 44/36, p=0.434

## E7 learning curve (B1 sound)

| step | 1500 | 3000 | 4500 | 6000 |
|---|---|---|---|---|
| B1 | 72.9% | 83.3% | 88.0% | 90.1% |

## Training runs

| arm | format | steps | runtime | samples/s |
|---|---|---|---|---|
| E7-v4 | Qwen, v4 evidence format | 6000 | 4.41 h | 12.1 |
| E10-v4think | Qwen, v4 evidence in the thinking block | 6000 | 5.05 h | 10.6 |
| E11-lfm3-v4think | LFM3, v4 evidence in the thinking block (no warm start) | 6000 | 3.10 h | 12.9 |

GPU utilisation over 4361 samples: mean 98%, median 100%.

