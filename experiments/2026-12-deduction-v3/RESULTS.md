# Deduction-v3 results

Generated 2026-12-13T12:41 by `collect_results.py` from `artifacts/results/deduction-v3`. Reasoning and hypotheses: [PLAN.md](PLAN.md). Every rate is shown with its count. The interpretation goes in the README history entry, not here.

## Hardware and schedule

GPU: **NVIDIA GeForce RTX 5090** (31 GiB). Fast linear-attention kernels: flash-linear-attention=True, causal-conv1d=True.

Throughput probe (warm-start merge, rank 128, 20 steps):

| batch | grad. checkpointing | samples/s | peak VRAM | result |
|---|---|---|---|---|
| 32 | no | — | — | out of memory |
| 16 | no | — | — | out of memory |
| 8 | no | 7.2 | 24.8 GiB | over budget |
| 32 | yes | 10.9 | 13.1 GiB | fits |
| 16 | yes | 9.0 | 9.8 GiB | fits |
| 8 | yes | 6.7 | 8.1 GiB | fits |

Chosen: batch 32, gradient checkpointing on (budget 23 GiB; the rest is left for the eval lane).

| GPU samples (15 s) | mean util | median util | util, both lanes busy | util, training only | peak memory | samples with no job |
|---|---|---|---|---|---|---|
| 4258 | 93% | 99% | 86% (n=919) | 97% (n=3189) | 31.1 GiB | 0 |

<details><summary>Job log</summary>

| job | lane | status | attempts | wall time |
|---|---|---|---|---|
| P0-probe | train | done | 2 | 0.19 h |
| E0-base.B1 | eval | done | 1 | 0.10 h |
| E1-hardmix-warm | train | done | 9 | 1.24 h |
| E0-warm-v2.B1 | eval | done | 1 | 0.12 h |
| E0-lfm3.B1 | eval | done | 1 | 0.11 h |
| E0-base.B2 | eval | done | 2 | 0.09 h |
| E0-warm-v2.B2 | eval | done | 1 | 0.10 h |
| E0-lfm3.B2 | eval | done | 2 | 0.03 h |
| E3-natural-warm | train | done | 7 | 0.61 h |
| E0-base.V2 | eval | done | 1 | 0.11 h |
| E0-warm-v2.V2 | eval | done | 1 | 0.12 h |
| E0-lfm3.V2 | eval | done | 1 | 0.13 h |
| L0-warm-v2.validator | eval | done | 1 | 0.07 h |
| E3-natural-warm.ckpt1000.B1 | eval | done | 1 | 0.07 h |
| E3-natural-warm.ckpt1000.B2 | eval | done | 1 | 0.07 h |
| E1-hardmix-warm.ckpt1000.B1 | eval | done | 1 | 0.12 h |
| E1-hardmix-warm.ckpt1000.B2 | eval | done | 1 | 0.11 h |
| E3-natural-warm.ckpt2000.B1 | eval | done | 3 | 0.06 h |
| E3-natural-warm.ckpt2000.B2 | eval | done | 2 | 0.06 h |
| E1-hardmix-warm.ckpt2000.B1 | eval | done | 1 | 0.09 h |
| E1-hardmix-warm.ckpt2000.B2 | eval | done | 2 | 0.04 h |
| E3-natural-warm.ckpt3000.B1 | eval | done | 1 | 0.09 h |
| E3-natural-warm.ckpt3000.B2 | eval | done | 1 | 0.10 h |
| E1-hardmix-warm.ckpt3000.B1 | eval | done | 1 | 0.11 h |
| E1-hardmix-warm.ckpt3000.B2 | eval | done | 3 | 0.03 h |
| E3-natural-warm.B1 | eval | done | 1 | 0.05 h |
| E2-hardmix-base | train | done | 1 | 4.95 h |
| E3-natural-warm.B2 | eval | done | 1 | 0.07 h |
| E3-natural-warm.V2 | eval | done | 1 | 0.07 h |
| E1-hardmix-warm.B1 | eval | done | 1 | 0.06 h |
| E6-lfm3-hardmix-base | train | done | 1 | 4.30 h |
| E1-hardmix-warm.B2 | eval | done | 1 | 0.07 h |
| E1-hardmix-warm.V2 | eval | done | 1 | 0.07 h |
| E2-hardmix-base.ckpt1000.B1 | eval | done | 1 | 0.07 h |
| E2-hardmix-base.ckpt1000.B2 | eval | done | 1 | 0.07 h |
| E6-lfm3-hardmix-base.ckpt1000.B1 | eval | done | 1 | 0.06 h |
| E6-lfm3-hardmix-base.ckpt1000.B2 | eval | done | 1 | 0.06 h |
| E2-hardmix-base.ckpt2000.B1 | eval | done | 1 | 0.07 h |
| E2-hardmix-base.ckpt2000.B2 | eval | done | 1 | 0.07 h |
| E6-lfm3-hardmix-base.ckpt2000.B1 | eval | done | 1 | 0.06 h |
| E6-lfm3-hardmix-base.ckpt2000.B2 | eval | done | 1 | 0.06 h |
| E2-hardmix-base.ckpt3000.B1 | eval | done | 1 | 0.07 h |
| E2-hardmix-base.ckpt3000.B2 | eval | done | 1 | 0.07 h |
| E6-lfm3-hardmix-base.ckpt3000.B1 | eval | done | 1 | 0.06 h |
| E6-lfm3-hardmix-base.ckpt3000.B2 | eval | done | 1 | 0.06 h |
| E6-lfm3-hardmix-base.B1 | eval | done | 1 | 0.03 h |
| E5-hardmix-base-4bit | train | done | 1 | 4.29 h |
| E4-hardmix-warm-r128 | train | done | 1 | 4.70 h |
| E2-hardmix-base.B1 | eval | done | 1 | 0.06 h |
| E2-hardmix-base.B2 | eval | done | 1 | 0.07 h |
| E2-hardmix-base.V2 | eval | done | 1 | 0.07 h |
| E6-lfm3-hardmix-base.B2 | eval | done | 1 | 0.06 h |
| E6-lfm3-hardmix-base.V2 | eval | done | 1 | 0.06 h |
| E5-hardmix-base-4bit.B1 | eval | done | 1 | 0.05 h |
| E5-hardmix-base-4bit.B2 | eval | done | 1 | 0.06 h |
| E5-hardmix-base-4bit.V2 | eval | done | 1 | 0.05 h |
| E4-hardmix-warm-r128.B1 | eval | done | 1 | 0.03 h |
| E4-hardmix-warm-r128.B2 | eval | done | 1 | 0.04 h |
| E4-hardmix-warm-r128.V2 | eval | done | 1 | 0.03 h |
| L1-best.validator | eval | done | 1 | 0.21 h |
| L1-best.free | eval | done | 1 | 0.22 h |
| L2-second.validator | eval | done | 1 | 0.09 h |

</details>

## Training runs

| arm | data | init | LoRA | steps | runtime | samples/s | peak VRAM | final train / val loss |
|---|---|---|---|---|---|---|---|---|
| E1-hardmix-warm | train-hardmix.jsonl | merge | r32 · bf16 | 4000 | 1.24 h | 29.6 | 8.8 GiB | 0.0412 / 0.0419 |
| E3-natural-warm | train-natural.jsonl | merge | r32 · bf16 | 4000 | 0.61 h | 61.7 | 8.1 GiB | 0.0274 / 0.0212 |
| E2-hardmix-base | train-hardmix.jsonl | base | r32 · bf16 | 4000 | 4.94 h | 7.2 | 8.8 GiB | 0.0469 / 0.0466 |
| E6-lfm3-hardmix-base | train-hardmix.jsonl | base | r32 · bf16 | 4000 | 4.30 h | 8.3 | 6.7 GiB | 0.0769 / 0.0822 |
| E5-hardmix-base-4bit | train-hardmix.jsonl | base | r32 · 4bit | 4000 | 4.29 h | 8.4 | 7.0 GiB | 0.0502 / 0.0483 |
| E4-hardmix-warm-r128 | train-hardmix.jsonl | merge | r128 · bf16 | 4000 | 4.70 h | 7.6 | 10.4 GiB | 0.0381 / 0.0390 |

## B1: natural solve-path states (first-try soundness, the Stage 4 predictor)

One state per test puzzle, sampled uniformly from easiest-first solve paths. Greedy decoding. Columns split states by the easiest family available in them.

| model | parse | sound (all) | sound · single states | sound · subset states | sound · locked states | sound · fish states |
|---|---|---|---|---|---|---|
| **E0-base** · Qwen3.5-2B, no adapter | 42.4% | 0.0% (0/1000) | 0.0% (0/898) | 0.0% (0/47) | 0.0% (0/54) | 0.0% (0/1) |
| **E0-warm-v2** · previous best (warm-v2, QLoRA) | 99.9% | 4.0% (40/1000) | 4.5% (40/898) | 0.0% (0/47) | 0.0% (0/54) | 0.0% (0/1) |
| **E0-lfm3** · LFM3-1.7B, no adapter | 0.0% | 0.0% (0/1000) | 0.0% (0/898) | 0.0% (0/47) | 0.0% (0/54) | 0.0% (0/1) |
| **E1-hardmix-warm** · hard mix · reading warm start · r32 · bf16 | 100.0% | 85.5% (855/1000) | 90.2% (810/898) | 66.0% (31/47) | 25.9% (14/54) | 0.0% (0/1) |
| **E3-natural-warm** · natural mix · reading warm start · r32 · bf16 | 100.0% | 85.4% (854/1000) | 95.0% (853/898) | 2.1% (1/47) | 0.0% (0/54) | 0.0% (0/1) |
| **E2-hardmix-base** · hard mix · from base · r32 · bf16 | 100.0% | 82.7% (827/1000) | 87.3% (784/898) | 63.8% (30/47) | 24.1% (13/54) | 0.0% (0/1) |
| **E6-lfm3-hardmix-base** · LFM3-1.7B · hard mix · from base · r32 · bf16 | 100.0% | 63.8% (638/1000) | 69.9% (628/898) | 21.3% (10/47) | 0.0% (0/54) | 0.0% (0/1) |
| **E5-hardmix-base-4bit** · hard mix · from base · r32 · 4-bit QLoRA | 100.0% | 83.5% (835/1000) | 88.4% (794/898) | 72.3% (34/47) | 13.0% (7/54) | 0.0% (0/1) |
| **E4-hardmix-warm-r128** · hard mix · reading warm start · r128 · bf16 | 100.0% | 85.4% (854/1000) | 89.4% (803/898) | 66.0% (31/47) | 37.0% (20/54) | 0.0% (0/1) |

## B2: technique-isolated states (does the model know each technique?)

Each row's state has exactly one easiest family X available, so nothing easier exists. A sound answer on a fish state is necessarily a fish. Sound = passes the independent validator. Exact = the engine's canonical easiest deduction.

| model | single sound | subset sound | locked sound | fish sound | macro sound | exact (all) |
|---|---|---|---|---|---|---|
| **E0-base** · Qwen3.5-2B, no adapter | 0.0% (0/250) | 0.0% (0/250) | 0.0% (0/250) | 0.0% (0/250) | 0.0% | 0.0% |
| **E0-warm-v2** · previous best (warm-v2, QLoRA) | 4.4% (11/250) | 0.0% (0/250) | 0.0% (0/250) | 0.0% (0/250) | 1.1% | 0.2% |
| **E0-lfm3** · LFM3-1.7B, no adapter | 0.0% (0/250) | 0.0% (0/250) | 0.0% (0/250) | 0.0% (0/250) | 0.0% | 0.0% |
| **E1-hardmix-warm** · hard mix · reading warm start · r32 · bf16 | 92.4% (231/250) | 57.2% (143/250) | 19.2% (48/250) | 5.2% (13/250) | 43.5% | 35.3% |
| **E3-natural-warm** · natural mix · reading warm start · r32 · bf16 | 95.2% (238/250) | 0.8% (2/250) | 2.8% (7/250) | 1.2% (3/250) | 25.0% | 21.9% |
| **E2-hardmix-base** · hard mix · from base · r32 · bf16 | 90.8% (227/250) | 54.4% (136/250) | 17.6% (44/250) | 5.6% (14/250) | 42.1% | 34.1% |
| **E6-lfm3-hardmix-base** · LFM3-1.7B · hard mix · from base · r32 · bf16 | 75.6% (189/250) | 20.8% (52/250) | 2.0% (5/250) | 1.6% (4/250) | 25.0% | 21.9% |
| **E5-hardmix-base-4bit** · hard mix · from base · r32 · 4-bit QLoRA | 91.2% (228/250) | 48.8% (122/250) | 16.0% (40/250) | 4.0% (10/250) | 40.0% | 32.2% |
| **E4-hardmix-warm-r128** · hard mix · reading warm start · r128 · bf16 | 92.8% (232/250) | 58.8% (147/250) | 32.0% (80/250) | 6.4% (16/250) | 47.5% | 36.8% |

## Continuity: benchmark-v2 (1,094 rows, the table on the progress site)

Kept so the new arms sit on the same scale as every earlier snapshot. Caveat from PLAN.md: 96–99% of its subset/locked/fish rows also contain a single, so its per-family columns mostly measure singles.

| model | parse | sound (all) | sound · single target | sound · subset target | sound · locked target | sound · fish target |
|---|---|---|---|---|---|---|
| **E0-base** · Qwen3.5-2B, no adapter | 43.1% | 0.0% (0/1094) | 0.0% (0/100) | 0.0% (0/300) | 0.0% (0/100) | 0.0% (0/594) |
| **E0-warm-v2** · previous best (warm-v2, QLoRA) | 100.0% | 1.2% (13/1094) | 6.0% (6/100) | 2.3% (7/300) | 0.0% (0/100) | 0.0% (0/594) |
| **E0-lfm3** · LFM3-1.7B, no adapter | 0.0% | 0.0% (0/1094) | 0.0% (0/100) | 0.0% (0/300) | 0.0% (0/100) | 0.0% (0/594) |
| **E1-hardmix-warm** · hard mix · reading warm start · r32 · bf16 | 100.0% | 91.4% (1000/1094) | 100.0% (100/100) | 95.3% (286/300) | 80.0% (80/100) | 89.9% (534/594) |
| **E3-natural-warm** · natural mix · reading warm start · r32 · bf16 | 100.0% | 91.8% (1004/1094) | 100.0% (100/100) | 96.3% (289/300) | 86.0% (86/100) | 89.1% (529/594) |
| **E2-hardmix-base** · hard mix · from base · r32 · bf16 | 100.0% | 91.3% (999/1094) | 100.0% (100/100) | 97.0% (291/300) | 84.0% (84/100) | 88.2% (524/594) |
| **E6-lfm3-hardmix-base** · LFM3-1.7B · hard mix · from base · r32 · bf16 | 100.0% | 73.0% (799/1094) | 95.0% (95/100) | 85.0% (255/300) | 57.0% (57/100) | 66.0% (392/594) |
| **E5-hardmix-base-4bit** · hard mix · from base · r32 · 4-bit QLoRA | 100.0% | 89.5% (979/1094) | 100.0% (100/100) | 95.3% (286/300) | 84.0% (84/100) | 85.7% (509/594) |
| **E4-hardmix-warm-r128** · hard mix · reading warm start · r128 · bf16 | 100.0% | 90.7% (992/1094) | 99.0% (99/100) | 95.7% (287/300) | 84.0% (84/100) | 87.9% (522/594) |

## Learning curves (intermediate checkpoints)

Checkpoints at 25/50/75% of training, plus the final adapter. Confounded with the cosine learning-rate schedule, so treat this as a trend, not a clean data-scaling law.

| arm | point | B1 sound | B2 single | B2 subset | B2 locked | B2 fish |
|---|---|---|---|---|---|---|
| E1-hardmix-warm | ckpt 1000 | 59.4% | 72.4% | 8.0% | 0.8% | 2.0% |
| E1-hardmix-warm | ckpt 2000 | 71.2% | 82.0% | 28.0% | 1.6% | 3.2% |
| E1-hardmix-warm | ckpt 3000 | 82.6% | 91.2% | 48.8% | 13.6% | 6.0% |
| E1-hardmix-warm | final | 85.5% | 92.4% | 57.2% | 19.2% | 5.2% |
| E3-natural-warm | ckpt 1000 | 71.4% | 84.8% | 0.0% | 0.0% | 0.0% |
| E3-natural-warm | ckpt 2000 | 77.7% | 87.6% | 0.0% | 0.8% | 0.4% |
| E3-natural-warm | ckpt 3000 | 85.0% | 94.4% | 0.0% | 0.4% | 0.8% |
| E3-natural-warm | final | 85.4% | 95.2% | 0.8% | 2.8% | 1.2% |
| E2-hardmix-base | ckpt 1000 | 57.3% | 70.8% | 6.4% | 0.0% | 0.4% |
| E2-hardmix-base | ckpt 2000 | 68.6% | 77.6% | 22.4% | 2.4% | 0.0% |
| E2-hardmix-base | ckpt 3000 | 82.0% | 88.0% | 47.2% | 12.0% | 4.8% |
| E2-hardmix-base | final | 82.7% | 90.8% | 54.4% | 17.6% | 5.6% |
| E6-lfm3-hardmix-base | ckpt 1000 | 56.0% | 70.0% | 2.0% | 0.0% | 0.0% |
| E6-lfm3-hardmix-base | ckpt 2000 | 57.6% | 71.2% | 3.2% | 0.8% | 0.0% |
| E6-lfm3-hardmix-base | ckpt 3000 | 61.4% | 75.6% | 13.6% | 1.2% | 1.6% |
| E6-lfm3-hardmix-base | final | 63.8% | 75.6% | 20.8% | 2.0% | 1.6% |

## Stage 3 / Stage 4 loops (B3, whole puzzles)

Columns group puzzles by the hardest family the engine needs to solve them; *beyond* puzzles stall the engine (wings, chains, etc. are needed). Stage 3 = validator with up to 4 sampled retries per state (T=0.7). Stage 4 = greedy, no validator, the final grid must equal the solution.

| run | solved · single | solved · subset | solved · locked | solved · fish | solved · beyond | mean progress | first-try sound |
|---|---|---|---|---|---|---|---|
| warm-v2 · Stage 3 (sudoku-deduction-qwen3.5-2b-qlora-warm-v2) | 0.0% (0/20) | 0.0% (0/20) | 0.0% (0/20) | 0.0% (0/20) | 0.0% (0/20) | 0.0% | 0.99% |
| best arm · Stage 3 (E1-hardmix-warm) | 17.0% (17/100) | 6.0% (6/100) | 1.0% (1/100) | 0.0% (0/100) | 0.0% (0/100) | 17.5% | 84.19% |
| best arm · Stage 4 (E1-hardmix-warm) | 20.0% (20/100) | 11.0% (11/100) | 6.0% (6/100) | 2.0% (2/100) | 11.0% (11/100) | 30.0% | 87.09% |
| runner-up · Stage 3 (E3-natural-warm) | 22.5% (9/40) | 0.0% (0/40) | 0.0% (0/40) | 0.0% (0/40) | 0.0% (0/40) | 18.9% | 90.48% |

First-attempt soundness inside the loop, by the easiest family available in the visited state:

| run | single states | subset states | locked states | fish states | projected 56-step Stage 4 |
|---|---|---|---|---|---|
| warm-v2 · Stage 3 (sudoku-deduction-qwen3.5-2b-qlora-warm-v2) | 0.99% (n=101) | — | — | — | 0.00% |
| best arm · Stage 3 (E1-hardmix-warm) | 84.42% (n=5769) | 62.50% (n=32) | 28.57% (n=7) | 0.00% (n=1) | 0.01% |
| best arm · Stage 4 (E1-hardmix-warm) | 87.33% (n=12295) | 45.71% (n=35) | 14.29% (n=14) | 0.00% (n=2) | 0.04% |
| runner-up · Stage 3 (E3-natural-warm) | 91.22% (n=2313) | 0.00% (n=15) | 0.00% (n=4) | — | 0.37% |
