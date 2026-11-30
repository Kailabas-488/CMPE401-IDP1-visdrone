# Experiment plan

Each run is one file in `configs/experiments/`. This page says which part of
the project brief each run serves, what it changes, and in which order to run
them when time or compute is short.

## Rules that make the comparisons controlled

1. **One change per run.** A run differs from its reference (`compare_to`) only
   in what its `overrides` list. Everything else comes from `configs/base.yaml`.
2. **Same training length.** Early stopping is off, so every run trains the
   number of epochs its config says.
3. **Same evaluation.** Identical confidence threshold, detection limit and
   metric code for every run: see [EVALUATION_PROTOCOL.md](EVALUATION_PROTOCOL.md).
4. **Decide on val, report on test-dev.** Design choices use the validation
   split only. test-dev is reported and never tuned against.
5. **Same batch size and cache setting everywhere.** Every run uses batch 8 with
   image caching off, as set in `configs/base.yaml`. Batch 8 is the size at which
   the 960 px and YOLO26m runs are expected to fit a Colab T4, so every run can
   be compared with the same baseline. `train.py` stops a run in which either
   setting changes.
6. **Same GPU type.** All runs are trained on a Colab T4, so training times compare.

## Runs

"Cost" is training time relative to the baseline, from image area, model size
and epoch count. `src/budget.py` converts it into hours and compute units once
the baseline has been timed.

| Run | Part | The one change | Question it answers | Cost |
|---|---|---|---|---:|
| `p1_baseline` | I, II | None: YOLO26s, 640 px, 100 epochs | Reference curves and metrics | 1.0 |
| `p3_size_n` | III | Model s → n | Is the baseline limited by capacity? | 0.6 |
| `p3_size_m` | III | Model s → m | Does more capacity help, or overfit? | 2.3 |
| `p3_res_960` | III | Image size 640 → 960 | How much do small objects gain from pixels? | 2.3 |
| `p3_res_1280` | III | Image size 640 → 1280 (optional, not in the T4 plan) | Are the returns from resolution diminishing? | 4.0 |
| `p3_data_50` | III | 50% of training images, same optimizer steps | How does the generalisation gap move with data? | 1.0 |
| `p3_data_25` | III | 25% of training images, same optimizer steps | Third point on the data-size curve | 1.0 |
| `p4_p2_head` | IV | Add a stride-4 detection head | Is the stride-8 head the small-object bottleneck? | 1.5 |
| `p4_cos_lr` | IV | Linear → cosine LR decay | Does the schedule limit late convergence? | 1.0 |
| `p4_class_weight` | IV | Class-frequency loss weighting | Can rare classes be lifted? | 1.0 |
| `p4_multi_scale` | IV | Multi-scale training | Does scale augmentation regularise? | 1.0 |
| `p4_weight_decay` | IV | Weight decay 0.0005 → 0.001 | Does stronger L2 narrow the gap? | 1.0 |
| `p5_yolo11s` | V | Model family YOLO26s → YOLO11s | Same recipe, previous generation | 1.0 |
| `p5_yolov8s` | V | Model family YOLO26s → YOLOv8s | Optional third generation | 1.0 |
| `p6_final` | Final | Combination chosen from III and IV | Best model for test-dev and test-challenge | TBD |

The Part IV files are **candidates**. Run the ones that the Part II and III
results point to, not all of them.

## How the runs feed the brief

| Brief requirement | Evidence |
|---|---|
| Part I: loss curves, mAP, precision, recall | `p1_baseline` → `plot_curves.py --exp p1_baseline`, `eval_val/metrics.json` |
| Part II: convergence, over/underfitting, causes | Baseline curves and `p1_baseline_fit_summary.md` |
| Part II must reference **dataset size** | `p3_data_25`, `p3_data_50` vs baseline: `plot_curves.py --compare ... --x progress` |
| Part II must reference **model capacity** | `p3_size_n`, `p3_size_m` vs baseline: `compare.py --group capacity` |
| Part III: controlled experiments with settings, results, analysis | The three groups `capacity`, `resolution`, `data_size` |
| Part IV: improvement cycle with table, discussion, justification | One or two `p4_*` runs vs baseline: `compare.py --runs p1_baseline p4_...` |
| Part V: comparison table across versions | `compare.py --group versions --variants nmsfree`, with `--speed` timings |
| Challenge set | `p6_final` → `predict_challenge.py` |

## Choosing the Part IV cycles

A cycle should answer a problem that the earlier results show. Start from the
symptom, not from the list of options.

| What Parts II and III show | Principle | Candidate |
|---|---|---|
| Validation loss turns upward while training loss keeps falling | Regularisation | `p4_weight_decay`, `p4_multi_scale` |
| Both losses still falling at the last epoch | Optimisation schedule | `p4_cos_lr`, or more epochs |
| AP small far below AP medium and large, recall low | Feature resolution | `p4_p2_head` |
| Rare classes far below common ones in the per-class table | Loss re-weighting | `p4_class_weight` |
| Dense images lose recall | Inference strategy | `evaluate.py --tile` (no retraining) |

Each cycle is written up in `reports/part4_improvement_cycles.md` in the order
the brief requires: Baseline → Experimental settings → Controlled modification
→ Evaluation → Analysis → Conclusion.

## Order when time or compute is short

| Priority | Runs | Why |
|---|---|---|
| 1. Required | `p1_baseline` | Parts I and II depend on it. |
| 2. Required | `p3_size_n`, `p3_res_960` | One controlled round for Part III, and the capacity evidence for Part II. |
| 3. Required | One `p4_*` run | Part IV needs at least one cycle. |
| 4. Strong | `p5_yolo11s`, `p3_data_50`, `p3_data_25` | Part V, and the dataset-size evidence for Part II. |
| 5. Strong | `p3_size_m`, a second `p4_*` | Completes the capacity sweep to three points. |
| 6. Stand-out | `p6_final`, test-challenge predictions, `p5_yolov8s` | Competition entry and a third generation. |

Priorities 1 to 4 cost about 7 baseline-equivalents. The full plan with two
Part IV cycles costs about 16, before the final model.
