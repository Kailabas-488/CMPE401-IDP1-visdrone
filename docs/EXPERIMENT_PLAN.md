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
| `p3_data_50` | III | 50% of training images, same optimizer steps | How does the generalisation gap move with data? | 1.0 |
| `p3_data_25` | III | 25% of training images, same optimizer steps | Third point on the data-size curve | 1.0 |
| `p4_multi_scale` | IV | Multi-scale training | Does scale augmentation regularise? | 1.0 |
| `p5_yolo11s` | V | Model family YOLO26s → YOLO11s | Same recipe, previous generation | 1.0 |

**Final model:** `p3_res_960`, the best run on val. It is used for tiled
inference, test-dev and the test-challenge predictions.

## Candidates considered but not run

| Candidate | Why it was not run |
|---|---|
| Image size 1280 px | Did not fit the T4 time budget (about 4× the baseline). |
| Stride-4 (P2) detection head | Not a clean one-change test: adding the head shifts the layers after it, so the pretrained neck weights are lost. |
| Cosine LR decay, stronger weight decay, class-frequency loss weighting | Only one Part IV cycle fit the T4 budget. Multi-scale training was chosen because the baseline's validation loss turns upward while training loss keeps falling. |
| YOLOv8s as a third generation | Optional; YOLO11s already gives the Part V comparison. |
| A combined final model (YOLO26m at 960 px) | Multi-scale did not improve on val, which left only model size and resolution to combine. That run needed about 13 T4 hours, risked running out of GPU memory at batch 8, and would have finished too close to the deadline. |

## How the runs feed the brief

| Brief requirement | Evidence |
|---|---|
| Part I: loss curves, mAP, precision, recall | `p1_baseline` → `plot_curves.py --exp p1_baseline`, `eval_val/metrics.json` |
| Part II: convergence, over/underfitting, causes | Baseline curves and `p1_baseline_fit_summary.md` |
| Part II must reference **dataset size** | `p3_data_25`, `p3_data_50` vs baseline: `plot_curves.py --compare ... --x progress` |
| Part II must reference **model capacity** | `p3_size_n`, `p3_size_m` vs baseline: `compare.py --group capacity` |
| Part III: controlled experiments with settings, results, analysis | The three groups `capacity`, `resolution`, `data_size` |
| Part IV: improvement cycle with table, discussion, justification | `p4_multi_scale` vs baseline: `compare.py --runs p1_baseline p4_multi_scale` |
| Part V: comparison table across versions | `compare.py --group versions --variants nmsfree`, with `--speed` timings |
| Challenge set | `p3_res_960` → `predict_challenge.py` |

Each cycle is written up in `reports/part4_improvement_cycles.md` in the order
the brief requires: Baseline → Experimental settings → Controlled modification
→ Evaluation → Analysis → Conclusion.
