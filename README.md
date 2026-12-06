# Small-Object Detection from Drones: YOLO26 on VisDrone-DET

Design, optimization and comparative evaluation of modern YOLO detectors on
aerial imagery, where two thirds of the objects are smaller than 32 × 32 pixels.
CMPE 401 (Deep Learning for Engineers), UBC Okanagan, Instructor-defined Project 1.

> **Status:** complete. Eight training runs, each 100 epochs or the equivalent
> number of optimizer steps, all on one Colab T4 with identical settings. Every
> number below comes from the files in [results/](results/) and can be
> regenerated with [notebooks/analysis.ipynb](notebooks/analysis.ipynb).

## Results at a glance

Validation (548 images) is used for every decision; test-dev (1,610 images) is
reported and never tuned against. Accuracy values are × 100.

| Model | Input | val P | val R | val mAP50 | **val mAP50-95** | val AP small | **test-dev mAP50-95** | Time / image (batch 16, T4) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO26s baseline | 640 px | 52.8 | 40.8 | 40.5 | 23.4 | 14.4 | 18.7 | 9.9 ms |
| YOLO26s at 960 px (final model) | 960 px | 60.1 | 48.8 | 50.3 | 30.2 | 21.1 | 23.8 | 17.0 ms |
| Final model + tiled inference | 960 px, 640 px tiles | 59.8 | 53.3 | 54.0 | **33.0** | 26.2 | **25.4** | 151.6 ms |

**Key findings**

1. **Input resolution is the largest single lever.** Training and testing at
   960 instead of 640 px raises val mAP50-95 from 23.4 to 30.2 (+29% relative)
   with the same 9.5 M parameters. AP on small objects rises by almost half
   (14.4 → 21.1).
2. **At full data, the baseline is limited by capacity and resolution, not by
   overfitting.** Its validation loss levels off and rises only slightly (+0.03)
   after epoch 76. YOLO26m (+3.9 mAP50-95) and 960 px (+6.8) both help, while a
   regulariser (multi-scale training) costs 1.5.
3. **Less data causes clear overfitting.** With 25% of the training images and
   the same number of optimizer steps, validation loss turns upward a quarter of
   the way through training, the final train–validation gap triples and
   mAP50-95 drops by 4.8. Each halving of the data costs about 2.4 mAP50-95.
4. **Tiled inference adds a further +2.8 (val) and +1.6 (test-dev)** by
   enlarging small objects, at the cost of large-object AP and about 9× the
   inference time.
5. **YOLO26s and YOLO11s are on par under one training recipe** (23.4 vs 22.8
   val mAP50-95, a gap close to single-run noise). YOLO26s has slightly higher
   recall and AP on small and large objects; YOLO11s is about 2 ms faster per
   image at batch size 1 on the T4.

## Contents

- [Objective](#objective) · [Dataset](#dataset) · [Models](#models) · [Method](#method)
- [Part I: Baseline](#part-i-baseline)
- [Part II: Loss curves and fitting analysis](#part-ii-loss-curves-and-fitting-analysis)
- [Part III: Controlled experiments](#part-iii-controlled-experiments)
- [Part IV: Improvement cycles](#part-iv-improvement-cycles)
- [Part V: YOLO26s vs YOLO11s](#part-v-yolo26s-vs-yolo11s)
- [Final model and test-challenge](#final-model-and-test-challenge)
- [Reproducing the results](#reproducing-the-results) · [Repository layout](#repository-layout) · [Limitations](#limitations)

## Objective

VisDrone-DET images are taken from drones at varying altitudes. Scenes are
dense (up to 902 objects in one image), objects are tiny, and the ten classes
are heavily imbalanced. This project asks:

1. How well does a current detector, **YOLO26**, handle these conditions after
   fine-tuning? (Part I)
2. Where does it fall short: capacity, data, resolution, or optimisation?
   (Parts II and III)
3. Which principled changes fix those shortcomings, and by how much? (Part IV)
4. How does YOLO26 compare with the previous generation, YOLO11, trained the
   same way? (Part V)

## Dataset

[VisDrone2019-DET](https://github.com/VisDrone/VisDrone-Dataset), task 1
(object detection in images). Ten classes: pedestrian, people, bicycle, car,
van, truck, tricycle, awning-tricycle, bus, motor. The data is downloaded and
converted to YOLO format by Ultralytics' `VisDrone.yaml`. Every converted label
was checked before training (`src/dataset_stats.py`).

| | train | val | test-dev | test-challenge |
|---|---:|---:|---:|---:|
| Images | 6,471 | 548 | 1,610 | 1,580 |
| Labelled objects | 343,204 | 38,759 | 75,102 | withheld |
| Objects per image (mean / max) | 53.0 / 902 | 70.7 / 317 | 46.6 / 461 | – |
| Small objects (< 32 × 32 px) | 60.5% | 68.6% | 67.7% | – |
| Large objects (> 96 × 96 px) | 5.5% | 2.8% | 3.2% | – |
| Role here | training (and 25% / 50% subsets) | every design decision | held-out result | predictions only |

The class balance is extreme: cars are 42.2% of training objects and
awning-tricycles 0.9%. Full statistics:
[results/tables/dataset_stats.md](results/tables/dataset_stats.md).

## Models

| Model | Parameters | GFLOPs (640 px) | Role |
|---|---:|---:|---|
| YOLO26s | 9.47 M | 20.8 | Main model and baseline |
| YOLO26n / YOLO26m | 2.39 M / 20.36 M | 5.4 / 68.1 | Capacity experiments |
| YOLO11s | 9.42 M | 21.4 | Previous generation, same recipe (Part V) |

YOLO26 is the newest Ultralytics generation: it has an NMS-free one-to-one
head, drops Distribution Focal Loss, uses small-target-aware label assignment
and the MuSGD optimizer. All models start from COCO-pretrained weights.

## Method

```mermaid
flowchart LR
    B[Part I<br/>Baseline<br/>YOLO26s, 640 px] --> A[Part II<br/>Loss and fitting<br/>analysis]
    A --> C[Part III<br/>Controlled experiments<br/>capacity, resolution, data size]
    C --> I1[Part IV, cycle 1<br/>multi-scale training<br/>rejected]
    C --> F[Final model<br/>YOLO26s at 960 px]
    I1 --> I2
    F --> I2[Part IV, cycle 2<br/>tiled inference<br/>adopted]
    I2 --> T[test-dev +<br/>test-challenge]
    B --> V[Part V<br/>YOLO11s<br/>same recipe]
```

**Rules that keep every comparison controlled**

- **One change per run.** Each run is one file in
  [configs/experiments/](configs/experiments/) that overrides one setting of
  [configs/base.yaml](configs/base.yaml); `tests/test_configs.py` enforces it.
- **Same recipe everywhere:** 100 epochs with no early stopping, batch 8, MuSGD
  (lr0 0.01, linear decay to 1%), weight decay 0.0005, 3 warm-up epochs, mosaic
  off for the last 10 epochs, seed 0, deterministic, no image cache, all on a
  Colab T4.
- **Equal optimizer steps for the data-size runs:** with 50% or 25% of the
  images, the epochs, warm-up and mosaic-off window are doubled or quadrupled.
- **Decide on val, report on test-dev.**
- **One evaluation for all:** `best.pt`, confidence 0.001, at most 500
  detections per image (the VisDrone limit). Ultralytics P / R / mAP plus
  COCO-style AP by object size. Details:
  [docs/EVALUATION_PROTOCOL.md](docs/EVALUATION_PROTOCOL.md).

| Run | Part | The one change | Training (T4 hours) |
|---|---|---|---:|
| `p1_baseline` | I, II | none: YOLO26s, 640 px | 5.6 |
| `p3_size_n` | II, III | model s → n | 5.6 |
| `p3_size_m` | II, III | model s → m | 7.6 |
| `p3_res_960` | III | image size 640 → 960 px | 9.4 |
| `p3_data_50` | II, III | 50% of training images, 200 epochs | 5.9 |
| `p3_data_25` | II, III | 25% of training images, 400 epochs | 6.8 |
| `p4_multi_scale` | IV | multi-scale training (480–800 px per batch) | 6.1 |
| `p5_yolo11s` | V | model family YOLO26s → YOLO11s | 5.0 |

Candidates that were considered but not run, and why, are listed in
[docs/EXPERIMENT_PLAN.md](docs/EXPERIMENT_PLAN.md).

## Part I: Baseline

YOLO26s fine-tuned at 640 px for 100 epochs.

| Split | P | R | mAP50 | mAP50-95 | AP small | AP medium | AP large |
|---|---:|---:|---:|---:|---:|---:|---:|
| val | 52.8 | 40.8 | 40.5 | 23.4 | 14.4 | 34.4 | 49.1 |
| test-dev | 46.1 | 36.5 | 33.2 | 18.7 | 9.8 | 28.4 | 37.7 |

![Baseline training and validation loss](results/figures/p1_baseline_loss.png)
![Baseline validation metrics per epoch](results/figures/p1_baseline_metrics.png)

Per class (val mAP50-95): car 54.5, bus 39.0, van 30.9, truck 24.0, motor 21.1,
pedestrian 19.8, tricycle 15.1, people 12.9, awning-tricycle 10.4, bicycle 6.1.
The ranking follows object size and frequency: large, common cars are detected
well, while thin, small and rare classes (bicycle, awning-tricycle) are not.
The confusion matrix ([Part V](#part-v-yolo26s-vs-yolo11s)) shows the two main
error types: missed small objects, and confusion between visually similar
classes (van → car, bicycle → motor, people → pedestrian).

Tables: [baseline_val.md](results/tables/baseline_val.md),
[baseline_val_per_class.md](results/tables/baseline_val_per_class.md),
[baseline_test.md](results/tables/baseline_test.md).

## Part II: Loss curves and fitting analysis

**How to read the curves.** Training loss is measured on augmented images
(mosaic, scaling, colour jitter) and validation loss on clean images, so early
on the training loss sits *above* the validation loss without anything being
wrong. When mosaic is switched off for the last 10 epochs, the training images
get easier and the training loss drops in a step (dashed line). YOLO26 logs the
losses of its one-to-one head, so loss values are compared only between YOLO26
runs.

### Convergence of the baseline

| Quantity (baseline, total loss) | Value |
|---|---:|
| Training loss, epoch 1 → 100 | 4.33 → 2.63 |
| Validation loss, epoch 1 → 100 | 3.60 → 3.09 |
| Lowest validation loss | 3.06 at epoch 76 |
| Highest val mAP50-95 during training | 23.3 at epoch 50 (23.4 when `best.pt` is re-evaluated) |
| Val mAP50-95 at epoch 100 | 22.4 |

- **The model converged.** Validation loss falls quickly for 20 epochs, then
  flattens; mAP50-95 reaches its plateau around epoch 40–50.
- **Mild overfitting appears late.** Training loss keeps falling to the last
  epoch, while validation loss bottoms out at epoch 76 and ends 0.03 higher.
  The classification term rises first. mAP50-95 slowly loses 0.9 points after
  epoch 50. Because `best.pt` is selected on validation fitness, the reported
  model is the epoch-50 checkpoint, before this drift.
- **No sign of underfitting at this capacity.** The validation curve is flat,
  not still falling, so more epochs would not help. Part III shows that the gap
  to better results is closed by more capacity or resolution, not by training
  longer.

### Effect of dataset size

![Training loss, validation loss and mAP for 25%, 50% and 100% of the training images](results/figures/compare_data_size_curves.png)

The x-axis is the share of training completed, because the three runs make the
same number of optimizer steps over 400, 200 and 100 epochs.

| Training images | Final training loss | Lowest val loss at | Val loss rise after its minimum | Final gap (val − train) | val mAP50-95 |
|---|---:|---:|---:|---:|---:|
| 1,618 (25%) | 2.16 | 24% of training | +0.256 | 1.42 | 18.6 |
| 3,236 (50%) | 2.44 | 41% of training | +0.108 | 0.85 | 21.0 |
| 6,471 (100%) | 2.63 | 76% of training | +0.030 | 0.45 | 23.4 |

With fewer images, each one is seen more often. The model memorises them:
training loss ends *lower* than with the full set, while validation loss turns
upward earlier and climbs further. This is overfitting caused by dataset size.
The accuracy cost is close to linear in the logarithm of the data (−2.4 and
−4.8 mAP50-95 per halving), so the full dataset is not saturated and more data
would still help.

### Effect of model capacity

![Training loss, validation loss and mAP for YOLO26n, s and m](results/figures/compare_capacity_curves.png)

| Model | Parameters | Final training loss | Final val loss | Lowest val loss at | Final gap | val mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|
| YOLO26n | 2.4 M | 3.19 | 3.36 | epoch 86 | 0.18 | 18.4 |
| YOLO26s | 9.5 M | 2.63 | 3.09 | epoch 76 | 0.45 | 23.4 |
| YOLO26m | 20.4 M | 2.29 | 2.89 | epoch 60 | 0.60 | 27.3 |

- **YOLO26n underfits.** It has the highest training loss, the smallest gap,
  and a validation loss that flattens without turning upward (+0.007 after its
  minimum). The model is too small to fit the data, not memorising it.
- **YOLO26m fits better and overfits earlier.** It has the lowest training and
  validation losses and the best accuracy, but its validation loss bottoms out
  16 epochs earlier than YOLO26s and the gap is the widest.
- **Causes.** More capacity lowers both training and validation loss (less
  underfitting), but also lets the model memorise sooner (earlier overfitting).
  At 6,471 images the first effect dominates up to 20 M parameters, so the
  baseline sits on the under-capacity side. Dataset size moves the balance the
  other way, as the previous section shows.

## Part III: Controlled experiments

Three groups of controlled experiments, each changing one variable of the
baseline. Settings are in [Method](#method); each config states its hypothesis.

| Run | Variable | val P | val R | val mAP50 | val mAP50-95 | Δ vs baseline | AP small | AP medium | AP large | test-dev mAP50-95 | Training (h) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `p1_baseline` | reference | 52.8 | 40.8 | 40.5 | 23.4 | – | 14.4 | 34.4 | 49.1 | 18.7 | 5.6 |
| `p3_size_n` | model n (2.4 M) | 45.5 | 35.1 | 33.4 | 18.4 | −5.0 | 10.3 | 27.8 | 44.0 | 15.3 | 5.6 |
| `p3_size_m` | model m (20.4 M) | 58.7 | 45.5 | 46.2 | 27.3 | +3.9 | 18.5 | 38.8 | 56.0 | 21.8 | 7.6 |
| `p3_res_960` | 960 px | 60.1 | 48.8 | 50.3 | 30.2 | **+6.8** | 21.1 | 42.3 | 54.2 | 23.8 | 9.4 |
| `p3_data_50` | 50% of images | 50.2 | 37.5 | 36.6 | 21.0 | −2.4 | 13.1 | 30.5 | 47.7 | 16.2 | 5.9 |
| `p3_data_25` | 25% of images | 47.6 | 34.4 | 33.1 | 18.6 | −4.8 | 11.3 | 27.1 | 37.3 | 14.1 | 6.8 |

![Validation metrics, capacity experiments](results/figures/compare_capacity_val_bars.png)
![Validation metrics, resolution experiment](results/figures/compare_resolution_val_bars.png)

**Model capacity (n / s / m).** Accuracy grows with size but with diminishing
returns: s → m doubles the parameters and triples the GFLOPs for +3.9, while
n → s gained 5.0. Training time did not scale with model size: YOLO26n took as
long as YOLO26s. On a T4 with 2 CPU cores, data loading and augmentation, not
the GPU, set the pace for the small models.

**Input resolution (640 / 960 px).** This is the largest gain of any single
change (+6.8 mAP50-95, +8.0 recall), at an unchanged parameter count. Most
VisDrone images are 1,360 px wide or more, so at 640 px a 20-pixel pedestrian
shrinks to under 10 pixels, about one cell of the stride-8 feature map. At
960 px it covers 2.25× as many pixels. The gain is largest where that matters:
AP small +6.7 (+47% relative) and AP medium +7.9. The costs are 1.7× the
training time and 1.1× the batch-1 latency (20.0 → 21.9 ms).

Higher resolution also brings overfitting forward. The 960 px run's validation
loss is lowest at epoch 46 (baseline: epoch 76) and ends 0.07 higher, and its
val mAP50-95 falls from 30.2 at epoch 43 to 28.7 at epoch 100. The evaluated
`best.pt` is the epoch-43 checkpoint, so the reported numbers come from before
this drift. Fewer epochs or stronger regularisation at 960 px might gain more.

**Dataset size (25 / 50 / 100%).** −2.4 per halving, with clear overfitting at
the smaller sizes (Part II). Collecting more labelled images would be the next
most valuable improvement.

**Held-out check.** test-dev ranks the runs in the same order as val, except
that YOLO26n and the 25% run (0.2 apart on val) swap places, so no decision
rests on a val-only effect.

Tables: [capacity_val.md](results/tables/capacity_val.md),
[resolution_val.md](results/tables/resolution_val.md),
[data_size_val.md](results/tables/data_size_val.md).

## Part IV: Improvement cycles

Two cycles, each Baseline → Settings → Controlled modification → Evaluation →
Analysis → Conclusion. The first tested a regulariser and was rejected. The
second followed what that result and Part III pointed to.

### Cycle 1: multi-scale training (overfitting control), rejected

- **Baseline:** `p1_baseline`, val mAP50-95 23.4.
- **Settings:** identical to the baseline (Method section), same 100 epochs and seed.
- **Controlled modification:** `multi_scale` 0 → 0.25. Each batch is trained at
  a random size between 480 and 800 px, on top of the default ±50% random
  scaling.
- **Justification:** Part II showed late overfitting: validation loss rising
  after epoch 76 and mAP drifting down after epoch 50. Scale augmentation is a
  standard regulariser. Showing each object at several sizes increases the
  effective diversity of the data and should make the model more
  scale-invariant, which suits a drone dataset where altitude changes object
  size.

| Run | val P | val R | val mAP50 | val mAP50-95 | AP small | AP medium | AP large | Lowest val loss at | Final gap | test-dev mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 52.8 | 40.8 | 40.5 | 23.4 | 14.4 | 34.4 | 49.1 | epoch 76 | 0.45 | 18.7 |
| Multi-scale 0.25 | 50.2 | 38.5 | 38.1 | 21.9 | 12.8 | 32.5 | 48.5 | epoch 62 | 0.47 | 17.4 |
| Change | −2.6 | −2.3 | −2.4 | **−1.5** | −1.6 | −1.9 | −0.6 | | +0.02 | −1.3 |

![Baseline vs multi-scale: losses and mAP](results/figures/compare_improvements_curves.png)

- **Evaluation:** every accuracy metric is lower, on val and on test-dev. The
  training loss is slightly higher throughout, as expected from a regulariser,
  but the validation loss is higher too and still turns upward. The overfitting
  it targeted was not reduced: the gap is unchanged.
- **Analysis:** two effects explain the result.
  - The size range is centred on 640 px, so about half of all batches train
    *below* 640 px. They shrink objects that are already tiny (68.6% of val
    objects are under 32 px), and small-object AP drops the most.
  - The diagnosis in Part II shows that the baseline is mainly limited by
    capacity and resolution (bias), not by overfitting (variance): the
    validation loss rose only 0.03 after its minimum. A regulariser targets the
    smaller of the two problems.
- **Conclusion:** rejected. On VisDrone, an improvement must *increase* the
  effective resolution of small objects, not vary it around 640 px. This
  motivates cycle 2.

### Cycle 2: tiled inference on the 960 px model, adopted

- **Baseline:** `p3_res_960`, the best trained model from Part III (val
  mAP50-95 30.2).
- **Settings:** same weights (`best.pt`), same 960 px input, confidence 0.001,
  at most 500 detections. No retraining.
- **Controlled modification:** at inference, each image is split into
  640 × 640-pixel tiles of the original image that overlap by 20%. Each tile is
  resized to the model's 960 px input, and the detections are mapped back and
  merged with NMS (Ultralytics' built-in `tile` option, `evaluate.py --tile 640`).
  Objects appear about 2–3× larger than when the whole image is resized to
  960 px.
- **Justification:** Part III identified resolution as the strongest lever and
  small objects as the weakest point. Training at 1,280 px would take about 4×
  the baseline's T4 time; tiling raises the effective resolution at test time
  only, with no retraining.

| p3_res_960 | val P | val R | val mAP50 | val mAP50-95 | AP small | AP medium | AP large | test-dev mAP50-95 | test-dev AP small | test-dev AP large | Time / image (batch 16) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Whole image | 60.1 | 48.8 | 50.3 | 30.2 | 21.1 | 42.3 | 54.2 | 23.8 | 13.9 | 47.6 | 17.0 ms |
| 640 px tiles | 59.8 | 53.3 | 54.0 | 33.0 | 26.2 | 42.5 | 36.9 | 25.4 | 17.4 | 32.6 | 151.6 ms |
| Change | −0.3 | **+4.5** | +3.7 | **+2.8** | +5.1 | +0.2 | −17.3 | **+1.6** | +3.5 | −15.0 | ≈ 9× |

![Baseline, 960 px and 960 px tiled on val](results/figures/compare_final_val_bars.png)

- **Evaluation:** +2.8 val mAP50-95, confirmed on test-dev (+1.6). Recall and
  small-object AP rise; precision is unchanged.
- **Analysis:** tiling finds small objects that the whole-image pass misses,
  hence the jump in recall. An object wider than the 128 px overlap that lies
  across a tile border is never seen whole by any tile, so it is detected as
  fragments and large-object AP falls sharply. The trade is
  favourable on VisDrone because large objects are only 2.8% of val objects.
  The cost is speed: about 9× slower, which rules it out for real-time use.
- **Conclusion:** adopted for accuracy-first evaluation (test-dev and
  test-challenge), but not as a real-time configuration. A natural next step is
  to merge whole-image and tile detections, recovering large objects while
  keeping the small-object gain.

Tables: [improvements_val.md](results/tables/improvements_val.md),
[final_val.md](results/tables/final_val.md).

## Part V: YOLO26s vs YOLO11s

Both models are trained with the identical recipe, seed and GPU, and timed in
the same Colab session at batch size 1.

| Validation | YOLO26s | YOLO26s, NMS-free head | YOLO11s |
|---|---:|---:|---:|
| Precision | 52.8 | 51.3 | 52.8 |
| Recall | 40.8 | 40.2 | 39.7 |
| mAP50 | 40.5 | 39.7 | 39.4 |
| mAP50-95 | **23.4** | 22.9 | 22.8 |
| AP small / medium / large | 14.4 / 34.4 / 49.1 | 14.3 / 33.7 / 48.0 | 13.6 / 34.0 / 46.5 |
| test-dev mAP50-95 | 18.7 | – | 18.1 |
| Parameters | 9.47 M | 9.47 M | 9.42 M |
| GFLOPs (640 px) | 20.8 | 20.8 | 21.4 |
| Weights file | 20.3 MB | 20.3 MB | 19.2 MB |
| Training time (T4) | 5.6 h | – | 5.0 h |
| Inference + post-processing, batch 1 | 16.9 + 2.2 ms | 18.1 + 0.3 ms | 14.6 + 2.1 ms |
| Total latency, batch 1 (FPS) | 20.0 ms (50.0) | 19.3 ms (51.9) | 17.6 ms (56.9) |

![Validation metrics: YOLO26s, YOLO26s NMS-free and YOLO11s](results/figures/compare_versions_val_bars.png)

| YOLO26s confusion matrix (val, normalised) | YOLO11s confusion matrix (val, normalised) |
|---|---|
| ![YOLO26s confusion matrix](results/p1_baseline/eval_val/confusion_matrix_normalized.png) | ![YOLO11s confusion matrix](results/p5_yolo11s/eval_val/confusion_matrix_normalized.png) |

- **Accuracy:** YOLO26s leads by 0.6 mAP50-95 on val and test-dev, with higher
  recall and better small- and large-object AP. One training run per model
  cannot separate a 0.6 gap from seed noise, so the two are best described as
  on par.
- **Errors:** the confusion matrices are nearly identical. Both models miss a
  third of pedestrians and people. Both confuse van with car (46% of vans
  predicted as car) and bicycle with motor (about 25%). The newer architecture
  does not change which classes are hard.
- **Speed and size:** same size and compute. On the T4 at batch 1, YOLO11s is
  2.4 ms faster per image. YOLO26's NMS-free head removes almost all
  post-processing (2.2 → 0.3 ms) for −0.5 mAP50-95; its advantage is
  deployment without NMS rather than raw GPU speed.
- **Losses are not compared across the two families.** YOLO11 logs a DFL loss
  from a one-to-many head, YOLO26 an L1 loss from its one-to-one head, so the
  values are on different scales.

Table: [versions_val.md](results/tables/versions_val.md).

## Final model and test-challenge

**Final model:** YOLO26s trained at 960 px (`p3_res_960`), evaluated with 640 px
tiles. It was chosen on val, and test-dev was evaluated once:

| test-dev (1,610 images) | P | R | mAP50 | mAP50-95 | AP small | AP medium | AP large |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline (YOLO26s, 640 px) | 46.1 | 36.5 | 33.2 | 18.7 | 9.8 | 28.4 | 37.7 |
| YOLO11s, 640 px | 45.1 | 35.0 | 32.0 | 18.1 | 9.0 | 27.7 | 46.8 |
| Final model, whole image | 53.1 | 42.9 | 41.2 | 23.8 | 13.9 | 35.1 | 47.6 |
| **Final model, 640 px tiles** | 52.9 | 46.4 | 43.8 | **25.4** | 17.4 | 34.6 | 32.6 |

**Test-challenge.** Labels for the 1,580 test-challenge images are withheld.
`src/predict_challenge.py` wrote one prediction file per image in the official
VisDrone format (665,091 boxes at confidence 0.001, at most 500 per image).
The zipped submission is [`challenge_submission.zip`](https://github.com/Kailabas-488/CMPE401-IDP1-visdrone/releases/download/v1.0/challenge_submission.zip)
in the [v1.0 release](https://github.com/Kailabas-488/CMPE401-IDP1-visdrone/releases/tag/v1.0).

Table: [heldout_test.md](results/tables/heldout_test.md).

## Reproducing the results

Training needs a GPU. Here it ran in VS Code with the Google Colab extension on
a T4, with checkpoints on Google Drive: step-by-step instructions are in
[docs/WORKFLOW.md](docs/WORKFLOW.md), and the GPU cells are in
[notebooks/colab_runner.ipynb](notebooks/colab_runner.ipynb).

```bash
pip install -r requirements.txt                    # Ultralytics 8.4.210, pinned

python src/train.py --exp p1_baseline --smoke      # one short epoch: checks the pipeline
python src/train.py --exp p1_baseline              # train, then evaluate on val and test-dev
python src/evaluate.py --exp p1_baseline p5_yolo11s p3_res_960 --split val --speed
python src/evaluate.py --exp p3_res_960 --split val --tile 640 --tag tile640
python src/predict_challenge.py --exp p3_res_960 --download --tile 640
```

Figures and tables need no GPU:

```bash
pip install -r requirements-analysis.txt jupyter
jupyter nbconvert --execute --to notebook --inplace notebooks/analysis.ipynb
```

Each run records its full settings (`args.yaml`), library versions, GPU,
training sessions and per-epoch timing (`run_meta.json`, `timing.csv`). The
runs were trained from commit `ac822a6`; their `run_meta.json` files show
`dc0e28b`, the same code before a commit message was edited.

### Trained weights

The `best.pt` checkpoint of every run is in the
[v1.0 release](https://github.com/Kailabas-488/CMPE401-IDP1-visdrone/releases/tag/v1.0), named after its run:

| File | Model | val mAP50-95 |
|---|---|---:|
| [`p3_res_960.pt`](https://github.com/Kailabas-488/CMPE401-IDP1-visdrone/releases/download/v1.0/p3_res_960.pt) | **final model**, YOLO26s at 960 px | 30.2 (33.0 tiled) |
| [`p1_baseline.pt`](https://github.com/Kailabas-488/CMPE401-IDP1-visdrone/releases/download/v1.0/p1_baseline.pt) | baseline, YOLO26s at 640 px | 23.4 |
| [`p3_size_n.pt`](https://github.com/Kailabas-488/CMPE401-IDP1-visdrone/releases/download/v1.0/p3_size_n.pt) / [`p3_size_m.pt`](https://github.com/Kailabas-488/CMPE401-IDP1-visdrone/releases/download/v1.0/p3_size_m.pt) | YOLO26n / YOLO26m at 640 px | 18.4 / 27.3 |
| [`p3_data_50.pt`](https://github.com/Kailabas-488/CMPE401-IDP1-visdrone/releases/download/v1.0/p3_data_50.pt) / [`p3_data_25.pt`](https://github.com/Kailabas-488/CMPE401-IDP1-visdrone/releases/download/v1.0/p3_data_25.pt) | YOLO26s, 50% / 25% of the images | 21.0 / 18.6 |
| [`p4_multi_scale.pt`](https://github.com/Kailabas-488/CMPE401-IDP1-visdrone/releases/download/v1.0/p4_multi_scale.pt) | YOLO26s, multi-scale training | 21.9 |
| [`p5_yolo11s.pt`](https://github.com/Kailabas-488/CMPE401-IDP1-visdrone/releases/download/v1.0/p5_yolo11s.pt) | YOLO11s at 640 px | 22.8 |

```python
from ultralytics import YOLO

model = YOLO("p3_res_960.pt")
results = model.predict("drone_image.jpg", imgsz=960, max_det=500, tile=640)  # drop tile=640 for one pass
```

## Repository layout

```
configs/
  base.yaml                 shared training and evaluation settings
  experiments/*.yaml        one file per run: the single change and its hypothesis
src/
  train.py                  training; resumes from Drive after a disconnect
  evaluate.py               metrics, per-class table, confusion matrix, latency, tiling
  coco_eval.py              COCO-style AP by object size at 500 detections
  plot_curves.py            loss and metric curves, run overlays
  compare.py                comparison tables and charts across runs
  dataset_stats.py          label check, object sizes, density and class balance
  export_results.py         collects small result files from Drive
  predict_challenge.py      test-challenge predictions in VisDrone format
  budget.py                 Colab compute-unit accounting
notebooks/colab_runner.ipynb  the cells run on the Colab GPU, with their outputs
notebooks/analysis.ipynb      every figure and table, regenerated from results/
docs/                       workflow, experiment plan, evaluation protocol
results/<run>/              per-epoch log, settings, timing, val and test-dev evaluations
results/figures, tables/    comparison figures and tables
tests/test_configs.py       checks that every experiment is a controlled change
```

## Limitations

- **One run per configuration** (seed 0). Differences below about 0.5–1
  mAP50-95 are not claimed as effects.
- **Interrupted runs are not bit-identical.** Colab servers ended after about
  4 hours, so seven of the eight runs were resumed from their last checkpoint
  (two to four sessions each). Resuming restarts the augmentation random stream; the
  optimizer state and learning-rate schedule continue exactly.
- **COCO-style AP ignores VisDrone's "ignored regions"**, so absolute numbers are
  comparable within this repository but not with the official leaderboard.
- **Training times** come from a shared T4 with 2 CPU cores, where data loading
  often limits speed; they are comparable between runs here, not across
  hardware.

## Acknowledgements

Dataset: P. Zhu et al., "Detection and Tracking Meet Drones Challenge," IEEE
TPAMI, 2021. Models and training framework:
[Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
