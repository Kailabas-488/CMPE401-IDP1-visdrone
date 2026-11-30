# Evaluation protocol and what the logged numbers mean

Every number in this repository is produced the same way, so runs can be
compared with each other. This page records the choices behind that, and the
details of Ultralytics 8.4.210 that affect how the curves and tables should be
read.

## Splits

| Split | Images | Used for |
|---|---:|---|
| train | 6,471 | Training. The data-size experiments use seeded random subsets of it. |
| val | 548 | Per-epoch validation, model selection and every design decision. |
| test-dev | 1,610 | Reported once per run as the held-out result. No decision is based on it. |
| test-challenge | 1,580 | Labels are not public. Predictions are exported in the VisDrone format. |

Choosing settings on `val` and reporting on `test-dev` keeps the held-out
number honest: nothing was tuned against it.

## Metrics

| Metric | Source | Notes |
|---|---|---|
| Precision, recall, mAP50, mAP50-95 | Ultralytics validator | Precision and recall are at the confidence that maximises F1. |
| AP small / medium / large | `src/coco_eval.py` | COCO protocol, object area under 32x32 px, up to 96x96 px, above. |
| AR@1, @10, @100, @500 | `src/coco_eval.py` | Average recall at a cap on detections per image. |
| Per-class AP | Both | Ultralytics values in `per_class.csv`, with COCO AP alongside. |
| Latency | `evaluate.py --speed` | Batch size 1, pre-process + inference + post-process, GPU recorded. |
| Training time | `timing.csv` | Sum of per-epoch wall-clock time across sessions. |

### Detections per image: 500

VisDrone scenes are dense, with several hundred objects in the busiest images.
The Ultralytics default of 300 detections per image would cap recall there.
All validation, during training and after, keeps at most **500** detections per
image (`max_det: 500`), which is the VisDrone-DET protocol limit. Left unset,
Ultralytics raises the limit to the largest object count it finds, and that
would differ between the full training set and its subsets.

The COCO summary normally stops at 100 detections. `coco_eval.py` summarises at
500 instead, so the size-stratified AP is not cut off in dense images.

This is the COCO protocol applied to VisDrone labels. It is not the official
VisDrone MATLAB toolkit, which also discards detections inside "ignored
regions". Results here are comparable across runs in this repository, not with
the public leaderboard.

## Things to know when reading the curves

### Training loss is measured on augmented images

Training loss is computed on mosaic-augmented, rescaled, colour-jittered images.
Validation loss is computed on clean images. Training loss can sit above
validation loss without the model being wrong, so the **trend** of the gap is
informative and its sign is not.

### Mosaic switches off for the last 10 epochs

`close_mosaic: 10` turns mosaic off near the end. Training loss usually drops at
that epoch because the inputs become easier. `plot_curves.py` marks it.

### YOLO26 has two detection branches

YOLO26 trains a one-to-many branch and a one-to-one (NMS-free) branch together.

- The **logged loss terms** (`box`, `cls`, `l1` in `results.csv`, for both
  training and validation) come from the **one-to-one** branch.
- The loss that is actually optimised is a weighted sum of the two branches.
  The weight of the one-to-many branch decays linearly from 0.8 to 0.1 over
  training (progressive loss balancing).
- With the default setting used here (`nms` unset), **validation metrics** are
  computed from the **one-to-many** branch followed by NMS. Passing
  `--nms-free` to `evaluate.py` scores the one-to-one branch instead.

So for YOLO26 the loss curves and the mAP curves describe different branches.
YOLO11 and YOLOv8 have a single one-to-many head, and their third loss term is
DFL where YOLO26 has L1. Loss **values** are therefore not comparable between
model families. Loss **shapes** and all metrics are.

### The optimizer is pinned

`optimizer: auto` picks MuSGD above 10,000 iterations and AdamW below, with
different learning rates. A run with fewer iterations could switch optimizer
without any setting changing. `configs/base.yaml` pins MuSGD with `lr0=0.01`,
`momentum=0.9`, which is what auto selects for a full-length run.

### Data-size runs use matched optimizer steps

The 50% and 25% runs train for 200 and 400 epochs, with warm-up and the
mosaic-off window scaled the same way. Every data-size run therefore takes the
same number of optimizer steps as the baseline, and the only variable is how
many distinct images the model sees. Subsets are nested: the 25% subset is
contained in the 50% subset.

### Image caching is off in every run

Ultralytics can keep decoded images in RAM (`cache: ram`). This is not only a
speed setting. With the cache on, mosaic draws its three extra images from the
whole training set. With it off, mosaic draws them from the images each loader
worker read most recently (the last 8 x batch size = 64 images here). Ultralytics
also drops the cache by itself when memory is short, so on one machine a 25% run
could be cached while the full run is not. Every run here therefore uses
`cache: false`, and `train.py` stops a run whose cache setting differs.

The small mosaic pool makes augmentation a little less varied than with caching
on. It is the same for every run, so it does not affect comparisons, but it may
cost some absolute accuracy.

### Batch size is 8

BatchNorm statistics come from 8 images at a time, and gradients are accumulated
over 8 batches, so the weights are updated with the gradient of 64 images. The
batch was chosen so that every planned run, including 960 px and YOLO26m, fits
the same GPU (Colab T4, 15 GB) and can share one baseline.

## Reproducibility record

Each run folder holds:

- `args.yaml`: every Ultralytics training argument, including defaults.
- `run_meta.json`: the experiment file contents, dataset summary, library
  versions, GPU, git commit and one entry per training session.
- `timing.csv`: seconds per epoch, with the GPU and session number.
- `eval_<split>/metrics.json`: metrics with the evaluation settings used.

Seeds are fixed (`seed: 0`, `deterministic: true`). GPU training is still not
bit-for-bit repeatable, so expect differences of a few tenths
of a point of mAP between repeats. Differences of that size between two
experiments should not be read as an effect.
