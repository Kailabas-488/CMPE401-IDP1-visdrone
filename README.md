# Small-Object Detection from Drones: YOLO26 on VisDrone-DET

Design, optimization and comparative evaluation of modern YOLO detectors on
aerial imagery, where most objects are smaller than 32x32 pixels.
CMPE 401 (Deep Learning for Engineers), UBC Okanagan, Instructor-defined Project 1.

> **Status:** code and experiment plan complete; training in progress.
> Sections marked *pending* are filled in as results arrive.

## Objective

VisDrone-DET images are taken from drones at varying altitudes. Scenes are
dense (often hundreds of objects per image), objects are tiny, and the ten
classes are heavily imbalanced. This project asks:

1. How well does a current detector, **YOLO26**, handle these conditions out of
   the box? (baseline)
2. Where does it fall short: capacity, data, resolution, or optimisation?
   (loss and fitting analysis, controlled experiments)
3. Which principled changes fix those shortcomings, and by how much?
   (improvement cycles)
4. How does YOLO26 compare with earlier YOLO generations trained the same way?
   (version comparison)

## Results at a glance

*Pending.* This section will hold the headline table (baseline vs final model
on val and test-dev) and the three to five key findings, each linked to the
report that supports it.

| Model | Image size | mAP50 | mAP50-95 | AP small | Params (M) | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| YOLO26s baseline | 640 | – | – | – | 9.5 | – |
| Final model | – | – | – | – | – | – |

## Dataset

[VisDrone2019-DET](https://github.com/VisDrone/VisDrone-Dataset), task 1
(object detection in images). Ten classes: pedestrian, people, bicycle, car,
van, truck, tricycle, awning-tricycle, bus, motor.

| Split | Images | Role here |
|---|---:|---|
| train | 6,471 | Training (and seeded 25% / 50% subsets) |
| val | 548 | Every design decision |
| test-dev | 1,610 | Held-out result, never tuned against |
| test-challenge | 1,580 | Labels withheld; predictions exported in VisDrone format |

The data is downloaded and converted to YOLO format automatically by
Ultralytics' `VisDrone.yaml` on first use. Object-size and class statistics:
[results/tables/dataset_stats.md](results/tables/dataset_stats.md) *(pending)*.

## Models

| Model | Role | Why |
|---|---|---|
| YOLO26s | Main model | Newest Ultralytics generation: NMS-free one-to-one head, no DFL, small-target-aware label assignment (STAL), MuSGD optimizer |
| YOLO26n, YOLO26m | Capacity experiments | Same architecture at a quarter and twice the parameters |
| YOLO26s-P2 | Improvement candidate | Extra stride-4 detection head for very small objects |
| YOLO11s, YOLOv8s | Version comparison | Previous generations under the identical training recipe |

All models start from COCO-pretrained weights.

## Method

```mermaid
flowchart LR
    B[Part I<br/>Baseline<br/>YOLO26s, 640 px] --> A[Part II<br/>Loss and fitting<br/>analysis]
    A --> C[Part III<br/>Controlled experiments<br/>capacity, resolution, data size]
    C --> I[Part IV<br/>Improvement cycles<br/>one change each]
    I --> F[Final model<br/>test-dev + test-challenge]
    B --> V[Part V<br/>YOLO11s, YOLOv8s<br/>same recipe]
```

Every run is defined by one file in [configs/experiments/](configs/experiments/)
that changes **one** setting from [configs/base.yaml](configs/base.yaml).
`tests/test_configs.py` checks that rule. The full plan, with the question each
run answers, is in [docs/EXPERIMENT_PLAN.md](docs/EXPERIMENT_PLAN.md).

Evaluation is identical for every run: confidence 0.001, at most 500 detections
per image (the VisDrone protocol limit), Ultralytics P / R / mAP plus
COCO-style AP by object size. Details and the caveats that matter when reading
YOLO26 loss curves: [docs/EVALUATION_PROTOCOL.md](docs/EVALUATION_PROTOCOL.md).

## Reports

| Part | Report |
|---|---|
| I. Baseline | [reports/part1_baseline.md](reports/part1_baseline.md) |
| II. Loss and fitting analysis | [reports/part2_fitting_analysis.md](reports/part2_fitting_analysis.md) |
| III. Controlled experiments | [reports/part3_controlled_experiments.md](reports/part3_controlled_experiments.md) |
| IV. Improvement cycles | [reports/part4_improvement_cycles.md](reports/part4_improvement_cycles.md) |
| V. Version comparison | [reports/part5_version_comparison.md](reports/part5_version_comparison.md) |

## Repository layout

```
configs/
  base.yaml                 shared training and evaluation settings
  experiments/*.yaml        one file per run: the single change and its hypothesis
src/
  train.py                  train experiments; resumes after a disconnect
  evaluate.py               metrics, per-class table, confusion matrix, latency
  coco_eval.py              COCO-style AP by object size at 500 detections
  plot_curves.py            loss and metric curves, run overlays
  compare.py                comparison tables and charts across runs
  dataset_stats.py          label check, object sizes, density and class balance
  export_results.py         collect small result files from Drive
  predict_challenge.py      test-challenge predictions in VisDrone format
  budget.py                 Colab compute-unit accounting and projection
notebooks/colab_runner.ipynb  the cells to run on a Colab GPU
notebooks/analysis.ipynb      every figure and table, regenerated from results/
docs/                       workflow, experiment plan, evaluation protocol, GitHub guide
reports/                    analysis for each part of the brief
results/                    exported run results, figures and tables
tests/test_configs.py       checks that every experiment is a controlled change
```

## Reproducing the results

Training needs a GPU. The setup used here is VS Code with the Google Colab
extension, with checkpoints on Google Drive: step-by-step instructions in
[docs/WORKFLOW.md](docs/WORKFLOW.md).

```bash
pip install -r requirements.txt

python src/train.py --exp p1_baseline --smoke     # 1 short epoch: checks the whole pipeline
python src/train.py --exp p1_baseline             # train and evaluate on val and test-dev
python src/plot_curves.py --exp p1_baseline       # loss and metric figures
python src/compare.py --group resolution          # comparison table for one experiment group
```

Each run records its full settings, library versions, GPU, git commit and
per-epoch timing. Library versions are pinned in `requirements.txt`
(Ultralytics 8.4.210).

### Trained weights

*Pending.* Final `best.pt` files will be attached to a GitHub Release and
linked here.

## Key artifacts

| What | Where |
|---|---|
| Per-epoch losses and metrics of each run | `results/<run>/results.csv` |
| Full training settings of each run | `results/<run>/args.yaml`, `results/<run>/run_meta.json` |
| Validation and test-dev metrics | `results/<run>/eval_val/metrics.json`, `results/<run>/eval_test/metrics.json` |
| Per-class results and confusion matrices | `results/<run>/eval_<split>/per_class.csv`, `confusion_matrix.csv` |
| Figures and comparison tables | `results/figures/`, `results/tables/` |
| All of the above, browsable | `notebooks/analysis.ipynb` |
| Trained weights | GitHub Release *(pending)*; full checkpoints on Google Drive |

## Limitations

- The COCO-style metrics here do not apply VisDrone's "ignored region" masks, so
  they are comparable across runs in this repo but not with the official
  leaderboard.
- Each configuration is trained once (seed 0). Differences under about 0.5
  mAP50-95 are within run-to-run noise and are not claimed as effects.

## Acknowledgements

Dataset: Zhu et al., "Detection and Tracking Meet Drones Challenge," IEEE TPAMI,
2021. Models and training framework: [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
