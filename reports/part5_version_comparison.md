# Part V: Comparison across YOLO versions

> All models are trained with identical settings (`configs/base.yaml`).
> Time them in one session so latency is measured on the same GPU:
> `python src/evaluate.py --exp p1_baseline p5_yolo11s p5_yolov8s --speed`
> `python src/evaluate.py --exp p1_baseline --nms-free --speed`
> then `python src/compare.py --group versions --variants nmsfree`.

## Comparison table

> Paste `results/tables/versions_val.md`: mAP, precision, recall, model size,
> training time, inference speed.

TODO

## Confusion matrices

> Show `eval_val/confusion_matrix_normalized.png` for YOLO26s and YOLO11s side by
> side. Which classes are confused with each other, and does that differ?

TODO

## Architectural explanation

> Connect differences to design: YOLO26 removes DFL, adds an NMS-free
> one-to-one head, STAL label assignment and the MuSGD optimizer. Which of these
> plausibly explains each difference you measured? Note that loss values are
> not comparable across families (different loss terms).

TODO

## NMS-free vs NMS for YOLO26

TODO: accuracy and post-processing time of both modes.
