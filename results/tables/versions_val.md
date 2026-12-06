# Comparison: versions (validation)

Reference run: `p1_baseline`. Accuracy values are x100. P, R, mAP50 and mAP50-95 are the Ultralytics metrics. AP by object size and AR@500 use the COCO protocol with at most 500 detections per image (small < 32x32 px, medium up to 96x96 px, large above).

## Accuracy

| Run | What changed | Size (px) | P | R | mAP50 | mAP50-95 | Δ mAP50-95 | AP small | AP medium | AP large | AR@500 |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| p1_baseline | nothing (reference run) | 640 | 52.8 | 40.8 | 40.5 | 23.4 | – | 14.4 | 34.4 | 49.1 | 39.8 |
| p1_baseline [nmsfree] | nms-free (one-to-one head) | 640 | 51.3 | 40.2 | 39.7 | 22.9 | -0.5 | 14.3 | 33.7 | 48.0 | 40.0 |
| p5_yolo11s | model family YOLO26s -> YOLO11s | 640 | 52.8 | 39.7 | 39.4 | 22.8 | -0.6 | 13.6 | 34.0 | 46.5 | 38.6 |

## Cost

Parameters and GFLOPs are for the fused model at 640 px. Latency is measured with batch size 1 (`evaluate.py --speed`) and is only comparable between runs timed on the same GPU.

| Run | Params (M) | GFLOPs | Weights (MB) | Train time (h) | Train GPU | Post-processing | Inference (ms) | Post-process (ms) | Latency (ms/img) | FPS | Speed GPU |
|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---|
| p1_baseline | 9.47 | 20.78 | 20.31 | 5.62 | Tesla T4 | nms | 16.885 | 2.223 | 19.999 | 50.0 | Tesla T4 |
| p1_baseline [nmsfree] | 9.47 | 20.78 | 20.31 | 5.62 | Tesla T4 | nms-free (one-to-one head) | 18.052 | 0.29 | 19.275 | 51.9 | Tesla T4 |
| p5_yolo11s | 9.42 | 21.44 | 19.17 | 5.0 | Tesla T4 | nms | 14.579 | 2.079 | 17.58 | 56.9 | Tesla T4 |
