# Comparison: baseline (test-dev)

Reference run: `p1_baseline`. Accuracy values are x100. P, R, mAP50 and mAP50-95 are the Ultralytics metrics. AP by object size and AR@500 use the COCO protocol with at most 500 detections per image (small < 32x32 px, medium up to 96x96 px, large above).

## Accuracy

| Run | What changed | Size (px) | P | R | mAP50 | mAP50-95 | Δ mAP50-95 | AP small | AP medium | AP large | AR@500 |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| p1_baseline | nothing (reference run) | 640 | 46.1 | 36.5 | 33.2 | 18.7 | – | 9.8 | 28.4 | 37.7 | 36.4 |

## Cost

Parameters and GFLOPs are for the fused model at 640 px. Latency is measured with batch size 1 (`evaluate.py --speed`) and is only comparable between runs timed on the same GPU.

| Run | Params (M) | GFLOPs | Weights (MB) | Train time (h) | Train GPU | Post-processing | Inference (ms) | Post-process (ms) | Latency (ms/img) | FPS | Speed GPU |
|---|---:|---:|---:|---:|---|---|---|---|---|---|---|
| p1_baseline | 9.47 | 20.78 | 20.31 | 5.62 | Tesla T4 | nms | – | – | – | – | – |
