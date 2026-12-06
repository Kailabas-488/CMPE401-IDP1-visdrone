# Comparison: improvements (validation)

Reference run: `p1_baseline`. Accuracy values are x100. P, R, mAP50 and mAP50-95 are the Ultralytics metrics. AP by object size and AR@500 use the COCO protocol with at most 500 detections per image (small < 32x32 px, medium up to 96x96 px, large above).

## Accuracy

| Run | What changed | Size (px) | P | R | mAP50 | mAP50-95 | Δ mAP50-95 | AP small | AP medium | AP large | AR@500 |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| p1_baseline | nothing (reference run) | 640 | 52.8 | 40.8 | 40.5 | 23.4 | – | 14.4 | 34.4 | 49.1 | 39.8 |
| p4_multi_scale | multi_scale 0.0 -> 0.25 (training size varies 480-800 px per batch) | 640 | 50.2 | 38.5 | 38.1 | 21.9 | -1.5 | 12.8 | 32.5 | 48.5 | 38.1 |

## Cost

Parameters and GFLOPs are for the fused model at 640 px. Latency is measured with batch size 1 (`evaluate.py --speed`) and is only comparable between runs timed on the same GPU.

| Run | Params (M) | GFLOPs | Weights (MB) | Train time (h) | Train GPU | Post-processing | Inference (ms) | Post-process (ms) | Latency (ms/img) | FPS | Speed GPU |
|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---|
| p1_baseline | 9.47 | 20.78 | 20.31 | 5.62 | Tesla T4 | nms | 16.885 | 2.223 | 19.999 | 50.0 | Tesla T4 |
| p4_multi_scale | 9.47 | 20.78 | 20.31 | 6.14 | Tesla T4 | nms | – | – | – | – | – |
