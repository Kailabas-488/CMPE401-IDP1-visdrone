# Comparison: capacity (validation)

Reference run: `p1_baseline`. Accuracy values are x100. P, R, mAP50 and mAP50-95 are the Ultralytics metrics. AP by object size and AR@500 use the COCO protocol with at most 500 detections per image (small < 32x32 px, medium up to 96x96 px, large above).

## Accuracy

| Run | What changed | Size (px) | P | R | mAP50 | mAP50-95 | Δ mAP50-95 | AP small | AP medium | AP large | AR@500 |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| p1_baseline | nothing (reference run) | 640 | 52.8 | 40.8 | 40.5 | 23.4 | – | 14.4 | 34.4 | 49.1 | 39.8 |
| p3_size_m | model size s -> m (9.5M -> 20.4M parameters) | 640 | 58.7 | 45.5 | 46.2 | 27.3 | +3.9 | 18.5 | 38.8 | 56.0 | 43.7 |
| p3_size_n | model size s -> n (9.5M -> 2.4M parameters) | 640 | 45.5 | 35.1 | 33.4 | 18.4 | -5.0 | 10.3 | 27.8 | 44.0 | 34.1 |

## Cost

Parameters and GFLOPs are for the fused model at 640 px. Latency is measured with batch size 1 (`evaluate.py --speed`) and is only comparable between runs timed on the same GPU.

| Run | Params (M) | GFLOPs | Weights (MB) | Train time (h) | Train GPU | Post-processing | Inference (ms) | Post-process (ms) | Latency (ms/img) | FPS | Speed GPU |
|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---|
| p1_baseline | 9.47 | 20.78 | 20.31 | 5.62 | Tesla T4 | nms | 16.885 | 2.223 | 19.999 | 50.0 | Tesla T4 |
| p3_size_m | 20.36 | 68.12 | 44.04 | 7.58 | Tesla T4 | nms | – | – | – | – | – |
| p3_size_n | 2.39 | 5.39 | 5.46 | 5.62 | Tesla T4 | nms | – | – | – | – | – |
