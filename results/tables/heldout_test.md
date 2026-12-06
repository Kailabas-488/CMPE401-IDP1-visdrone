# Comparison: heldout (test-dev)

Reference run: `p1_baseline`. Accuracy values are x100. P, R, mAP50 and mAP50-95 are the Ultralytics metrics. AP by object size and AR@500 use the COCO protocol with at most 500 detections per image (small < 32x32 px, medium up to 96x96 px, large above).

## Accuracy

| Run | What changed | Size (px) | P | R | mAP50 | mAP50-95 | Δ mAP50-95 | AP small | AP medium | AP large | AR@500 |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| p1_baseline | nothing (reference run) | 640 | 46.1 | 36.5 | 33.2 | 18.7 | – | 9.8 | 28.4 | 37.7 | 36.4 |
| p5_yolo11s | model family YOLO26s -> YOLO11s | 640 | 45.1 | 35.0 | 32.0 | 18.1 | -0.6 | 9.0 | 27.7 | 46.8 | 35.5 |
| p3_res_960 | imgsz 640 -> 960 | 960 | 53.1 | 42.9 | 41.2 | 23.8 | +5.1 | 13.9 | 35.1 | 47.6 | 42.8 |
| p3_res_960 [tile640] | tiled inference, 640 px tiles | 960 | 52.9 | 46.4 | 43.8 | 25.4 | +6.7 | 17.4 | 34.6 | 32.6 | 46.3 |

## Cost

Parameters and GFLOPs are for the fused model at 640 px. Latency is measured with batch size 1 (`evaluate.py --speed`) and is only comparable between runs timed on the same GPU.

| Run | Params (M) | GFLOPs | Weights (MB) | Train time (h) | Train GPU | Post-processing | Inference (ms) | Post-process (ms) | Latency (ms/img) | FPS | Speed GPU |
|---|---:|---:|---:|---:|---|---|---|---|---|---|---|
| p1_baseline | 9.47 | 20.78 | 20.31 | 5.62 | Tesla T4 | nms | – | – | – | – | – |
| p5_yolo11s | 9.42 | 21.44 | 19.17 | 5.0 | Tesla T4 | nms | – | – | – | – | – |
| p3_res_960 | 9.47 | 20.78 | 20.35 | 9.4 | Tesla T4 | nms | – | – | – | – | – |
| p3_res_960 [tile640] | 9.47 | 20.78 | 20.35 | 9.4 | Tesla T4 | nms | – | – | – | – | – |
