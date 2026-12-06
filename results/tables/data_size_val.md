# Comparison: data_size (validation)

Reference run: `p1_baseline`. Accuracy values are x100. P, R, mAP50 and mAP50-95 are the Ultralytics metrics. AP by object size and AR@500 use the COCO protocol with at most 500 detections per image (small < 32x32 px, medium up to 96x96 px, large above).

## Accuracy

| Run | What changed | Size (px) | P | R | mAP50 | mAP50-95 | Δ mAP50-95 | AP small | AP medium | AP large | AR@500 |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| p1_baseline | nothing (reference run) | 640 | 52.8 | 40.8 | 40.5 | 23.4 | – | 14.4 | 34.4 | 49.1 | 39.8 |
| p3_data_25 | training images 6,471 -> 1,618 (random, seed 0); epochs, warm-up and mosaic-off window x4 to keep optimizer steps equal | 640 | 47.6 | 34.4 | 33.1 | 18.6 | -4.8 | 11.3 | 27.1 | 37.3 | 33.5 |
| p3_data_50 | training images 6,471 -> 3,236 (random, seed 0); epochs, warm-up and mosaic-off window doubled to keep optimizer steps equal | 640 | 50.2 | 37.5 | 36.6 | 21.0 | -2.4 | 13.1 | 30.5 | 47.7 | 36.7 |

## Cost

Parameters and GFLOPs are for the fused model at 640 px. Latency is measured with batch size 1 (`evaluate.py --speed`) and is only comparable between runs timed on the same GPU.

| Run | Params (M) | GFLOPs | Weights (MB) | Train time (h) | Train GPU | Post-processing | Inference (ms) | Post-process (ms) | Latency (ms/img) | FPS | Speed GPU |
|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---|
| p1_baseline | 9.47 | 20.78 | 20.31 | 5.62 | Tesla T4 | nms | 16.885 | 2.223 | 19.999 | 50.0 | Tesla T4 |
| p3_data_25 | 9.47 | 20.78 | 20.36 | 6.78 | Tesla T4 | nms | – | – | – | – | – |
| p3_data_50 | 9.47 | 20.78 | 20.33 | 5.89 | Tesla T4 | nms | – | – | – | – | – |
