"""Evaluate a trained run on the validation or test-dev split.

Examples
--------
    python src/evaluate.py --exp p1_baseline --split val
    python src/evaluate.py --exp p1_baseline p5_yolo11s --split val --speed
    python src/evaluate.py --exp p3_res_960 --split test --tile 640 --tag tile640

Each call writes, inside the run's folder on Drive:

    eval_<split>[_<tag>]/metrics.json          headline numbers, speed, model size
    eval_<split>[_<tag>]/per_class.csv         precision, recall and AP per class
    eval_<split>[_<tag>]/confusion_matrix.csv  raw counts (rows = predicted, columns = true)
    plus the Ultralytics plots (PR curve, confusion matrix, example predictions)
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import coco_eval
from common import (
    dataset_info,
    environment,
    list_images,
    load_experiment,
    now_iso,
    quiet_progress,
    read_json,
    run_dir,
    write_json,
)


def model_summary(weights: Path) -> dict:
    """Parameter count and GFLOPs at 640 px, for the fused model that inference actually runs.

    Fusing folds BatchNorm into the convolutions and, for YOLO26, drops whichever
    detection branch is not used. These are the figures Ultralytics publishes.
    """
    from ultralytics import YOLO

    model = YOLO(str(weights))
    head = model.model.model[-1]
    has_nms_free_head = getattr(head, "one2one_cv2", None) is not None
    model.fuse()
    layers, parameters, _, gflops = model.info(verbose=True)
    return {
        "layers": int(layers),
        "parameters": int(parameters),
        "gflops_640": round(float(gflops), 2),
        "weights_mb": round(weights.stat().st_size / 1e6, 2),
        "has_nms_free_head": has_nms_free_head,
    }


def evaluate_run(
    exp_name: str,
    split: str = "val",
    weights: str = "best",
    imgsz: int | None = None,
    batch: int | None = None,
    tile: int | None = None,
    tag: str | None = None,
    device: str | None = None,
    speed: bool = False,
    nms_free: bool = False,
    run_name: str | None = None,
    allow_local: bool = False,
) -> dict:
    """Validate one run and save its metrics. Returns the metrics dictionary."""
    from ultralytics import YOLO

    exp = load_experiment(exp_name)
    rdir = run_dir(run_name or exp_name, allow_local)
    weight_file = rdir / "weights" / f"{weights}.pt"
    if not weight_file.is_file():
        raise SystemExit(f"{weight_file} not found. Train '{exp_name}' first.")

    info = dataset_info(exp.dataset)
    if not info.get(split):
        raise SystemExit(f"Dataset '{exp.dataset}' has no '{split}' split.")

    imgsz = imgsz or exp.train["imgsz"]
    batch = batch or exp.eval.get("batch", 16)
    name = f"eval_{split}" + (f"_{tag}" if tag else "")
    shared = dict(
        data=str(info["yaml_file"]),
        split=split,
        imgsz=imgsz,
        conf=exp.eval["conf"],
        max_det=exp.eval["max_det"],
        project=str(rdir),
        exist_ok=True,
    )
    if tile:
        shared["tile"] = tile
    if nms_free:
        shared["nms"] = False  # use YOLO26's one-to-one head instead of NMS
    if device is not None:
        shared["device"] = device

    model = YOLO(str(weight_file))
    metrics = model.val(**shared, batch=batch, name=name, save_json=True, plots=True)
    out_dir = Path(metrics.save_dir)

    box = metrics.box
    names = {int(k): v for k, v in metrics.names.items()}
    images = list_images(info[split])

    result = {
        "experiment": exp_name,
        "run_name": run_name or exp_name,
        "title": exp.title,
        "split": "test-dev" if split == "test" else split,
        "weights": f"{weights}.pt",
        "imgsz": imgsz,
        "batch": batch,
        "conf": exp.eval["conf"],
        "max_det": exp.eval["max_det"],
        "tile": tile or False,
        "postprocess": "nms-free (one-to-one head)" if nms_free else "nms",
        "images": len(images),
        "ultralytics": {
            "precision": float(box.mp),
            "recall": float(box.mr),
            "mAP50": float(box.map50),
            "mAP50_95": float(box.map),
        },
        "speed_ms_per_image": {k: round(float(v), 3) for k, v in metrics.speed.items()},
        "model": model_summary(weight_file),
        "environment": environment(),
        "evaluated": now_iso(),
    }

    # Size-stratified AP and AR at the VisDrone detection limit.
    pred_json = out_dir / "predictions.json"
    try:
        result["coco"] = coco_eval.evaluate_predictions(pred_json, images, names)
    except Exception as err:  # keep the Ultralytics numbers even if this step fails
        print(f"WARNING: COCO-style evaluation failed: {err}")
        result["coco"] = None

    # Per-class table.
    with open(out_dir / "per_class.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["class", "instances", "precision", "recall", "mAP50", "mAP50_95", "coco_AP", "coco_AP_small"]
        )
        instances = getattr(metrics, "nt_per_class", None)
        coco_cls = (result["coco"] or {}).get("per_class", {})
        for i, c in enumerate(box.ap_class_index):
            c = int(c)
            writer.writerow(
                [
                    names[c],
                    int(instances[c]) if instances is not None else "",
                    round(float(box.p[i]), 4),
                    round(float(box.r[i]), 4),
                    round(float(box.ap50[i]), 4),
                    round(float(box.ap[i]), 4),
                    round(coco_cls.get(names[c], {}).get("AP", float("nan")), 4),
                    round(coco_cls.get(names[c], {}).get("AP_small", float("nan")), 4),
                ]
            )

    # Confusion matrix as numbers, so it can be re-plotted and compared across models.
    matrix = metrics.confusion_matrix.matrix
    labels = [names[i] for i in range(len(names))] + ["background"]
    with open(out_dir / "confusion_matrix.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["predicted \\ true", *labels])
        for label, row in zip(labels, matrix):
            writer.writerow([label, *[int(v) for v in row]])

    # Optional latency test: one image at a time, which is how a deployed detector runs.
    if speed:
        timing = model.val(**shared, batch=1, name=f"{name}_speed", save_json=False, plots=False)
        per_image = {k: round(float(v), 3) for k, v in timing.speed.items()}
        total = sum(per_image[k] for k in ("preprocess", "inference", "postprocess"))
        result["speed_batch1"] = {
            **per_image,
            "total_ms": round(total, 3),
            "fps": round(1000 / total, 1) if total else None,
            "gpu": result["environment"]["gpu"],
        }
    else:  # keep an earlier latency test when metrics are refreshed without --speed
        previous = read_json(out_dir / "metrics.json", {})
        if previous.get("speed_batch1"):
            result["speed_batch1"] = previous["speed_batch1"]

    write_json(out_dir / "metrics.json", result)

    u, c = result["ultralytics"], result["coco"] or {}
    print(
        f"\n[{exp_name} | {result['split']}] P {u['precision']:.3f}  R {u['recall']:.3f}  "
        f"mAP50 {u['mAP50']:.3f}  mAP50-95 {u['mAP50_95']:.3f}"
    )
    if c:
        print(
            f"   COCO-style, max {c['max_dets']} detections: AP {c['AP']:.3f}  AP50 {c['AP50']:.3f}  "
            f"AP_small {c['AP_small']:.3f}  AP_medium {c['AP_medium']:.3f}  AP_large {c['AP_large']:.3f}  "
            f"AR500 {c['AR500']:.3f}"
        )
    print(f"   saved to {out_dir}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exp", nargs="+", required=True, help="experiment name(s) from configs/experiments/")
    parser.add_argument("--split", default="val", choices=["val", "test"], help="'test' is VisDrone test-dev")
    parser.add_argument("--weights", default="best", choices=["best", "last"])
    parser.add_argument("--imgsz", type=int, help="evaluate at a different size than the run was trained at")
    parser.add_argument("--batch", type=int)
    parser.add_argument("--tile", type=int, help="tiled inference with this tile size in source pixels")
    parser.add_argument("--tag", help="suffix for the output folder, e.g. 'tile640'")
    parser.add_argument("--device")
    parser.add_argument("--speed", action="store_true", help="also time inference with batch size 1")
    parser.add_argument(
        "--nms-free", action="store_true", help="YOLO26 only: use the one-to-one head with no NMS (tag defaults to 'nmsfree')"
    )
    parser.add_argument("--allow-local", action="store_true", help="allow storage outside Google Drive on Colab")
    parser.add_argument("--full-progress", action="store_true", help="show every progress-bar update")
    args = parser.parse_args()
    quiet_progress(False if args.full_progress else None)

    if args.nms_free and not args.tag:
        args.tag = "nmsfree"
    if (args.imgsz or args.tile) and not args.tag:
        parser.error("--imgsz and --tile need --tag so the default evaluation is not overwritten")
    for name in args.exp:
        evaluate_run(
            name, args.split, args.weights, args.imgsz, args.batch, args.tile, args.tag, args.device,
            speed=args.speed, nms_free=args.nms_free, allow_local=args.allow_local,
        )  # fmt: skip


if __name__ == "__main__":
    main()
