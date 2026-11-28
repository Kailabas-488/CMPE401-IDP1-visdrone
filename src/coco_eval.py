"""COCO-style evaluation with the VisDrone detection limit (500 per image).

Ultralytics reports precision, recall, mAP50 and mAP50-95. Two things it does
not give for a custom dataset are needed here:

* AP split by object size (small / medium / large), which is the point of a
  small-object dataset like VisDrone;
* AP and AR with at most 500 detections per image, as in the VisDrone-DET
  protocol. The standard COCO summary stops at 100, which cuts off dense scenes.

This module builds COCO ground truth from the YOLO label files, loads the
predictions.json that `model.val(save_json=True)` writes, and summarises the
COCOeval result at the chosen detection limits.

Note: this is the COCO protocol applied to VisDrone labels. It is not the
official VisDrone MATLAB toolkit, which also masks detections that fall inside
"ignored regions". Numbers are comparable across the runs in this repo, not
with the public VisDrone leaderboard.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from common import label_path

MAX_DETS = (1, 10, 100, 500)
AREA_LABELS = ("all", "small", "medium", "large")  # COCO: <32^2, 32^2-96^2, >96^2 px


def build_ground_truth(images: list[Path], names: dict[int, str]) -> dict:
    """COCO-format ground truth from YOLO label files (class cx cy w h, normalised)."""
    coco = {
        "images": [],
        "annotations": [],
        "categories": [{"id": int(k) + 1, "name": v} for k, v in sorted(names.items())],
    }
    ann_id = 1
    for image_id, image in enumerate(images, start=1):
        with Image.open(image) as im:
            width, height = im.size
        coco["images"].append({"id": image_id, "file_name": image.name, "width": width, "height": height})
        labels = label_path(image)
        if not labels.is_file():
            continue
        for line in labels.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            cls, cx, cy, w, h = int(float(parts[0])), *map(float, parts[1:5])
            bw, bh = w * width, h * height
            coco["annotations"].append(
                {
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": cls + 1,
                    "bbox": [cx * width - bw / 2, cy * height - bh / 2, bw, bh],
                    "area": bw * bh,
                    "iscrowd": 0,
                }
            )
            ann_id += 1
    return coco


def load_predictions(pred_json: Path, ground_truth: dict) -> list[dict]:
    """Ultralytics predictions.json with image ids remapped to the ground-truth ids."""
    ids = {im["file_name"]: im["id"] for im in ground_truth["images"]}
    stems = {Path(name).stem: image_id for name, image_id in ids.items()}
    preds = []
    for p in json.loads(Path(pred_json).read_text(encoding="utf-8")):
        image_id = ids.get(p.get("file_name")) or stems.get(str(p["image_id"]))
        if image_id is None:
            continue
        preds.append(
            {"image_id": image_id, "category_id": int(p["category_id"]), "bbox": p["bbox"], "score": p["score"]}
        )
    return preds


def _mean(values: np.ndarray) -> float:
    values = values[values > -1]
    return float(values.mean()) if values.size else float("nan")


def evaluate_predictions(pred_json: Path, images: list[Path], names: dict[int, str]) -> dict:
    """Run COCOeval and return AP/AR overall, by size and by class."""
    try:
        from faster_coco_eval import COCO
        from faster_coco_eval import COCOeval_faster as COCOeval
    except ImportError:  # same API, slower
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval

    ground_truth = build_ground_truth(images, names)
    predictions = load_predictions(pred_json, ground_truth)
    if not predictions:
        raise RuntimeError(f"No predictions in {pred_json} match the evaluated images.")

    gt = COCO()
    gt.dataset = ground_truth
    gt.createIndex()
    dt = gt.loadRes(predictions)

    ev = COCOeval(gt, dt, "bbox")
    ev.params.maxDets = list(MAX_DETS)
    ev.evaluate()
    ev.accumulate()

    precision = ev.eval["precision"]  # [IoU thresholds, recall points, classes, areas, max dets]
    recall = ev.eval["recall"]  # [IoU thresholds, classes, areas, max dets]
    iou_thrs = np.asarray(ev.params.iouThrs)
    top = len(MAX_DETS) - 1  # index of the largest detection limit
    iou50 = int(np.argmin(np.abs(iou_thrs - 0.50)))
    iou75 = int(np.argmin(np.abs(iou_thrs - 0.75)))

    result = {
        "max_dets": MAX_DETS[top],
        "AP": _mean(precision[:, :, :, 0, top]),
        "AP50": _mean(precision[iou50, :, :, 0, top]),
        "AP75": _mean(precision[iou75, :, :, 0, top]),
    }
    for a, label in enumerate(AREA_LABELS[1:], start=1):
        result[f"AP_{label}"] = _mean(precision[:, :, :, a, top])
    for m, limit in enumerate(MAX_DETS):
        result[f"AR{limit}"] = _mean(recall[:, :, 0, m])
    for a, label in enumerate(AREA_LABELS[1:], start=1):
        result[f"AR_{label}"] = _mean(recall[:, :, a, top])

    result["per_class"] = {
        names[int(cat_id) - 1]: {
            "AP": _mean(precision[:, :, k, 0, top]),
            "AP50": _mean(precision[iou50, :, k, 0, top]),
            "AP_small": _mean(precision[:, :, k, 1, top]),
        }
        for k, cat_id in enumerate(ev.params.catIds)
    }

    areas = np.array([a["area"] for a in ground_truth["annotations"]])
    result["instances"] = {
        "total": int(areas.size),
        "small": int((areas < 32**2).sum()),
        "medium": int(((areas >= 32**2) & (areas < 96**2)).sum()),
        "large": int((areas >= 96**2).sum()),
    }
    return result
