"""Write predictions for the VisDrone test-challenge set in the official submission format.

    python src/predict_challenge.py --exp p3_res_960 --download
    python src/predict_challenge.py --exp p3_res_960 --source /path/to/images --tile 640

The test-challenge annotations are not public, so this split cannot be scored
locally. The script produces one text file per image, zipped, ready to hand to
whoever holds the ground truth (the course instructor or the VisDrone server).

Each line is:  left,top,width,height,score,category,-1,-1
with category 1-10 in VisDrone order (1 = pedestrian ... 10 = motor).
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from common import IMAGE_SUFFIXES, environment, load_experiment, now_iso, quiet_progress, run_dir, write_json

CHALLENGE_ZIP = "VisDrone2019-DET-test-challenge.zip"


def download_challenge_images() -> Path:
    """Fetch the 1,580 test-challenge images next to the other VisDrone splits."""
    from ultralytics.utils import ASSETS_URL, SETTINGS
    from ultralytics.utils.downloads import download

    root = Path(SETTINGS["datasets_dir"]) / "VisDrone"
    images = root / "VisDrone2019-DET-test-challenge" / "images"
    if not images.is_dir():
        download(f"{ASSETS_URL}/{CHALLENGE_ZIP}", dir=root, unzip=True, delete=True)
    return images


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exp", required=True, help="trained experiment to predict with")
    parser.add_argument("--source", help="folder of test-challenge images")
    parser.add_argument("--download", action="store_true", help="download the test-challenge images first")
    parser.add_argument("--weights", default="best", choices=["best", "last"])
    parser.add_argument("--imgsz", type=int, help="defaults to the training size")
    parser.add_argument("--tile", type=int, help="tiled inference with this tile size in source pixels")
    parser.add_argument("--nms-free", action="store_true", help="YOLO26 only: one-to-one head, no NMS")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device")
    parser.add_argument("--allow-local", action="store_true", help="allow storage outside Google Drive on Colab")
    parser.add_argument("--full-progress", action="store_true", help="show every progress-bar update")
    args = parser.parse_args()
    quiet_progress(False if args.full_progress else None)
    if bool(args.source) == args.download:
        parser.error("give exactly one of --source or --download")

    from ultralytics import YOLO

    exp = load_experiment(args.exp)
    rdir = run_dir(args.exp, args.allow_local)
    weights = rdir / "weights" / f"{args.weights}.pt"
    if not weights.is_file():
        raise SystemExit(f"{weights} not found. Train '{args.exp}' first.")
    source = download_challenge_images() if args.download else Path(args.source)
    images = sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        raise SystemExit(f"No images in {source}")

    out_dir = rdir / "challenge_submission"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    settings = dict(
        imgsz=args.imgsz or exp.train["imgsz"],
        conf=exp.eval["conf"],
        max_det=exp.eval["max_det"],
        batch=args.batch,
        stream=True,
        verbose=False,
    )
    if args.tile:
        settings["tile"] = args.tile
    if args.nms_free:
        settings["nms"] = False
    if args.device is not None:
        settings["device"] = args.device

    model = YOLO(str(weights))
    detections = 0
    for result in model.predict(source=str(source), **settings):
        boxes = result.boxes
        lines = []
        for (x1, y1, x2, y2), score, cls in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist()):
            lines.append(f"{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},{score:.4f},{int(cls) + 1},-1,-1")
        (out_dir / f"{Path(result.path).stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        detections += len(lines)

    written = len(list(out_dir.glob("*.txt")))
    archive = shutil.make_archive(str(rdir / "challenge_submission"), "zip", root_dir=out_dir)
    settings.pop("stream"), settings.pop("verbose")
    write_json(
        rdir / "challenge_submission_info.json",
        {
            "experiment": args.exp,
            "weights": weights.name,
            "images": written,
            "detections": detections,
            "settings": settings,
            "environment": environment(),
            "created": now_iso(),
        },
    )
    print(f"{written} prediction files ({detections} boxes) for {len(images)} images\nZip: {archive}")
    if written != len(images):
        print("WARNING: the number of prediction files does not match the number of images.")


if __name__ == "__main__":
    main()
