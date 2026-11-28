"""Check the converted labels, then describe the dataset.

    python src/dataset_stats.py

First it checks every YOLO label line: a class id from 0 to 9, a centre inside
the image, and a width and height that are not negative and fit the image.
Problems are listed and the script exits with an error, so a broken conversion
is caught before any GPU time is spent. A box with zero width or height is only
a warning: VisDrone's own train annotations contain one, Ultralytics drops such
boxes during augmentation, and they are left out of the statistics. Then it writes results/tables/dataset_stats.md. The numbers back up the two properties
of VisDrone that drive this project's design: most objects are small, and the
classes are heavily imbalanced.

Object size uses the COCO convention on the original image: small is under
32x32 px, medium is up to 96x96 px, large is anything bigger.
"""

from __future__ import annotations

import argparse

from PIL import Image

from analysis import TABLE_DIR
from common import dataset_info, label_path, list_images, load_yaml, CONFIG_DIR

SPLIT_LABELS = {"train": "train", "val": "val", "test": "test-dev"}


def check_line(parts: list[str], n_classes: int) -> str | None:
    """Reason a YOLO label line is invalid, or None if it is fine."""
    if len(parts) != 5:
        return f"expected 5 values, got {len(parts)}"
    try:
        cls, cx, cy, w, h = float(parts[0]), *map(float, parts[1:])
    except ValueError:
        return "non-numeric value"
    if cls != int(cls) or not 0 <= cls < n_classes:
        return f"class id {parts[0]} outside 0-{n_classes - 1}"
    if not (0 <= cx <= 1 and 0 <= cy <= 1):
        return "box centre outside the image"
    if w < 0 or h < 0 or w > 1 or h > 1:
        return "negative or oversized width/height"
    return None


def is_zero_size(parts: list[str]) -> bool:
    """True for a valid label line whose box has no area."""
    return float(parts[3]) == 0 or float(parts[4]) == 0


def split_stats(images, n_classes: int) -> dict:
    per_class = [0] * n_classes
    sizes = {"small": 0, "medium": 0, "large": 0}
    counts, problems, zero_size = [], [], []
    missing = 0
    for image in images:
        labels = label_path(image)
        if not labels.is_file():
            missing += 1
            counts.append(0)
            continue
        lines = [line for line in labels.read_text(encoding="utf-8").splitlines() if line.strip()]
        counts.append(len(lines))
        if not lines:
            continue
        with Image.open(image) as im:
            width, height = im.size
        for n, line in enumerate(lines, start=1):
            parts = line.split()
            reason = check_line(parts, n_classes)
            if reason:
                problems.append(f"{labels.name}:{n}: {reason}")
                continue
            if is_zero_size(parts):
                zero_size.append(f"{labels.name}:{n}")
                counts[-1] -= 1
                continue
            cls, w, h = int(float(parts[0])), float(parts[3]) * width, float(parts[4]) * height
            per_class[cls] += 1
            area = w * h
            sizes["small" if area < 32**2 else "medium" if area < 96**2 else "large"] += 1
    total = sum(per_class)
    return {
        "problems": problems,
        "zero_size": zero_size,
        "missing_label_files": missing,
        "images": len(images),
        "instances": total,
        "mean_per_image": total / max(len(images), 1),
        "max_per_image": max(counts, default=0),
        "over_300": sum(c > 300 for c in counts),
        "empty": sum(c == 0 for c in counts),
        "sizes": sizes,
        "per_class": per_class,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default=load_yaml(CONFIG_DIR / "base.yaml")["dataset"])
    args = parser.parse_args()

    info = dataset_info(args.dataset)
    names = [info["names"][i] for i in range(len(info["names"]))]
    stats = {s: split_stats(list_images(info[s]), len(names)) for s in SPLIT_LABELS if info.get(s)}
    cols = list(stats)

    # Label check first: stop before writing statistics from broken labels.
    print("Label check")
    failed = False
    for split, st in stats.items():
        bad = st["problems"]
        print(f"  {SPLIT_LABELS[split]:<9} {st['images']:>5} images, {st['instances']:>7,} boxes, "
              f"{len(bad)} invalid lines, {st['missing_label_files']} images without a label file")
        for problem in bad[:10]:
            print(f"      {problem}")
        for where in st["zero_size"][:10]:
            print(f"      warning: zero-size box ignored: {where}")
        failed |= bool(bad)
    if failed:
        raise SystemExit("Invalid label lines found. Fix the conversion before training.")
    ignored = sum(len(st["zero_size"]) for st in stats.values())
    print(f"  All labels valid ({ignored} zero-size boxes ignored).\n" if ignored else "  All labels valid.\n")

    def row(label, fn) -> str:
        return f"| {label} | " + " | ".join(fn(stats[s]) for s in cols) + " |"

    share = lambda st, key: f"{st['sizes'][key]:,} ({100 * st['sizes'][key] / max(st['instances'], 1):.1f}%)"  # noqa: E731
    head = "| | " + " | ".join(SPLIT_LABELS[s] for s in cols) + " |"
    rule = "|---|" + "---:|" * len(cols)
    lines = [
        f"# Dataset statistics: {args.dataset}",
        "",
        "## Overview",
        "",
        head,
        rule,
        row("Images", lambda st: f"{st['images']:,}"),
        row("Labelled objects", lambda st: f"{st['instances']:,}"),
        row("Objects per image (mean)", lambda st: f"{st['mean_per_image']:.1f}"),
        row("Objects per image (max)", lambda st: f"{st['max_per_image']:,}"),
        row("Images with more than 300 objects", lambda st: f"{st['over_300']:,}"),
        row("Images without objects", lambda st: f"{st['empty']:,}"),
        row("Small objects (< 32x32 px)", lambda st: share(st, "small")),
        row("Medium objects", lambda st: share(st, "medium")),
        row("Large objects (> 96x96 px)", lambda st: share(st, "large")),
        "",
        "## Objects per class",
        "",
        head.replace("| |", "| Class |", 1),
        rule,
    ]
    for i, name in enumerate(names):
        lines.append(
            row(name, lambda st, i=i: f"{st['per_class'][i]:,} ({100 * st['per_class'][i] / max(st['instances'], 1):.1f}%)")
        )
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    out = TABLE_DIR / "dataset_stats.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nsaved results/tables/{out.name}")


if __name__ == "__main__":
    main()
