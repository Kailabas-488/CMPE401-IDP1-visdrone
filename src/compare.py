"""Comparison tables and a bar chart across runs (Parts III, IV and V).

Examples
--------
    python src/compare.py --group capacity                 # baseline + every run in that group
    python src/compare.py --group versions --split test --variants nmsfree
    python src/compare.py --runs p1_baseline p4_multi_scale --name cycle1

Writes to results/tables/ and results/figures/:

    <name>_<split>.md / .csv         accuracy table and cost table, first run = reference
    <name>_<split>_per_class.md      mAP50-95 per class for every run
    compare_<name>_<split>_bars.png  mAP50-95 and AP by object size

All AP, AR, precision and recall values are shown x100, as is usual for detection.
"""

from __future__ import annotations

import argparse

import pandas as pd

from analysis import (
    FIGURE_DIR,
    INK,
    SERIES,
    TABLE_DIR,
    load_meta,
    load_metrics,
    locate_run,
    new_figure,
    save_figure,
    style_axes,
    training_hours,
)
from common import list_experiments, load_experiment

SPLIT_NAMES = {"val": "validation", "test": "test-dev"}


def group_runs(group: str) -> list[str]:
    """Reference run first, then every experiment in the group."""
    members = [n for n in list_experiments() if load_experiment(n).group == group]
    if not members:
        raise SystemExit(f"No experiments with group '{group}'.")
    references = [load_experiment(n).compare_to for n in members]
    reference = next((r for r in references if r and r not in members), None)
    return ([reference] if reference else []) + members


def pct(value) -> float | None:
    return None if value is None or pd.isna(value) else round(100 * float(value), 1)


def find_run(name: str, source: str | None):
    """Run folder, or None if the run has not been trained or exported yet."""
    try:
        return locate_run(name, source)
    except SystemExit:
        return None


def collect(name: str, split: str, source: str | None, tag: str | None = None) -> dict | None:
    run = find_run(name, source)
    if run is None:
        return None
    metrics = load_metrics(run, split, tag)
    if metrics is None:
        return None
    meta = load_meta(run).get("experiment", {})
    hours, gpu = training_hours(run)
    u, c, m = metrics["ultralytics"], metrics.get("coco") or {}, metrics["model"]
    fast = metrics.get("speed_batch1") or {}
    return {
        "Run": name + (f" [{tag}]" if tag else ""),
        "What changed": meta.get("changed", "") if not tag else (
            f"tiled inference, {metrics['tile']} px tiles" if metrics.get("tile") else metrics.get("postprocess", tag)
        ),
        "Size (px)": metrics["imgsz"],
        "P": pct(u["precision"]),
        "R": pct(u["recall"]),
        "mAP50": pct(u["mAP50"]),
        "mAP50-95": pct(u["mAP50_95"]),
        "AP small": pct(c.get("AP_small")),
        "AP medium": pct(c.get("AP_medium")),
        "AP large": pct(c.get("AP_large")),
        "AR@500": pct(c.get("AR500")),
        "Params (M)": round(m["parameters"] / 1e6, 2),
        "GFLOPs": m["gflops_640"],
        "Weights (MB)": m["weights_mb"],
        "Train time (h)": None if hours is None else round(hours, 2),
        "Train GPU": gpu,
        "Post-processing": metrics.get("postprocess", "nms"),
        "Inference (ms)": fast.get("inference"),
        "Post-process (ms)": fast.get("postprocess"),
        "Latency (ms/img)": fast.get("total_ms"),
        "FPS": fast.get("fps"),
        "Speed GPU": fast.get("gpu", ""),
    }


def to_markdown(df: pd.DataFrame) -> str:
    def cell(v) -> str:
        missing = v is None or v == "" or (isinstance(v, float) and pd.isna(v))
        return "–" if missing else str(v)

    head = "| " + " | ".join(df.columns) + " |"
    rule = "|" + "|".join("---:" if pd.api.types.is_numeric_dtype(df[c]) else "---" for c in df.columns) + "|"
    rows = ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, rule, *rows])


def bar_chart(df: pd.DataFrame, name: str, split: str) -> None:
    metrics = [m for m in ("mAP50-95", "AP small", "AP medium", "AP large") if df[m].notna().any()]
    fig, axes = new_figure(1, len(metrics), 3.4 * len(metrics) + 1.5, 0.5 * len(df) + 1.6)
    labels = df["Run"].tolist()[::-1]
    for i, (ax, metric) in enumerate(zip(axes.flat, metrics)):
        values = df[metric].tolist()[::-1]
        ax.barh(labels, values, height=0.5, color=SERIES[0])
        style_axes(ax, metric)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(v for v in values if v is not None) * 1.22)
        for y, v in enumerate(values):
            if v is not None:
                ax.annotate(f"{v:.1f}", (v, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
        if i:
            ax.set_yticklabels([])
        else:
            ax.tick_params(axis="y", labelsize=9, colors=INK)
    fig.suptitle(
        f"{name}: accuracy on {SPLIT_NAMES[split]} (x100, higher is better)",
        x=0.01, ha="left", fontsize=12, color=INK, fontweight="bold",
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save_figure(fig, FIGURE_DIR / f"compare_{name}_{split}_bars.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", help="runs to compare; the first is the reference")
    parser.add_argument("--group", help="compare every experiment whose config has this group")
    parser.add_argument("--name", help="file-name stem (defaults to the group name)")
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--variants", nargs="+", default=[], help="extra evaluation tags to list, e.g. nmsfree tile640")
    parser.add_argument("--source", help="folder holding the runs (default: results/, then Drive)")
    args = parser.parse_args()
    if bool(args.runs) == bool(args.group):
        parser.error("give exactly one of --runs or --group")
    names = args.runs or group_runs(args.group)
    out_name = args.name or args.group or "_vs_".join(names)

    rows, missing = [], []
    for name in names:
        row = collect(name, args.split, args.source)
        if row is None:
            missing.append(name)
            continue
        rows.append(row)
        for tag in args.variants:
            variant = collect(name, args.split, args.source, tag)
            if variant:
                rows.append(variant)
    if missing:
        print(f"Skipped (not trained, or no eval_{args.split}/metrics.json yet): {', '.join(missing)}")
    if not rows:
        raise SystemExit("Nothing to compare yet.")
    df = pd.DataFrame(rows)
    reference = df["mAP50-95"].iloc[0]
    df.insert(df.columns.get_loc("mAP50-95") + 1, "Δ mAP50-95", [None] + [round(v - reference, 1) for v in df["mAP50-95"][1:]])

    accuracy = df[["Run", "What changed", "Size (px)", "P", "R", "mAP50", "mAP50-95", "Δ mAP50-95", "AP small", "AP medium", "AP large", "AR@500"]]
    cost = df[["Run", "Params (M)", "GFLOPs", "Weights (MB)", "Train time (h)", "Train GPU", "Post-processing", "Inference (ms)", "Post-process (ms)", "Latency (ms/img)", "FPS", "Speed GPU"]]
    delta = accuracy["Δ mAP50-95"].map(lambda v: None if v is None or pd.isna(v) else f"{v:+.1f}")
    accuracy = accuracy.assign(**{"Δ mAP50-95": delta})

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    text = [
        f"# Comparison: {out_name} ({SPLIT_NAMES[args.split]})",
        "",
        f"Reference run: `{df['Run'].iloc[0]}`. Accuracy values are x100. P, R, mAP50 and mAP50-95 are the "
        "Ultralytics metrics. AP by object size and AR@500 use the COCO protocol with at most 500 detections "
        "per image (small < 32x32 px, medium up to 96x96 px, large above).",
        "",
        "## Accuracy",
        "",
        to_markdown(accuracy),
        "",
        "## Cost",
        "",
        "Parameters and GFLOPs are for the fused model at 640 px. Latency is measured with batch size 1 "
        "(`evaluate.py --speed`) and is only comparable between runs timed on the same GPU.",
        "",
        to_markdown(cost),
        "",
    ]
    out = TABLE_DIR / f"{out_name}_{args.split}.md"
    out.write_text("\n".join(text), encoding="utf-8")
    df.to_csv(TABLE_DIR / f"{out_name}_{args.split}.csv", index=False)
    print(f"saved results/tables/{out.name} and .csv")

    # per-class mAP50-95
    per_class = {}
    for name in names:
        run = find_run(name, args.source)
        path = run / f"eval_{args.split}" / "per_class.csv" if run else None
        if path and path.is_file():
            table = pd.read_csv(path)
            per_class[name] = (table.set_index("class")["mAP50_95"] * 100).round(1)
    if per_class:
        classes = pd.DataFrame(per_class)
        classes.insert(0, "Class", classes.index)
        out = TABLE_DIR / f"{out_name}_{args.split}_per_class.md"
        out.write_text(
            f"# mAP50-95 per class: {out_name} ({SPLIT_NAMES[args.split]}, x100)\n\n{to_markdown(classes)}\n",
            encoding="utf-8",
        )
        print(f"saved results/tables/{out.name}")

    bar_chart(df, out_name, args.split)  # same rows as the table, including --variants


if __name__ == "__main__":
    main()
