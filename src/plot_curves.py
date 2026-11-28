"""Training curves for Parts I and II, and overlays for comparing runs.

Examples
--------
    python src/plot_curves.py --exp p1_baseline
    python src/plot_curves.py --compare p1_baseline p3_data_50 p3_data_25 --x progress --name data_size

One run (--exp) produces, in results/figures/ and results/tables/:

    <exp>_loss.png          training vs validation loss, one panel per loss term plus their sum
    <exp>_metrics.png       precision, recall, mAP50 and mAP50-95 per epoch
    <exp>_fit_summary.md    numbers that support the over/underfitting discussion

Several runs (--compare) produce one figure with training loss, validation loss
and mAP50-95 overlaid. Use `--x progress` when the runs have different epoch
counts (the data-size experiments), so the x-axis is the share of training done.

How to read the loss curves
---------------------------
* Training loss is measured on augmented images (mosaic, scaling, colour
  jitter). Validation loss is measured on clean images. Training loss can
  therefore sit ABOVE validation loss without anything being wrong.
* Mosaic is switched off for the last `close_mosaic` epochs. Training loss
  usually drops at that point because the images get easier. The dashed marker
  shows where it happens.
* For YOLO26 the logged loss terms come from the one-to-one (NMS-free) branch.
  For YOLO11 and YOLOv8 they come from the single one-to-many head, and the
  third term is DFL instead of L1. Compare loss SHAPES across model families,
  not loss VALUES.
"""

from __future__ import annotations

import argparse

import numpy as np
import yaml

from analysis import (
    FIGURE_DIR,
    INK,
    INK_SECONDARY,
    SERIES,
    TABLE_DIR,
    load_history,
    locate_run,
    loss_components,
    new_figure,
    save_figure,
    style_axes,
)

TERM_NAMES = {"box": "Box loss", "cls": "Classification loss", "l1": "L1 box-distance loss", "dfl": "DFL loss"}


def run_args(run) -> dict:
    path = run / "args.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8")) if path.is_file() else {}


def label_line_ends(ax, x_end: float, values: list[float], fmt: str = "{:.3f}") -> None:
    """Value labels at the right-hand end of each line, skipped when they would overlap."""
    low, high = ax.get_ylim()
    ordered = sorted(values)
    if any(b - a < 0.06 * (high - low) for a, b in zip(ordered, ordered[1:])):
        return
    for value in values:
        ax.annotate(
            fmt.format(value), (x_end, value), xytext=(5, 0), textcoords="offset points",
            va="center", fontsize=8.5, color=INK,
        )  # fmt: skip


def mark_epoch(ax, epoch: float, text: str, dashed: bool = False) -> None:
    ax.axvline(epoch, color=INK_SECONDARY, linewidth=1, linestyle=(0, (4, 3)) if dashed else "-", alpha=0.7)
    ax.annotate(
        text, (epoch, 1.0), xycoords=("data", "axes fraction"), xytext=(-4, -4), textcoords="offset points",
        ha="right", va="top", fontsize=8, color=INK_SECONDARY, rotation=90,
    )  # fmt: skip


def plot_single(name: str, source: str | None) -> dict:
    run = locate_run(name, source)
    df = load_history(run)
    args = run_args(run)
    epochs = df["epoch"].to_numpy()
    terms = loss_components(df)
    best_row = df.loc[df["metrics/mAP50-95(B)"].idxmax()]
    best_epoch = int(best_row["epoch"])
    total_epochs = int(args.get("epochs", epochs.max()))
    close_mosaic = int(args.get("close_mosaic", 0) or 0)
    mosaic_off = total_epochs - close_mosaic + 1 if 0 < close_mosaic < total_epochs else None

    # ---- loss figure: one panel per term, plus the sum
    panels = [(t, TERM_NAMES.get(t, f"{t} loss")) for t in terms] + [("total", "Total loss (sum of the terms)")]
    cols = 2
    rows = int(np.ceil(len(panels) / cols))
    fig, axes = new_figure(rows, cols, 10.5, 3.6 * rows)
    for ax, (term, title) in zip(axes.flat, panels):
        train, val = df[f"train/{term}_loss"].to_numpy(), df[f"val/{term}_loss"].to_numpy()
        ax.plot(epochs, train, color=SERIES[0], linewidth=2, label="Training")
        ax.plot(epochs, val, color=SERIES[1], linewidth=2, label="Validation")
        style_axes(ax, title, "Epoch")
        ax.margins(x=0.02)
        ax.set_xlim(right=epochs.max() + 0.09 * (epochs.max() - epochs.min() + 1))
        label_line_ends(ax, epochs[-1], [train[-1], val[-1]])
        if mosaic_off and mosaic_off <= epochs.max():
            mark_epoch(ax, mosaic_off, "mosaic off", dashed=True)
        if term == "total":
            mark_epoch(ax, best_epoch, f"best mAP50-95 (epoch {best_epoch})")
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, frameon=False, fontsize=9.5, labelcolor=INK, bbox_to_anchor=(1, 1))
    fig.suptitle(f"{name}: training vs validation loss", x=0.01, ha="left", fontsize=13, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save_figure(fig, FIGURE_DIR / f"{name}_loss.png")

    # ---- metric figure
    fig, axes = new_figure(1, 2, 10.5, 3.6)
    groups = [
        ("Precision and recall", [("metrics/precision(B)", "Precision"), ("metrics/recall(B)", "Recall")]),
        ("Mean average precision", [("metrics/mAP50(B)", "mAP50"), ("metrics/mAP50-95(B)", "mAP50-95")]),
    ]
    for ax, (title, series) in zip(axes.flat, groups):
        ends = []
        for i, (col, label) in enumerate(series):
            ax.plot(epochs, df[col], color=SERIES[i], linewidth=2, label=label)
            ends.append(float(df[col].iloc[-1]))
        style_axes(ax, title, "Epoch")
        ax.set_ylim(bottom=0)
        ax.set_xlim(right=epochs.max() + 0.09 * (epochs.max() - epochs.min() + 1))
        label_line_ends(ax, epochs[-1], ends)
        ax.legend(frameon=False, fontsize=9, loc="lower right", labelcolor=INK)
    fig.suptitle(f"{name}: validation metrics per epoch", x=0.01, ha="left", fontsize=13, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save_figure(fig, FIGURE_DIR / f"{name}_metrics.png")

    # ---- numbers for the fitting discussion
    tail = df.tail(min(10, len(df)))
    slope = lambda col: float(np.polyfit(tail["epoch"], tail[col], 1)[0]) if len(tail) > 1 else float("nan")  # noqa: E731
    min_val = df.loc[df["val/total_loss"].idxmin()]
    summary = {
        "epochs_run": int(epochs.max()),
        "best_epoch_by_mAP50_95": best_epoch,
        "best_mAP50_95": float(best_row["metrics/mAP50-95(B)"]),
        "final_mAP50_95": float(df["metrics/mAP50-95(B)"].iloc[-1]),
        "train_total_loss_first": float(df["train/total_loss"].iloc[0]),
        "train_total_loss_last": float(df["train/total_loss"].iloc[-1]),
        "val_total_loss_first": float(df["val/total_loss"].iloc[0]),
        "val_total_loss_last": float(df["val/total_loss"].iloc[-1]),
        "val_total_loss_min": float(min_val["val/total_loss"]),
        "val_total_loss_min_epoch": int(min_val["epoch"]),
        "gap_val_minus_train_last": float(df["val/total_loss"].iloc[-1] - df["train/total_loss"].iloc[-1]),
        "train_loss_slope_last10": slope("train/total_loss"),
        "val_loss_slope_last10": slope("val/total_loss"),
        "mAP50_95_slope_last10": slope("metrics/mAP50-95(B)"),
    }
    notes = {
        "epochs_run": "epochs completed",
        "best_epoch_by_mAP50_95": "epoch with the highest validation mAP50-95",
        "val_total_loss_min_epoch": "if this is far before the last epoch, validation loss has turned upward (overfitting sign)",
        "gap_val_minus_train_last": "validation minus training loss at the end; training loss is on augmented images, so read the trend, not the sign",
        "train_loss_slope_last10": "change per epoch over the last 10 epochs; clearly negative means still learning",
        "val_loss_slope_last10": "negative = still improving, about zero = converged, positive = overfitting",
        "mAP50_95_slope_last10": "positive means more epochs would probably still help",
    }
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    lines = [f"# Fit summary: {name}", "", "| Quantity | Value | How to read it |", "|---|---|---|"]
    for key, value in summary.items():
        shown = f"{value:.5f}" if isinstance(value, float) else str(value)
        lines.append(f"| {key} | {shown} | {notes.get(key, '')} |")
    out = TABLE_DIR / f"{name}_fit_summary.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"saved results/tables/{out.name}")
    return summary


def plot_compare(names: list[str], source: str | None, x_mode: str, out_name: str, labels: list[str] | None) -> None:
    if len(names) > len(SERIES):
        raise SystemExit(f"At most {len(SERIES)} runs per figure. Split the comparison into two figures.")
    labels = labels or names
    histories = [load_history(locate_run(n, source)) for n in names]
    term_sets = {tuple(loss_components(h)) for h in histories}
    panels = [
        ("train/total_loss", "Training loss (total)"),
        ("val/total_loss", "Validation loss (total)"),
        ("metrics/mAP50-95(B)", "Validation mAP50-95"),
    ]
    fig, axes = new_figure(1, 3, 14, 3.8)
    for ax, (col, title) in zip(axes.flat, panels):
        ends = []
        for i, (label, df) in enumerate(zip(labels, histories)):
            x = df["epoch"] / df["epoch"].max() * 100 if x_mode == "progress" else df["epoch"]
            ax.plot(x, df[col], color=SERIES[i], linewidth=2, label=label)
            ends.append((float(x.iloc[-1]), float(df[col].iloc[-1])))
        style_axes(ax, title, "Training progress (%)" if x_mode == "progress" else "Epoch")
        if col.startswith("metrics"):
            ax.set_ylim(bottom=0)
        x_max = max(e[0] for e in ends)
        ax.set_xlim(right=x_max * 1.11)
        if len(names) <= 4 and len({e[0] for e in ends}) == 1:
            label_line_ends(ax, x_max, [e[1] for e in ends])
    handles, legend_labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper right", ncol=len(names), frameon=False, fontsize=9.5, labelcolor=INK, bbox_to_anchor=(1, 0.93))
    title = f"Run comparison: {out_name}"
    if len(term_sets) > 1:
        title += "  (loss terms differ between model families: compare shapes, not values)"
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    save_figure(fig, FIGURE_DIR / f"compare_{out_name}_curves.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exp", nargs="+", help="run(s) to plot individually")
    parser.add_argument("--compare", nargs="+", help="runs to overlay in one figure")
    parser.add_argument("--labels", nargs="+", help="legend labels for --compare, in the same order")
    parser.add_argument("--name", help="file-name stem for the --compare figure")
    parser.add_argument("--x", default="epoch", choices=["epoch", "progress"], help="x-axis for --compare")
    parser.add_argument("--source", help="folder holding the runs (default: results/, then Drive)")
    args = parser.parse_args()
    if not args.exp and not args.compare:
        parser.error("give --exp and/or --compare")
    if args.labels and (not args.compare or len(args.labels) != len(args.compare)):
        parser.error("--labels needs one label per --compare run")

    for name in args.exp or []:
        plot_single(name, args.source)
    if args.compare:
        plot_compare(args.compare, args.source, args.x, args.name or "_vs_".join(args.compare), args.labels)


if __name__ == "__main__":
    main()
