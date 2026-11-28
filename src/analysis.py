"""Loading run results and shared plot styling for the analysis scripts.

These helpers need only pandas, matplotlib and PyYAML, so the analysis runs on a
laptop without PyTorch. Results are read from the repo's results/ folder (the
small files exported from Drive), or straight from the Drive runs folder when
the script runs on Colab.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from common import DRIVE_PROJECT_DIR, REPO_ROOT, STORAGE_ENV, read_json

RESULTS_DIR = REPO_ROOT / "results"
FIGURE_DIR = RESULTS_DIR / "figures"
TABLE_DIR = RESULTS_DIR / "tables"

# Chart colours: a fixed categorical order checked for colour-blind separation.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#e4e3de"


def candidate_roots(source: str | None = None) -> list[Path]:
    """Places a run's files may be, in order of preference."""
    roots = [Path(source)] if source else []
    roots.append(RESULTS_DIR)
    if os.environ.get(STORAGE_ENV):
        roots.append(Path(os.environ[STORAGE_ENV]) / "runs")
    roots.append(DRIVE_PROJECT_DIR / "runs")
    return roots


def locate_run(name: str, source: str | None = None) -> Path:
    for root in candidate_roots(source):
        if (root / name / "results.csv").is_file():
            return root / name
    searched = ", ".join(str(r) for r in candidate_roots(source))
    raise SystemExit(f"No results.csv for run '{name}'. Looked in: {searched}")


def load_history(run: Path) -> pd.DataFrame:
    """Per-epoch training log with tidy column names and summed loss columns."""
    df = pd.read_csv(run / "results.csv")
    df.columns = [c.strip() for c in df.columns]
    df = df.drop_duplicates(subset="epoch", keep="last").sort_values("epoch").reset_index(drop=True)
    for side in ("train", "val"):
        parts = [c for c in df.columns if c.startswith(f"{side}/") and c.endswith("_loss")]
        df[f"{side}/total_loss"] = df[parts].sum(axis=1)
    return df


def loss_components(df: pd.DataFrame) -> list[str]:
    """Names of the logged loss terms, e.g. ['box', 'cls', 'l1'] for YOLO26 or ['box', 'cls', 'dfl'] for YOLO11."""
    return [
        c.split("/")[1].removesuffix("_loss")
        for c in df.columns
        if c.startswith("train/") and c.endswith("_loss") and c != "train/total_loss"
    ]


def load_meta(run: Path) -> dict:
    return read_json(run / "run_meta.json", {}) or {}


def load_metrics(run: Path, split: str = "val", tag: str | None = None) -> dict | None:
    name = f"eval_{split}" + (f"_{tag}" if tag else "")
    return read_json(run / name / "metrics.json")


def training_hours(run: Path) -> tuple[float | None, str]:
    """Total training time from timing.csv and the GPU(s) it ran on."""
    path = run / "timing.csv"
    if not path.is_file():
        return None, ""
    t = pd.read_csv(path).drop_duplicates(subset="epoch", keep="last")
    return float(t["seconds"].sum()) / 3600, " + ".join(sorted(t["gpu"].astype(str).unique()))


def style_axes(ax, title: str = "", xlabel: str = "", ylabel: str = "") -> None:
    """Quiet chart chrome: hairline grid, no box, secondary-ink labels."""
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK_SECONDARY, labelsize=9, length=0)
    if title:
        ax.set_title(title, loc="left", fontsize=11, color=INK, fontweight="bold")
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9, color=INK_SECONDARY)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9, color=INK_SECONDARY)


def new_figure(rows: int, cols: int, width: float, height: float):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(rows, cols, figsize=(width, height), squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    return fig, axes


def save_figure(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, facecolor=fig.get_facecolor(), bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)
    print(f"saved {path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path}")
    return path
