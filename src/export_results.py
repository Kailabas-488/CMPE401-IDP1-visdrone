"""Copy the small result files of every run into one folder and zip it.

    python src/export_results.py

Checkpoints stay on Drive. This collects only what the analysis and the GitHub
repo need (a few hundred kB per run): the per-epoch log, the settings, timing,
evaluation metrics and a handful of plots. The output is

    <Drive>/cmpe401-visdrone/export/results/<run>/...
    <Drive>/cmpe401-visdrone/export/results_export.zip

Unzip results_export.zip into the repo's results/ folder on your computer.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from common import REPO_ROOT, runs_dir, storage_root

RUN_FILES = ["results.csv", "args.yaml", "run_meta.json", "timing.csv", "labels.jpg"]
EVAL_FILES = [
    "metrics.json",
    "per_class.csv",
    "confusion_matrix.csv",
    "confusion_matrix_normalized.png",
    "BoxPR_curve.png",
    "val_batch0_labels.jpg",
    "val_batch0_pred.jpg",
]


def export_run(run: Path, dest: Path) -> int:
    copied = 0
    for name in RUN_FILES:
        if (run / name).is_file():
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copy2(run / name, dest / name)
            copied += 1
    for eval_dir in sorted(p for p in run.glob("eval_*") if p.is_dir() and not p.name.endswith("_speed")):
        for name in EVAL_FILES:
            if (eval_dir / name).is_file():
                (dest / eval_dir.name).mkdir(parents=True, exist_ok=True)
                shutil.copy2(eval_dir / name, dest / eval_dir.name / name)
                copied += 1
    return copied


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", help="only these runs (default: all)")
    parser.add_argument("--include-smoke", action="store_true", help="also export <name>__smoke test runs")
    parser.add_argument("--allow-local", action="store_true", help="allow storage outside Google Drive on Colab")
    args = parser.parse_args()

    source = runs_dir(args.allow_local)
    export_root = storage_root(args.allow_local) / "export"
    dest_root = export_root / "results"
    if dest_root.exists():
        shutil.rmtree(dest_root)

    total = 0
    for run in sorted(p for p in source.iterdir() if p.is_dir()):
        if args.runs and run.name not in args.runs:
            continue
        if run.name.endswith("__smoke") and not args.include_smoke:
            continue
        count = export_run(run, dest_root / run.name)
        total += count
        print(f"{run.name}: {count} files")
    if not total:
        raise SystemExit(f"No results found in {source}")

    # Dataset statistics are written on this machine, so send them back with the runs.
    stats = REPO_ROOT / "results" / "tables" / "dataset_stats.md"
    if stats.is_file():
        (dest_root / "tables").mkdir(parents=True, exist_ok=True)
        shutil.copy2(stats, dest_root / "tables" / stats.name)

    archive = shutil.make_archive(str(export_root / "results_export"), "zip", root_dir=dest_root)
    size_mb = Path(archive).stat().st_size / 1e6
    print(f"\nExported {total} files to {dest_root}\nZip: {archive} ({size_mb:.1f} MB)")
    print("Next: unzip it into the repo's results/ folder on your computer, then run the analysis scripts.")


if __name__ == "__main__":
    main()
