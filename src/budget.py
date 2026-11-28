"""Colab compute-unit budget: what the finished runs cost and what the rest should cost.

    python src/budget.py                 # uses the GPU of the measured runs to pick a rate
    python src/budget.py --rate 1.7 --budget 150

Finished runs use their measured training time (timing.csv). Runs that have not
been trained are projected from the baseline's measured seconds per epoch,
scaled by image area, dataset share, epoch count and a rough per-model factor.
Treat projections as estimates good to maybe +/-40%; they tighten as real runs
replace them.

Rates are approximate compute units per hour and Google changes them. The Colab
icon in the VS Code status bar shows the rate you are actually being charged:
pass that with --rate.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

from analysis import candidate_roots
from common import list_experiments, load_experiment

APPROX_RATES = {"T4": 1.2, "L4": 1.7, "A100": 5.5, "V100": 5.0, "H100": 18.0, "RTX PRO 6000": 8.8}

# Rough training-time factor relative to YOLO26s at the same image size.
MODEL_FACTOR = {
    "yolo26n": 0.6, "yolo26s": 1.0, "yolo26m": 2.3, "yolo26l": 3.0, "yolo26x": 5.5,
    "yolo26s-p2": 1.5, "yolo26m-p2": 3.2, "yolo11s": 1.0, "yolov8s": 1.0,
}  # fmt: skip
REFERENCE = "p1_baseline"


def find_timing(name: str, source: str | None) -> pd.DataFrame | None:
    for root in candidate_roots(source):
        path = root / name / "timing.csv"
        if path.is_file():
            return pd.read_csv(path).drop_duplicates(subset="epoch", keep="last")
    return None


def relative_cost(exp) -> float:
    """Expected training time of an experiment relative to the baseline."""
    t = exp.train
    model = MODEL_FACTOR.get(Path(exp.model).stem, 1.0)
    return model * (t["imgsz"] / 640) ** 2 * exp.data_fraction * (t["epochs"] / 100)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rate", type=float, help="compute units per hour of the GPU you use")
    parser.add_argument("--budget", type=float, help="compute units you are willing to spend in total")
    parser.add_argument("--source", help="folder holding the runs (default: results/, then Drive)")
    args = parser.parse_args()

    reference = find_timing(REFERENCE, args.source)
    ref_exp = load_experiment(REFERENCE)
    sec_per_epoch = gpu = None
    if reference is not None and len(reference):
        steady = reference["seconds"].iloc[1:] if len(reference) > 2 else reference["seconds"]
        sec_per_epoch = float(steady.median())
        gpu = str(reference["gpu"].iloc[-1])

    rate = args.rate
    if rate is None and gpu:
        rate = next((r for key, r in APPROX_RATES.items() if re.search(key, gpu, re.I)), None)
    if rate is None:
        print("No --rate given and no measured GPU to guess from: showing hours only.\n")

    rows = []
    for name in list_experiments():
        exp = load_experiment(name)
        if exp.group == "final" and not exp.overrides:
            continue  # template that has not been filled in yet
        timing = find_timing(name, args.source)
        done = 0 if timing is None else len(timing)
        epochs = exp.train["epochs"]
        measured = 0.0 if timing is None else float(timing["seconds"].sum()) / 3600
        if done >= epochs:
            status, hours = "done", measured
        elif sec_per_epoch is None:
            status, hours = ("partial" if done else "planned"), (measured if done else None)
        else:
            full = sec_per_epoch * 100 / 3600 * relative_cost(exp) / relative_cost(ref_exp)
            hours = measured + full * (epochs - done) / epochs
            status = f"partial {done}/{epochs}" if done else "planned"
        rows.append(
            {
                "experiment": name,
                "part": exp.part,
                "status": status,
                "hours": None if hours is None else round(hours, 2),
                "compute units": None if hours is None or rate is None else round(hours * rate, 1),
            }
        )

    table = pd.DataFrame(rows)
    print(table.to_string(index=False, na_rep="?"))
    if sec_per_epoch is None:
        print(f"\nNo timing for '{REFERENCE}' yet. Train it first; projections start from its seconds per epoch.")
        return
    print(f"\nBaseline: {sec_per_epoch:.0f} s per epoch on {gpu}.")
    if rate is not None:
        spent = table.loc[table["status"] == "done", "compute units"].sum()
        total = table["compute units"].sum()
        print(f"Rate used: {rate} compute units/hour. Spent so far: {spent:.1f}. Whole plan: about {total:.0f}.")
        if args.budget:
            print(f"Budget {args.budget:.0f}: about {args.budget - total:.0f} left after the whole plan.")
    print("Part IV lists several candidate runs; you only need the ones you choose, so the real total is lower.")


if __name__ == "__main__":
    main()
