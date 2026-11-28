"""Train one or more experiments from configs/experiments/.

Examples
--------
    python src/train.py --exp p1_baseline --smoke      # 1 short epoch to check the whole pipeline
    python src/train.py --exp p1_baseline              # the real run
    python src/train.py --exp p3_size_n p3_size_m      # several runs, one after another

Safe to re-run. A finished run is skipped, and an interrupted run continues from
its last saved epoch, so if a Colab session disconnects you only have to run
the same command again. Checkpoints and results are written to Google Drive
after every epoch.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import time
from pathlib import Path

from common import (
    Experiment,
    environment,
    git_commit,
    load_experiment,
    now_iso,
    quiet_progress,
    read_json,
    resolve_dataset,
    run_dir,
    write_json,
)
from evaluate import evaluate_run

SMOKE_SUFFIX = "__smoke"
SMOKE_OVERRIDES = {"epochs": 1, "patience": 1, "fraction": 0.03, "close_mosaic": 0, "warmup_epochs": 0.1}


class EpochTimer:
    """Appends the wall-clock time of each finished epoch to timing.csv.

    Summing this file gives the training time of a run even when it was spread
    over several Colab sessions.
    """

    def __init__(self, gpu: str, session: int):
        self.gpu, self.session, self.start = gpu, session, None

    def on_train_epoch_start(self, trainer) -> None:
        self.start = time.time()

    def on_fit_epoch_end(self, trainer) -> None:
        if self.start is None:  # the extra validation pass after the last epoch
            return
        seconds, self.start = time.time() - self.start, None
        path = Path(trainer.save_dir) / "timing.csv"
        new = not path.is_file()
        with open(path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if new:
                writer.writerow(["epoch", "seconds", "gpu", "session"])
            writer.writerow([trainer.epoch + 1, round(seconds, 1), self.gpu, self.session])


def epochs_done(rdir: Path) -> int:
    """Number of epochs recorded in results.csv."""
    results = rdir / "results.csv"
    if not results.is_file():
        return 0
    with open(results, encoding="utf-8") as f:
        return max(0, sum(1 for line in f if line.strip()) - 1)


def is_complete(rdir: Path, epochs: int) -> bool:
    """True when the run has trained every epoch its config asks for.

    If the run finished earlier with fewer epochs (the config was edited
    afterwards), it is reported and skipped: resuming cannot extend a finished
    run, so it has to be retrained with --fresh.
    """
    done = epochs_done(rdir)
    finished = (rdir / "weights" / "best.pt").is_file() and (
        read_json(rdir / "run_meta.json", {}).get("status") == "completed" or done >= epochs
    )
    if finished and done < epochs:
        print(
            f"WARNING: this run finished after {done} epochs but its config now asks for {epochs}.\n"
            "The config was changed after training. Use --fresh to retrain it with the new settings."
        )
    return finished


def build_model(exp: Experiment):
    """Pretrained checkpoint, or a model YAML initialised from pretrained weights."""
    from ultralytics import YOLO

    model = YOLO(exp.model)
    if exp.weights:
        model.load(exp.weights)  # copies every layer whose name and shape match
    return model


def train_one(exp_name: str, args: argparse.Namespace) -> None:
    from ultralytics import YOLO

    exp = load_experiment(exp_name)
    run_name = exp.name + (SMOKE_SUFFIX if args.smoke else "")
    rdir = run_dir(run_name, args.allow_local)
    train_args = dict(exp.train)
    if args.smoke:
        train_args.update(SMOKE_OVERRIDES)
    hardware = {k: v for k, v in (("batch", args.batch), ("workers", args.workers), ("cache", args.cache)) if v is not None}
    train_args.update(hardware)
    if args.device is not None:
        train_args["device"] = args.device
    if args.batch is not None and args.batch != exp.train["batch"]:
        print(
            f"WARNING: --batch {args.batch} differs from the configured batch {exp.train['batch']}. "
            "Comparisons with runs at the configured batch now change two things at once; "
            "add a batch-matched control run if you rely on this comparison."
        )

    print(f"\n{'=' * 78}\n{exp.title}  [{run_name}]\n  storage: {rdir}\n{'=' * 78}")

    if (args.fresh or args.smoke) and rdir.exists():
        shutil.rmtree(rdir)
    if is_complete(rdir, train_args["epochs"]):
        print("Already finished: skipping training. Use --fresh to train it again from scratch.")
    else:
        data_yaml, data_summary = resolve_dataset(exp.dataset, exp.data_fraction, seed=train_args["seed"])
        env = environment()
        last = rdir / "weights" / "last.pt"
        resuming = last.is_file()

        meta = read_json(rdir / "run_meta.json", {})
        meta.update(run_name=run_name, experiment=exp.to_dict(), dataset=data_summary, status="running")
        meta.setdefault("hardware_overrides", {}).update(hardware)
        sessions = meta.setdefault("sessions", [])
        sessions.append(
            {"started": now_iso(), "resumed_at_epoch": epochs_done(rdir) if resuming else 0, "git_commit": git_commit(), **env}
        )
        write_json(rdir / "run_meta.json", meta)

        model = YOLO(str(last)) if resuming else build_model(exp)
        timer = EpochTimer(env["gpu"], session=len(sessions))
        model.add_callback("on_train_epoch_start", timer.on_train_epoch_start)
        model.add_callback("on_fit_epoch_end", timer.on_fit_epoch_end)

        if resuming:
            print(f"Resuming from epoch {epochs_done(rdir)} of {train_args['epochs']}.")
            try:
                model.train(resume=True, data=data_yaml, **hardware)
            except AssertionError as err:  # checkpoint was already at its final epoch
                if "nothing to resume" not in str(err):
                    raise
                print("Checkpoint is already at the final epoch.")
        else:
            model.train(data=data_yaml, project=str(rdir.parent), name=run_name, exist_ok=True, **train_args)

        meta = read_json(rdir / "run_meta.json", meta)
        meta.update(status="completed", finished=now_iso(), epochs_trained=epochs_done(rdir))
        write_json(rdir / "run_meta.json", meta)

    if not args.no_eval:
        for split in ["val"] if args.smoke else args.eval_splits:
            if not (rdir / f"eval_{split}" / "metrics.json").is_file() or args.smoke:
                evaluate_run(exp.name, split, run_name=run_name, device=args.device, allow_local=args.allow_local)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exp", nargs="+", required=True, help="experiment name(s) from configs/experiments/")
    parser.add_argument("--smoke", action="store_true", help="1 epoch on 3%% of the data, saved as <name>__smoke")
    parser.add_argument("--fresh", action="store_true", help="delete the existing run and start again")
    parser.add_argument("--no-eval", action="store_true", help="skip the evaluation after training")
    parser.add_argument("--eval-splits", nargs="+", default=["val", "test"], choices=["val", "test"])
    parser.add_argument("--batch", type=int, help="hardware override, recorded with the run")
    parser.add_argument("--workers", type=int, help="hardware override")
    parser.add_argument("--cache", help="hardware override: 'ram' or 'disk'")
    parser.add_argument("--device", help="e.g. 0 or cpu")
    parser.add_argument("--allow-local", action="store_true", help="allow storage outside Google Drive on Colab")
    parser.add_argument("--full-progress", action="store_true", help="show every progress-bar update")
    args = parser.parse_args()
    quiet_progress(False if args.full_progress else None)

    for name in args.exp:
        train_one(name, args)


if __name__ == "__main__":
    main()
