"""Shared helpers: storage paths, experiment configs and dataset resolution.

Every script in src/ goes through this module, so a run is always described by
one experiment file and always lands in the same place on Google Drive.
"""

from __future__ import annotations

import json
import os
import platform
import random
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"
EXPERIMENT_DIR = CONFIG_DIR / "experiments"

DRIVE_MOUNT = Path("/content/drive")
DRIVE_PROJECT_DIR = DRIVE_MOUNT / "MyDrive" / "cmpe401-visdrone"
STORAGE_ENV = "VISDRONE_STORAGE"

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


# --------------------------------------------------------------------------- storage


def storage_root(allow_local: bool = False) -> Path:
    """Folder that holds every run's checkpoints and results.

    Order of preference:
      1. the VISDRONE_STORAGE environment variable, if set
      2. Google Drive, if it is mounted (the normal case on Colab)
      3. ./storage inside the repo, for local tests only

    On Colab the local disk is wiped when the session ends, so falling back to
    it there would lose checkpoints. That case stops with an error unless
    `allow_local` is set.
    """
    if os.environ.get(STORAGE_ENV):
        root = Path(os.environ[STORAGE_ENV]).expanduser()
    elif (DRIVE_MOUNT / "MyDrive").is_dir():
        root = DRIVE_PROJECT_DIR
    elif Path("/content").is_dir() and not allow_local:
        raise SystemExit(
            "Google Drive is not mounted, so checkpoints would be lost when this Colab session ends.\n"
            "Run the 'Mount Google Drive' cell of notebooks/colab_runner.ipynb first, "
            "or pass --allow-local to store runs on the temporary disk anyway."
        )
    else:
        root = REPO_ROOT / "storage"
    root.mkdir(parents=True, exist_ok=True)
    return root


def runs_dir(allow_local: bool = False) -> Path:
    path = storage_root(allow_local) / "runs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def run_dir(run_name: str, allow_local: bool = False) -> Path:
    return runs_dir(allow_local) / run_name


# --------------------------------------------------------------------------- experiments


@dataclass
class Experiment:
    """One experiment file merged with configs/base.yaml."""

    name: str
    part: str
    group: str
    title: str
    model: str
    dataset: str
    train: dict
    eval: dict
    weights: str | None = None
    data_fraction: float = 1.0
    compare_to: str | None = None
    changed: str = ""
    hypothesis: str = ""
    overrides: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def load_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def list_experiments() -> list[str]:
    return sorted(p.stem for p in EXPERIMENT_DIR.glob("*.yaml"))


def load_experiment(name: str) -> Experiment:
    """Read configs/experiments/<name>.yaml and apply its overrides to the base settings."""
    path = EXPERIMENT_DIR / f"{name}.yaml"
    if not path.is_file():
        raise SystemExit(f"No experiment named '{name}'. Available: {', '.join(list_experiments())}")
    base = load_yaml(CONFIG_DIR / "base.yaml")
    exp = load_yaml(path)

    overrides = exp.get("overrides") or {}
    unknown = set(exp) - {
        "part", "group", "title", "model", "weights", "data_fraction",
        "compare_to", "changed", "hypothesis", "overrides", "dataset",
    }  # fmt: skip
    if unknown:
        raise SystemExit(f"{path.name}: unknown keys {sorted(unknown)}")

    return Experiment(
        name=name,
        part=str(exp.get("part", "")),
        group=exp.get("group", ""),
        title=exp.get("title", name),
        model=exp["model"],
        dataset=exp.get("dataset", base["dataset"]),
        train={**base["train"], **overrides},
        eval=dict(base.get("eval", {})),
        weights=exp.get("weights"),
        data_fraction=float(exp.get("data_fraction", 1.0)),
        compare_to=exp.get("compare_to"),
        changed=(exp.get("changed") or "").strip(),
        hypothesis=(exp.get("hypothesis") or "").strip(),
        overrides=overrides,
    )


# --------------------------------------------------------------------------- dataset


def dataset_info(dataset: str) -> dict:
    """Resolve a dataset name or YAML path through Ultralytics, downloading it on first use."""
    from ultralytics.data.utils import check_det_dataset

    local = REPO_ROOT / dataset
    return check_det_dataset(str(local) if local.is_file() else dataset)


def list_images(source: str | Path) -> list[Path]:
    """Images of a split, given either a folder or a .txt file of paths."""
    source = Path(source)
    if source.is_dir():
        return sorted(p for p in source.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    lines = [line.strip() for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [Path(line) if Path(line).is_absolute() else (source.parent / line).resolve() for line in lines]


def label_path(image: Path) -> Path:
    """YOLO label file for an image (the Ultralytics images/ -> labels/ convention)."""
    parts = list(image.parts)
    idx = len(parts) - 1 - parts[::-1].index("images")
    parts[idx] = "labels"
    return Path(*parts).with_suffix(".txt")


def subset_ranking(images: list[Path], seed: int) -> list[Path]:
    """Deterministic shuffle of the training images.

    A subset is the first k images of this ranking, so smaller subsets are
    always contained in larger ones (25% is inside 50% is inside 100%).
    """
    ranked = sorted(images, key=lambda p: p.name)
    random.Random(seed).shuffle(ranked)
    return ranked


def resolve_dataset(dataset: str, data_fraction: float = 1.0, seed: int = 0) -> tuple[str, dict]:
    """Return (dataset YAML path for Ultralytics, summary of what it contains).

    With data_fraction < 1 this writes a seeded list of training images and a
    derived dataset YAML next to the dataset. Validation and test splits are
    never subsampled.
    """
    info = dataset_info(dataset)
    train_images = list_images(info["train"])
    summary = {
        "dataset": dataset,
        "root": str(info["path"]),
        "train_images_full": len(train_images),
        "train_images_used": len(train_images),
        "data_fraction": data_fraction,
        "subset_seed": None,
    }
    if data_fraction >= 1.0:
        return str(info["yaml_file"]), summary

    if not 0 < data_fraction < 1:
        raise SystemExit(f"data_fraction must be in (0, 1], got {data_fraction}")
    keep = max(1, round(len(train_images) * data_fraction))
    chosen = sorted(subset_ranking(train_images, seed)[:keep])

    subset_dir = Path(info["path"]) / "subsets"
    subset_dir.mkdir(parents=True, exist_ok=True)
    tag = f"train{round(data_fraction * 100):02d}pct_seed{seed}"
    list_file = subset_dir / f"{tag}.txt"
    list_file.write_text("\n".join(str(p) for p in chosen) + "\n", encoding="utf-8")

    derived = {
        "path": str(info["path"]),
        "train": str(list_file),
        "val": info["val"],
        "names": info["names"],
    }
    if info.get("test"):
        derived["test"] = info["test"]
    yaml_file = subset_dir / f"{Path(dataset).stem}_{tag}.yaml"
    with open(yaml_file, "w", encoding="utf-8") as f:
        yaml.safe_dump(derived, f, sort_keys=False)

    summary.update(train_images_used=keep, subset_seed=seed, subset_list=str(list_file))
    return str(yaml_file), summary


# --------------------------------------------------------------------------- bookkeeping


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def git_commit() -> str:
    """Short hash of the code that produced a run, or 'unknown' outside a git checkout."""
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=10, check=True,
        )  # fmt: skip
        dirty = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
            capture_output=True, text=True, timeout=10, check=True,
        )  # fmt: skip
        return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except Exception:
        return "unknown"


def environment() -> dict:
    """Library versions and hardware, recorded with every run for reproducibility."""
    import torch
    import ultralytics

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "gpu": gpu,
        "cpu_count": os.cpu_count(),
        "platform": platform.platform(),
    }


def read_json(path: Path, default=None):
    if not Path(path).is_file():
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)
    tmp.replace(path)


# --------------------------------------------------------------------------- console output


class ThrottledProgress:
    """Wraps stdout so progress bars do not flood a notebook cell.

    Ultralytics redraws its progress bar about ten times a second. In a terminal
    that overwrites one line, but a notebook keeps every redraw: a 100-epoch run
    would store megabytes of output. This wrapper prints a bar when it finishes
    and at most once every `interval` seconds while it is running. All other
    output passes through unchanged.
    """

    def __init__(self, stream, interval: float = 60.0):
        self._stream, self._interval = stream, interval
        self._last: dict[int, float] = {}
        self._skip_newline = False

    def progress(self, bar_id: int, frame: str) -> None:  # called by the Ultralytics progress bar
        text = frame.replace("\r", "").replace("\033[K", "")
        if not text:  # the bar reporting that it has closed
            self._last.pop(bar_id, None)
            return
        now = time.time()
        finished = ": 100% " in text
        if not finished and now - self._last.setdefault(bar_id, now) < self._interval:
            return
        self._last[bar_id] = now
        if finished:
            self._last.pop(bar_id, None)
        self._stream.write(text + "\n")
        self._stream.flush()
        self._skip_newline = finished

    def write(self, text: str) -> int:
        if text == "\r\033[K":  # a temporary bar erasing itself
            return len(text)
        if self._skip_newline and text == "\n":  # the bar's own closing newline
            self._skip_newline = False
            return 1
        self._skip_newline = False
        return self._stream.write(text)

    def flush(self) -> None:
        self._stream.flush()

    def isatty(self) -> bool:
        return False

    def __getattr__(self, name):
        return getattr(self._stream, name)


def quiet_progress(enabled: bool | None = None) -> None:
    """Throttle progress bars when output is not a terminal (notebook cells, log files)."""
    if enabled is None:
        enabled = not sys.stdout.isatty()
    if enabled and not isinstance(sys.stdout, ThrottledProgress):
        sys.stdout = ThrottledProgress(sys.stdout)
