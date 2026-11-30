"""Checks that every experiment file is a controlled change from the baseline.

Run with `python tests/test_configs.py` (or `pytest tests/`). Needs only PyYAML.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from common import list_experiments, load_experiment, subset_ranking  # noqa: E402

REAL = [n for n in list_experiments() if not n.startswith("zz_")]
# Settings that may legitimately change together with a run's one variable.
EPOCH_LINKED = {"epochs", "patience", "close_mosaic", "warmup_epochs"}


def test_every_experiment_loads():
    for name in REAL:
        exp = load_experiment(name)
        assert exp.title and exp.part and exp.group, name
        assert exp.train["max_det"] == 500, name


def test_references_exist():
    for name in REAL:
        ref = load_experiment(name).compare_to
        assert ref is None or ref in REAL, f"{name} compares to unknown run {ref}"


def test_one_change_per_run():
    """Apart from the model and data, a run overrides at most one training setting.

    Data-size runs also scale the epoch-linked settings to keep optimizer steps equal.
    """
    for name in REAL:
        exp = load_experiment(name)
        changed = set(exp.overrides)
        if exp.data_fraction < 1:
            changed -= EPOCH_LINKED
        assert len(changed) <= 1, f"{name} changes {sorted(changed)}"


def test_same_batch_and_cache_everywhere():
    """Both would silently confound a comparison, so no experiment may override them."""
    base = load_experiment("p1_baseline").train
    assert base["cache"] is False
    for name in REAL:
        train = load_experiment(name).train
        assert (train["batch"], train["cache"]) == (base["batch"], base["cache"]), name


def test_data_size_runs_match_optimizer_steps():
    base = load_experiment("p1_baseline").train
    for name in REAL:
        exp = load_experiment(name)
        if exp.data_fraction < 1:
            scale = 1 / exp.data_fraction
            for key in EPOCH_LINKED:
                assert abs(exp.train[key] - base[key] * scale) < 1e-6, f"{name}: {key}"


def test_subsets_are_nested():
    images = [Path(f"img_{i:05d}.jpg") for i in range(1000)]
    ranking = subset_ranking(images, seed=0)
    quarter, half = set(ranking[:250]), set(ranking[:500])
    assert quarter <= half
    assert ranking == subset_ranking(list(reversed(images)), seed=0)  # order-independent


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} checks passed for {len(REAL)} experiments")
