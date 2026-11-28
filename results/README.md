# Results

Filled from Google Drive with `python src/export_results.py` (see
[docs/WORKFLOW.md](../docs/WORKFLOW.md)). After unzipping `results_export.zip`
here, each run has its own folder:

```
results/
  p1_baseline/
    results.csv            per-epoch losses and validation metrics
    args.yaml              every training argument
    run_meta.json          experiment, dataset, versions, GPU, sessions
    timing.csv             seconds per epoch
    eval_val/              metrics.json, per_class.csv, confusion matrix, plots
    eval_test/             the same on test-dev
  figures/                 written by plot_curves.py and compare.py
  tables/                  written by plot_curves.py, compare.py and dataset_stats.py
```

Model weights are not stored here. They stay on Drive, and the final ones are
attached to a GitHub Release.
