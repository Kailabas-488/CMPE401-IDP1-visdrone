# Workflow: VS Code on the laptop, GPU on Colab, checkpoints on Drive

Code is edited locally in VS Code. Training runs on a Colab GPU through the
Colab extension. Everything a run produces is written to Google Drive, so a
disconnected session loses at most the epoch that was in progress.

```mermaid
flowchart LR
    A[Edit code and configs<br/>in VS Code] --> B[Upload folder<br/>to Colab server]
    B --> C[Run a notebook cell<br/>train.py / evaluate.py]
    C --> D[(Google Drive<br/>checkpoints + results)]
    D --> E[export_results.py<br/>results_export.zip]
    E --> F[results/ folder<br/>in the repo]
    F --> G[plot_curves.py, compare.py<br/>figures + tables]
    G --> H[Write the analysis<br/>in README.md]
    H --> I[Commit and push<br/>to GitHub]
```

## One-time setup

1. Install the **Google Colab** extension in VS Code and sign in with the Google
   account that holds your compute units.
2. Open the `visdrone-yolo26` folder in VS Code (File → Open Folder).
3. Publish the folder to a private GitHub repository: see
   [GITHUB_SETUP.md](GITHUB_SETUP.md).

## Every training session

1. Open `notebooks/colab_runner.ipynb`.
2. **Select Kernel → Colab → New Colab Server** → GPU → **T4** → runtime **2026.07**.
   Use the same GPU and runtime for every run.
3. Run cell 1 (mount Drive) and cell 2. Cell 2 clones the code from
   `MyDrive/cmpe401-visdrone/code.bundle`, a git bundle of the committed code.
   Check that its `Code version` line shows the commit you expect.
4. The first time, run the smoke test and the memory check (cells 3 and 3c).
5. Run the training cell you need.
6. Keep VS Code open and the laptop awake until the run finishes. Background
   execution with the window closed is a Colab Pro+ feature.

### If the session disconnects

Start a new server, repeat step 3, and run the same training cell again.
`train.py` sees the checkpoint on Drive and continues from the last finished
epoch. A finished run is skipped, so re-running a queue is always safe.

### If the code changes

Commit, then replace the bundle on Drive, because cell 2 clones committed code:
`git bundle create code.bundle HEAD main`, and upload the file to
`MyDrive/cmpe401-visdrone/`. Start a new server so that cell 2 clones it again.

## Where things are stored

| Location | What | In git? |
|---|---|---|
| `MyDrive/cmpe401-visdrone/runs/<run>/weights/` | `last.pt` (updated every epoch), `best.pt` | No |
| `MyDrive/cmpe401-visdrone/runs/<run>/` | `results.csv`, `args.yaml`, `run_meta.json`, `timing.csv`, plots | Copied via export |
| `MyDrive/cmpe401-visdrone/runs/<run>/eval_<split>/` | `metrics.json`, per-class table, confusion matrix, plots | Copied via export |
| `MyDrive/cmpe401-visdrone/export/results_export.zip` | The small files of all runs, zipped | Unzip into `results/` |
| `/content/datasets/VisDrone` on the Colab server | The dataset (re-downloaded each session, about 2 GB) | No |
| `results/` in the repo | Exported run files, plus `figures/` and `tables/` | Yes |

## After a run: from Drive to figures

1. Run the **Export results** cell. It writes `results_export.zip` to Drive.
2. Download the zip from Google Drive and unzip it into the repo's `results/`
   folder, so that `results/p1_baseline/results.csv` exists.
3. On the laptop (needs only `pip install -r requirements-analysis.txt`):

   ```bash
   python src/plot_curves.py --exp p1_baseline
   python src/compare.py --group resolution
   ```

   Or open `notebooks/analysis.ipynb` and run all cells: it regenerates every
   figure and table and shows them inline. Commit it with its outputs so the
   figures render on GitHub.

4. Write up what the figures and tables show in `README.md`, then commit.

## Which GPU

Rates are approximate compute units (CU) per hour and change over time. The
Colab icon in the VS Code status bar shows the current rate.

| GPU | Approx. CU/hour | Use it for |
|---|---:|---|
| T4 | 1.2 | **Used for every run in this project.** 15 GB of memory, 2 CPU cores and 12.7 GB of RAM (standard runtime). |
| L4 | 1.7 | 24 GB of memory. Not used: it was not available. |
| A100 | 5.5 or more | Not used: it was not available. |
| G4 (RTX PRO 6000) | about 8.8 | Not used: it was not available. |

`python src/budget.py --rate <rate> --budget <units>` shows what has been spent
and projects the cost of the remaining plan from the measured baseline.

## Commands

| Task | Command |
|---|---|
| Check the pipeline (about 3 min) | `python src/train.py --exp p1_baseline --smoke` |
| Train one experiment | `python src/train.py --exp p1_baseline` |
| Train several in a row | `python src/train.py --exp p3_size_n p3_size_m` |
| Re-evaluate a run | `python src/evaluate.py --exp p1_baseline --split val` |
| Latency test, batch size 1 | `python src/evaluate.py --exp p1_baseline p5_yolo11s --speed` |
| YOLO26 without NMS | `python src/evaluate.py --exp p1_baseline --nms-free --speed` |
| Tiled inference | `python src/evaluate.py --exp p3_res_960 --tile 640 --tag tile640` |
| Label check and dataset statistics | `python src/dataset_stats.py` |
| Export small result files | `python src/export_results.py` |
| Loss and metric curves | `python src/plot_curves.py --exp p1_baseline` |
| Comparison table and chart | `python src/compare.py --group capacity` |
| Test-challenge predictions | `python src/predict_challenge.py --exp p3_res_960 --download` |

Every script prints its options with `--help`.
