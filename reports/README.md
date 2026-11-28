# Reports

One file per part of the brief. Each template lists what that part must contain,
which figure and table supply the evidence, and the questions the analysis has
to answer. Replace every `TODO` with your own writing; delete the guidance
lines (starting with `>`) when the section is done.

| File | Brief part | Needs these runs |
|---|---|---|
| [part1_baseline.md](part1_baseline.md) | I | `p1_baseline` |
| [part2_fitting_analysis.md](part2_fitting_analysis.md) | II | `p1_baseline`, plus `p3_size_*` and `p3_data_*` |
| [part3_controlled_experiments.md](part3_controlled_experiments.md) | III | `p3_*` |
| [part4_improvement_cycles.md](part4_improvement_cycles.md) | IV | one or two `p4_*` |
| [part5_version_comparison.md](part5_version_comparison.md) | V (optional) | `p5_yolo11s` (and `p5_yolov8s`) |

Writing rules that keep the analysis at the top band:

- Every claim points at a number in a table or a feature of a figure.
- Explain **why** a result happened, not only what it was.
- State when a difference is too small to mean anything (under about 0.5 mAP).
- Decisions use validation results. test-dev is reported, never tuned against.
