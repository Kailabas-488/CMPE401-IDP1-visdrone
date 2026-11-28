# Part III: Controlled experiments

> Each experiment changes one setting from the baseline. For each group give:
> settings (what changed, what was held fixed), quantitative results, analysis.
> The tables come from `python src/compare.py --group <group>`.

## Experiment 1: model capacity (n / s / m)

**Settings.** TODO

**Results.** Paste `results/tables/capacity_val.md` (accuracy and cost tables).

**Analysis.** TODO: accuracy gained per extra GFLOP; which object sizes gain most.

## Experiment 2: input resolution (640 / 960 / 1280)

**Settings.** TODO

**Results.** Paste `results/tables/resolution_val.md`.

**Analysis.** TODO: does AP small rise faster than AP large? Where do the
returns flatten? What does it cost in training time and latency?

## Experiment 3: training-set size (25% / 50% / 100%)

**Settings.** TODO (note the matched optimizer steps)

**Results.** Paste `results/tables/data_size_val.md`.

**Analysis.** TODO

## Summary

> One table, one row per experiment: the change, Δ mAP50-95, Δ AP small, cost.
> Which findings carry into Part IV and the final model?

TODO
