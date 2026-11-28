# Part II: Loss and fitting analysis

> The brief requires this discussion to reference **dataset size** and **model
> capacity**. Both have experimental evidence in this repo; use it.

## Convergence

> Use `results/tables/p1_baseline_fit_summary.md`. Has training converged?
> Look at the slope of validation loss and mAP over the last 10 epochs, and the
> epoch where validation loss was lowest.

TODO

## Overfitting or underfitting?

> Training loss is measured on augmented images and validation loss on clean
> ones, so judge by the trend of the gap, not its sign. See
> `docs/EVALUATION_PROTOCOL.md`.

TODO

## Effect of model capacity

![Capacity](../results/figures/compare_capacity_curves.png)

> Command: `python src/plot_curves.py --compare p3_size_n p1_baseline p3_size_m --labels "YOLO26n" "YOLO26s" "YOLO26m" --name capacity`
> Does more capacity lower training loss, validation loss, or both? What does
> that say about whether the baseline is capacity-limited?

TODO

## Effect of dataset size

![Data size](../results/figures/compare_data_size_curves.png)

> Command: `python src/plot_curves.py --compare p3_data_25 p3_data_50 p1_baseline --labels "25%" "50%" "100%" --x progress --name data_size`
> All three runs take the same number of optimizer steps. How does the gap
> between training and validation loss change as data shrinks? Is the
> mAP-vs-data curve still rising at 100%?

TODO

## Causes and what they suggest for Part IV

TODO
