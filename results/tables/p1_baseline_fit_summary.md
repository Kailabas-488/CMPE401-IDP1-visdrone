# Fit summary: p1_baseline

| Quantity | Value | How to read it |
|---|---|---|
| epochs_run | 100 | epochs completed |
| best_epoch_by_mAP50_95 | 50 | epoch with the highest validation mAP50-95 |
| best_mAP50_95 | 0.23283 |  |
| final_mAP50_95 | 0.22415 |  |
| train_total_loss_first | 4.32915 |  |
| train_total_loss_last | 2.63338 |  |
| val_total_loss_first | 3.59852 |  |
| val_total_loss_last | 3.08727 |  |
| val_total_loss_min | 3.05737 |  |
| val_total_loss_min_epoch | 76 | if this is far before the last epoch, validation loss has turned upward (overfitting sign) |
| gap_val_minus_train_last | 0.45389 | validation minus training loss at the end; training loss is on augmented images, so read the trend, not the sign |
| train_loss_slope_last10 | -0.00745 | change per epoch over the last 10 epochs; clearly negative means still learning |
| val_loss_slope_last10 | 0.00171 | negative = still improving, about zero = converged, positive = overfitting |
| mAP50_95_slope_last10 | -0.00033 | positive means more epochs would probably still help |
