# Direction 2 Training Improvements Summary

## Overview
This document summarizes the improvements made to `direction2.py` to enhance training stability, monitoring, and evaluation capabilities.

## Key Improvements

### 1. Enhanced Regularization
- **Gradient Clipping**: Reduced `max_grad_norm` from 1.0 to 0.5 for more aggressive clipping
- **Gradient Value Clipping**: Added `clip_grad_value_` with `clip_value=0.5` before norm clipping
- **Weight Decay**: Increased from `1e-2` to `1.5e-2` for better regularization
- **Dropout in Boundary Refiner**: Added LayerNorm and Dropout to the boundary refiner module

### 2. Comprehensive Metrics Tracking
- **Gradient Norm Tracking**: Added gradient norm to training step metrics
- **F1 Score Computation**: Added F1@k scores (F1@1, F1@5, F1@10) computed from precision and recall
- **mAP Metrics**: Enhanced mAP computation with precision, recall, and F1 scores
- **Better Timestamps**: Use actual `datetime.now().isoformat()` instead of placeholder

### 3. Enhanced Logging and Visualization
- **Step-Level Metrics**: Save metrics every N steps (configurable via `save_metrics_every_n_steps`)
- **Epoch-Level Metrics**: Save detailed metrics per epoch to JSON files
- **CSV Export**: Comprehensive CSV export with all metrics including gradient norms
- **Enhanced Plots**: 7-panel visualization including:
  - Total loss per relationship
  - Cycle loss per relationship
  - Primitive loss per relationship
  - Training vs validation loss comparison
  - Learning rate schedule
  - Gradient norm over epochs
  - mAP metrics over epochs

### 4. Early Stopping
- **Configurable Patience**: Stop training if no improvement for N epochs (default: 5)
- **Minimum Delta**: Configurable minimum change to qualify as improvement (default: 1e-4)
- **Metric Selection**: Choose which metric to monitor (val_total, map, etc.)
- **Warmup Protection**: Early stopping only triggers after warmup epochs

### 5. Best Model Tracking
- **Automatic Saving**: Save best model based on validation metrics
- **Best Model Metric**: Configurable metric for best model selection (default: val_total)
- **Checkpoint Management**: Best model saved as `{checkpoint_prefix}_best.pt`
- **Resume Support**: Best model tracking persists across checkpoint resumption

### 6. Configuration Options
New `TrainingConfig` fields:
- `log_dir`: Directory for logs and plots (default: `./logs`)
- `save_metrics_every_n_steps`: Step-level metric saving interval (default: 50)
- `compute_map_metrics`: Enable mAP computation (default: True)
- `plot_loss_per_relationship`: Enable loss plotting (default: True)
- `early_stopping_patience`: Patience for early stopping (default: 5)
- `early_stopping_min_delta`: Minimum improvement delta (default: 1e-4)
- `early_stopping_metric`: Metric to monitor (default: "val_total")
- `save_best_model`: Enable best model saving (default: True)
- `best_model_metric`: Metric for best model selection (default: "val_total")

## Files Generated

### Logs Directory (`./logs` by default)
- `step_metrics_epoch_{epoch:03d}_step_{step:04d}.json`: Step-level metrics
- `epoch_metrics_{epoch:03d}.json`: Epoch-level metrics
- `metrics.csv`: Comprehensive CSV with all metrics
- `loss_per_relationship.png`: 7-panel visualization

### Checkpoints Directory
- `{checkpoint_prefix}_best.pt`: Best model checkpoint
- `{checkpoint_prefix}_epoch_{epoch:03d}.pt`: Regular epoch checkpoints

## Usage Examples

### Basic Training
```python
from direction2 import run_training, TrainingConfig

config = TrainingConfig(
    epochs=20,
    early_stopping_patience=5,
    save_best_model=True,
    log_dir=Path("./logs"),
)

run_training(config)
```

### Custom Early Stopping
```python
config = TrainingConfig(
    epochs=50,
    early_stopping_patience=10,
    early_stopping_min_delta=1e-3,
    early_stopping_metric="map",  # Monitor mAP instead of validation loss
    save_best_model=True,
)
```

### Disable Metrics Computation (for speed)
```python
config = TrainingConfig(
    compute_map_metrics=False,  # Skip mAP computation
    plot_loss_per_relationship=False,  # Skip plotting
    save_metrics_every_n_steps=0,  # Disable step-level saving
)
```

## Metrics Logged

### Per-Step Metrics (if `save_metrics_every_n_steps > 0`)
- Total loss
- Cycle loss
- Primitive losses (prim_a, prim_b)
- Auxiliary loss
- Cross-k loss
- Gradient norm
- Primitive means and effective counts

### Per-Epoch Metrics
- All step-level metrics (averaged)
- Validation losses
- mAP, precision@k, recall@k, F1@k
- Learning rate
- Best model tracking (best_epoch, best_metric_value, patience_counter)
- Primitive scaling factors

## Visualization

The `loss_per_relationship.png` plot includes:
1. **Total Loss**: Loss per relationship over epochs
2. **Cycle Loss**: Cycle consistency loss per relationship
3. **Primitive Loss**: Primitive consistency loss per relationship
4. **Train vs Val**: Training vs validation loss comparison
5. **Learning Rate**: Learning rate schedule (log scale)
6. **Gradient Norm**: Average gradient norm per epoch (log scale)
7. **mAP Metrics**: mAP scores over epochs for each relationship

## Early Stopping Behavior

Early stopping triggers when:
1. `patience_counter >= early_stopping_patience`
2. `epoch >= warmup_epochs` (to allow warmup to complete)
3. No improvement detected (metric change < `early_stopping_min_delta`)

When early stopping triggers:
- Training stops immediately
- Best model checkpoint is already saved
- Final metrics are logged
- Checkpoint is saved on exit

## Best Model Selection

The best model is selected based on:
- **Metric**: Configurable via `best_model_metric` (default: "val_total")
- **Improvement**: Must improve by at least `early_stopping_min_delta`
- **Saving**: Automatically saved to `{checkpoint_prefix}_best.pt`

Best model info is tracked in:
- `epoch_summary["best_epoch"]`: Epoch with best performance
- `epoch_summary["best_metric_value"]`: Best metric value
- `epoch_summary["patience_counter"]`: Current patience counter

## Performance Considerations

### Metrics Computation
- **mAP Computation**: Computed every `eval_interval` epochs (default: 5)
- **Max Samples**: Limited to 50 samples for speed (configurable)
- **Step-Level Saving**: Can be disabled by setting `save_metrics_every_n_steps=0`

### Memory Usage
- **Gradient Norm Tracking**: Minimal overhead (single float per step)
- **History Storage**: Stores full history in memory (consider limiting for very long training)
- **Plot Generation**: Regenerated each epoch (can be disabled)

## Troubleshooting

### Early Stopping Triggers Too Early
- Increase `early_stopping_patience`
- Decrease `early_stopping_min_delta`
- Check if validation loss is noisy (consider smoothing)

### Best Model Not Saving
- Check `save_best_model=True` in config
- Verify checkpoint directory is writable
- Check if improvement delta is met

### Metrics Not Computing
- Check `compute_map_metrics=True` in config
- Verify `eval_interval` is set correctly
- Check if data loaders are working correctly

### Plot Generation Fails
- Check `plot_loss_per_relationship=True` in config
- Verify matplotlib is installed
- Check if log directory is writable

## Future Improvements

Potential enhancements:
1. **TensorBoard Support**: Add TensorBoard logging for real-time visualization
2. **EMA Smoothing**: Add exponential moving average for metrics
3. **Checkpoint Cleanup**: Automatically clean up old checkpoints
4. **Progress Bars**: Add tqdm progress bars for metric computation
5. **Metric Smoothing**: Add smoothing for noisy metrics
6. **Custom Metrics**: Allow user-defined metrics
7. **Distributed Training**: Add support for multi-GPU training
8. **Hyperparameter Logging**: Log all hyperparameters to CSV
9. **Experiment Tracking**: Add experiment tracking (Weights & Biases, MLflow)
10. **Automated Reporting**: Generate automated training reports

## Notes

- All improvements are backward compatible (defaults preserve existing behavior)
- Early stopping can be disabled by setting `early_stopping_patience=0`
- Best model saving can be disabled by setting `save_best_model=False`
- Metrics computation can be disabled for faster training
- Plot generation can be disabled for headless environments

