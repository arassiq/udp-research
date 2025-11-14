# How to Run Direction 2 Training

## Quick Start

Simply run the training script:

```python
from direction2 import run_training, TrainingConfig
from pathlib import Path

# Create config with all fixes enabled by default
cfg = TrainingConfig(
    epochs=15,  # Increased from 3 for better training
    road_synthetic_count=2048,
    log_interval=25,
    # Checkpoint configuration
    checkpoint_dir=Path("/content/drive/MyDrive/UDP Research/weights") if str(Path.cwd()).startswith("/content") else Path("./weights"),
    checkpoint_prefix="direction2_checkpoint",
    save_every_n_epochs=1,
    # All training stability fixes are enabled by default:
    # - warmup_epochs=3
    # - use_amp=True (mixed precision)
    # - use_cosine_scheduler=True
    # - normalize_loss_by_batch=True
    # - compute_recall_metrics=True
    # - clamp_logits=True
    # - max_grad_norm=1.0
)

# Run training
model, history = run_training(cfg)
```

## What's New (All Enabled by Default)

1. **Warmup + Cosine Scheduler**: 3 epochs warmup, then cosine decay
2. **Mixed Precision**: Faster training with gradient scaling
3. **Loss Normalization**: Prevents domain bias from batch size differences
4. **Recall Metrics**: Computed every 5 epochs (Recall@1, Recall@5, Recall@10)
5. **EMA Smoothing**: Smoothed loss curves in plots
6. **Gradient Clipping**: Prevents exploding gradients
7. **Logit Clamping**: Prevents overflow in softmax
8. **Proper Eval Mode**: Metrics computed with `model.eval()`

## Resume from Checkpoint

If you want to resume from a previous checkpoint:

```python
cfg = TrainingConfig(
    epochs=15,
    resume_from_checkpoint="/content/drive/MyDrive/UDP Research/weights/direction2_checkpoint_latest.pt",
    # ... other config ...
)
model, history = run_training(cfg)
```

## Customize Training

### Disable Mixed Precision (for debugging)
```python
cfg = TrainingConfig(
    use_amp=False,  # Use FP32 instead
    clamp_logits=False,  # Not needed in FP32
    # ... other config ...
)
```

### Use ReduceLROnPlateau instead of Cosine
```python
cfg = TrainingConfig(
    use_cosine_scheduler=False,  # Use ReduceLROnPlateau
    # ... other config ...
)
```

### Adjust Warmup Epochs
```python
cfg = TrainingConfig(
    warmup_epochs=5,  # More warmup epochs
    # ... other config ...
)
```

### Change Evaluation Interval
```python
cfg = TrainingConfig(
    eval_interval=10,  # Compute recall metrics every 10 epochs
    # ... other config ...
)
```

## What to Expect

### During Training
- Loss should decrease smoothly (no spikes)
- Learning rate will warmup for first 3 epochs, then decay
- Recall metrics will appear every 5 epochs
- Gradient clipping will prevent explosions

### Output Logs
```
[epoch 01 step 0000] road↔build total 0.6258, road↔cell total 0.4354
Epoch 01 complete | road↔build total 0.3307 | road↔cell total 0.2000 | LR: 1.00e-04
  road_building: Recall@1=0.1234, Recall@5=0.4567, Recall@10=0.6789
```

### After Training
- Checkpoint saved to `checkpoint_dir/direction2_checkpoint_final.pt`
- Summary table printed with primitive means and ablation results
- Enhanced plots available via `direction2_eval.plot_learning_curves(history)`

## Verify Fixes Are Working

1. **Check LR Schedule**: Look for warmup in first 3 epochs, then cosine decay
2. **Check Recall Metrics**: Should appear every 5 epochs in logs
3. **Check Stability**: Loss should decrease smoothly without spikes
4. **Check Plots**: Should show 3 subplots (loss, recall, LR) with EMA smoothing

## Troubleshooting

### If training is unstable:
- Lower learning rate: `lr=5e-5`
- Increase warmup: `warmup_epochs=5`
- Disable mixed precision: `use_amp=False`
- Increase gradient clipping: `max_grad_norm=0.5`

### If recall metrics are zero:
- This is normal early in training
- Check if they improve after a few epochs
- Verify `compute_recall_metrics=True` is set

### If plots are missing:
- Install matplotlib: `pip install matplotlib`
- Check if `history` contains recall metrics
- Use `direction2_eval.plot_learning_curves(history, save_path="curves.png")`

## Files Generated

- **Checkpoints**: `direction2_checkpoint_epoch_XXX.pt` (every epoch)
- **Latest**: `direction2_checkpoint_latest.pt` (updated every epoch)
- **Final**: `direction2_checkpoint_final.pt` (at end of training)
- **Exit**: `direction2_checkpoint_exit_epoch_XXX.pt` (on interruption)

## Next Steps

After training, you can:
1. Evaluate with `direction2_eval.run_comprehensive_evaluation()`
2. Run inference with `direction2run.py`
3. Visualize results with `direction2_eval.plot_learning_curves()`

