# Training Fixes Summary

This document summarizes all the training improvements implemented to address stability and evaluation issues.

## 1. Learning Rate Scheduling

### Warmup + Cosine Decay
- **Problem**: LR too high / no warmup causing training instability
- **Solution**: Added `WarmupCosineScheduler` with:
  - Linear warmup for first 3 epochs
  - Cosine decay for remaining epochs
  - Configurable via `use_cosine_scheduler=True` in `TrainingConfig`
- **Default**: 3 warmup epochs, cosine decay to `min_lr=1e-6`

### Lowered Base LR
- **Changed**: `lr: float = 1e-4` (was `3e-4`)
- **Reason**: More stable training, especially with warmup

## 2. Mixed Precision Training

### Gradient Scaling
- **Problem**: Mixed precision instabilities
- **Solution**: 
  - Added `GradScaler` with `use_amp=True` (default)
  - Gradient clipping with `max_grad_norm=1.0`
  - Logit clamping with `clamp_value=10.0` to prevent overflow
- **Can disable**: Set `use_amp=False` for FP32 training

### Logit Clamping
- **Problem**: Overflow in softmax when logits are too large
- **Solution**: 
  - Clamp logits to `[-clamp_value, clamp_value]` before softmax
  - Default: `clamp_value=10.0`
  - Configurable via `clamp_logits=True` and `clamp_value`

## 3. Loss Normalization

### Batch Size Normalization
- **Problem**: Domains with different batch sizes dominate loss
- **Solution**: 
  - Normalize primitive losses by batch size: `loss_a * (batch_size_a / total_batch_size)`
  - Prevents larger batches from dominating
  - Configurable via `normalize_loss_by_batch=True` (default)

## 4. Eval Mode for Logging

### Proper Evaluation
- **Problem**: Dropout/BN updates during metric computation
- **Solution**: 
  - Use `model.eval()` when computing recall metrics
  - Use `torch.no_grad()` context manager
  - Switch back to `model.train()` after evaluation
- **Implementation**: Recall metrics computed every `eval_interval` epochs (default: 5)

## 5. Accuracy/Recall Metrics

### Retrieval Metrics
- **Problem**: Reviewers care about accuracy/recall more than raw loss
- **Solution**: 
  - Added `cross_domain_retrieval_accuracy` function
  - Computes Recall@1, Recall@5, Recall@10
  - Logged in history and plotted alongside loss
- **Implementation**: 
  - Computed every `eval_interval` epochs
  - Limited to `max_samples=20` for speed
  - Stored in `history[epoch]["recall_metrics"]`

## 6. EMA Smoothing

### Plot Smoothing
- **Problem**: Noisy loss curves
- **Solution**: 
  - Exponential Moving Average (EMA) with `beta=0.9`
  - Plots show both raw and smoothed curves
  - Configurable via `ema_beta` parameter
- **Implementation**: 
  - Applied to loss curves in `plot_learning_curves`
  - Shows both raw (alpha=0.3) and smoothed (linewidth=2) curves

## 7. Tensor Detachment

### Proper Detachment
- **Problem**: Values not detached before conversion to float
- **Solution**: 
  - All metrics use `.detach().cpu().item()` or `.detach().cpu().numpy()`
  - Primitive means converted to float dict: `{k: float(v) for k, v in means.items()}`
  - Losses detached before conversion: `float(loss.detach().cpu().item())`

## 8. Normalization Guards

### Division by Zero Protection
- **Problem**: Division by max when max==0 → all zeros
- **Solution**: 
  - Added `eps=1e-8` parameter to normalization functions
  - Use `.clamp(min=eps)` instead of `.clamp(min=1.0)`
  - Safe softmax: subtract max before exp, guard denominator
- **Functions Updated**:
  - `_token_mean`: Added `eps` parameter
  - `aggregate_primitive_probs`: Added safe softmax with max subtraction

## 9. Enhanced Plots

### Multi-Panel Plots
- **Added**: 
  - Loss curves with EMA smoothing
  - Recall@1 metrics
  - Learning rate schedule (log scale)
- **Implementation**: 
  - `plot_learning_curves` now creates 3 subplots
  - Shows raw and smoothed curves
  - Includes recall metrics if available

## 10. Learning Rate Logging

### LR Tracking
- **Added**: Learning rate logged in history
- **Implementation**: 
  - `history[epoch]["learning_rate"]` stores current LR
  - Plotted in separate subplot
  - Logged in epoch summary

## Configuration

All fixes are configurable via `TrainingConfig`:

```python
@dataclass
class TrainingConfig:
    # ... existing fields ...
    
    # New fields for training stability
    warmup_epochs: int = 3
    min_lr: float = 1e-6
    use_amp: bool = True  # Mixed precision
    max_grad_norm: float = 1.0
    clamp_logits: bool = True
    clamp_value: float = 10.0
    normalize_loss_by_batch: bool = True
    compute_recall_metrics: bool = True
    eval_interval: int = 5
    use_cosine_scheduler: bool = True
```

## Usage

### Enable All Fixes (Recommended)
```python
config = TrainingConfig(
    lr=1e-4,  # Lowered LR
    warmup_epochs=3,
    use_amp=True,
    use_cosine_scheduler=True,
    normalize_loss_by_batch=True,
    compute_recall_metrics=True,
    eval_interval=5,
    clamp_logits=True,
    clamp_value=10.0,
    max_grad_norm=1.0,
)
```

### Disable Mixed Precision (for debugging)
```python
config = TrainingConfig(
    use_amp=False,  # Use FP32
    clamp_logits=False,  # No clamping needed in FP32
)
```

### Disable Cosine Scheduler (use ReduceLROnPlateau)
```python
config = TrainingConfig(
    use_cosine_scheduler=False,  # Use ReduceLROnPlateau
)
```

## Expected Improvements

1. **Training Stability**: Lower LR + warmup + gradient clipping → more stable training
2. **Better Metrics**: Recall@k metrics show actual model performance
3. **Cleaner Plots**: EMA smoothing makes trends more visible
4. **Proper Evaluation**: Eval mode ensures metrics are accurate
5. **No Domain Bias**: Batch normalization prevents larger batches from dominating

## Testing

To verify fixes are working:

1. **Check LR schedule**: Look for warmup phase in first 3 epochs, then cosine decay
2. **Check recall metrics**: Should appear every 5 epochs in logs and history
3. **Check plots**: Should show 3 subplots (loss, recall, LR)
4. **Check stability**: Loss should decrease smoothly without spikes
5. **Check normalization**: Losses should be balanced across domains

## Notes

- **Mixed Precision**: May cause slight numerical differences, but should be stable with clamping
- **Recall Metrics**: Computed on subset of data for speed (20 samples per domain)
- **EMA Smoothing**: Beta=0.9 provides good balance between smoothing and responsiveness
- **Normalization Guards**: Epsilon=1e-8 prevents division by zero while maintaining precision

