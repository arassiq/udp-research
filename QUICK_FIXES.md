# Quick Fixes for Training Output

## Install Pandas for Summary Tables

To see the formatted training summary tables, install pandas:

```bash
pip install pandas
```

Or in Colab:
```python
!pip install pandas
```

## View Training Results

After training completes, you can:

### 1. View Summary Tables
```python
from direction2_eval import create_direction2_summary_table, create_ablation_table
import pandas as pd

# Load history from checkpoint
import torch
checkpoint = torch.load("/content/drive/MyDrive/UDP Research/weights/direction2_checkpoint_final.pt", map_location="cpu", weights_only=False)
history = checkpoint["history"]

# Create tables
summary_df = create_direction2_summary_table(history)
ablation_df = create_ablation_table(history)

print("\nDirection 2 Summary:")
print(summary_df.to_string())

print("\nAblation Results (k=4 vs k=8):")
print(ablation_df.to_string())
```

### 2. Plot Learning Curves
```python
from direction2_eval import plot_learning_curves

plot_learning_curves(history, save_path="learning_curves.png", ema_beta=0.9, show_recall=True)
```

### 3. Run Full Evaluation
```python
from direction2_eval import run_comprehensive_evaluation

results = run_comprehensive_evaluation(
    checkpoint_path="/content/drive/MyDrive/UDP Research/weights/direction2_checkpoint_final.pt",
    output_dir="./evaluation_results",
    direction1_checkpoint="/content/drive/MyDrive/UDP Research/weights/UDPmodel_direction1_finetune_epoch_010.pt",
    train_baseline=True,
    run_ablations=True,
)
```

## Training Results Analysis

From your output, I can see:

### Loss Trends
- **road↔build**: Started at 0.8116, ended at 0.6839 (↓ 15.7%)
- **road↔cell**: Started at 0.6773, ended at 0.5779 (↓ 14.7%)
- **build↔cell**: Started at 0.6411, ended at ~0.63 (stable)

### Primitive Usage
- Effective primitive counts: ~5.9-7.9 (out of 8)
- Top primitives vary by domain:
  - **Road**: orientation, spatial, flow
  - **Building**: boundary, functional, symmetry
  - **Cell**: scale, temporal, spatial

### Ablation Studies
- k=4 vs k=8 losses show that using all 8 primitives is better
- Example: road↔build k=4: 1.459 vs k=8: 0.664

### Learning Rate
- Started warmup phase (LR: 6.67e-05)
- Will continue warming up for 2 more epochs, then cosine decay

## Next Steps

1. **Run more epochs**: Increase `epochs=15` in config for full training
2. **Check recall metrics**: Will appear every 5 epochs
3. **Evaluate**: Run comprehensive evaluation after training
4. **Visualize**: Generate plots with EMA smoothing

