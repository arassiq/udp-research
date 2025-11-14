# Comprehensive Evaluation Guide

This guide explains how to run the complete evaluation suite (A through F) for Direction 2.

## Overview

The evaluation suite implements six main components:

- **A. Clean up logs**: Generate summary tables for Direction 1 and Direction 2
- **B. Baselines**: Train and compare "no primitives" baseline models
- **C. Cross-domain evaluation**: Measure cross-domain retrieval accuracy
- **D. Ablation studies**: Test model variants (no primitives, no adapters, no Direction1)
- **E. Plots and figures**: Generate learning curves, heatmaps, and bar charts
- **F. Real-data sanity check**: Compare with plain backbones

## Quick Start

### Run Full Evaluation Suite

```python
from direction2_comprehensive_eval import run_full_evaluation_suite

results = run_full_evaluation_suite(
    checkpoint_path="/path/to/direction2_checkpoint_epoch_015.pt",
    output_dir="./evaluation_results",
    direction1_checkpoint="/path/to/UDPmodel_direction1_finetune_epoch_010.pt",
    direction1_checkpoints=[
        "/path/to/direction1_finetune_epoch_001.pt",
        "/path/to/direction1_finetune_epoch_010.pt",
    ],
    train_baseline=True,
    baseline_epochs=5,
    run_ablations=True,
)
```

### Run Individual Components

#### A. Generate Summary Tables

```python
from direction2_eval import (
    create_direction2_summary_table,
    create_ablation_table,
    plot_learning_curves,
    plot_primitive_heatmap,
)

# Load checkpoint
checkpoint = torch.load("direction2_checkpoint_epoch_015.pt", map_location="cpu", weights_only=False)
history = checkpoint.get("history", [])

# Generate tables
summary_df = create_direction2_summary_table(history)
ablation_df = create_ablation_table(history)

# Save tables
summary_df.to_csv("direction2_summary.csv", index=False)
ablation_df.to_csv("ablation_table.csv", index=False)

# Generate plots
plot_learning_curves(history, save_path="learning_curves.png")
plot_primitive_heatmap(history, save_path="primitive_heatmap.png")
```

#### B. Train Baseline Model

```python
from direction2_eval import train_baseline_model, reconstruct_encoders_from_config, reconstruct_loaders_from_config

# Reconstruct encoders and loaders
road_encoder, building_encoder, cell_encoder = reconstruct_encoders_from_config(config)
road_loader, building_loader, cell_loader = reconstruct_loaders_from_config(config)

# Train baseline
baseline_model, baseline_history = train_baseline_model(
    road_encoder, building_encoder, cell_encoder,
    road_loader, building_loader, cell_loader,
    epochs=5,
    lr=3e-4,
)
```

#### C. Cross-Domain Retrieval

```python
from direction2_eval import cross_domain_retrieval_accuracy

results = cross_domain_retrieval_accuracy(
    model, source_loader, target_loader,
    source_domain, target_domain,
    source_encoder, target_encoder,
    top_k=[1, 5, 10],
)
print(f"Top-1: {results['top_1']:.4f}, Top-5: {results['top_5']:.4f}, Top-10: {results['top_10']:.4f}")
```

#### D. Ablation Studies

```python
from direction2_comprehensive_eval import create_ablation_comparison_table

ablation_df = create_ablation_comparison_table(
    checkpoint_path="direction2_checkpoint_epoch_015.pt",
    output_dir="./evaluation_results",
    direction1_checkpoint="/path/to/direction1_checkpoint.pt",
)
ablation_df.to_csv("ablation_comparison.csv", index=False)
```

#### E. Generate Plots

```python
from direction2_eval import plot_learning_curves, plot_primitive_heatmap, plot_ablation_bars

# Learning curves
plot_learning_curves(history, save_path="learning_curves.png")

# Primitive heatmap
plot_primitive_heatmap(history, save_path="primitive_heatmap.png")

# Ablation bars
plot_ablation_bars(ablation_data, save_path="ablation_bars.png")
```

#### F. Backbone Comparison

```python
from direction2_comprehensive_eval import compare_with_plain_backbones

backbone_df = compare_with_plain_backbones(
    checkpoint_path="direction2_checkpoint_epoch_015.pt",
    output_dir="./evaluation_results",
    direction1_checkpoint="/path/to/direction1_checkpoint.pt",
)
backbone_df.to_csv("backbone_comparison.csv", index=False)
```

## Output Files

The evaluation suite generates the following files:

### Tables
- `direction2_summary.csv`: Summary table with epochs, losses, and top primitives
- `ablation_table.csv`: Ablation table with k=4 vs k=8 comparisons
- `ablation_comparison.csv`: Comprehensive ablation comparison (full, no primitives, no adapters, no Direction1)
- `backbone_comparison.csv`: Comparison with plain backbones
- `direction1_summary.csv`: Direction 1 summary (if checkpoints available)

### Plots
- `learning_curves.png`: Learning curves for Direction 2
- `primitive_heatmap.png`: Heatmap of primitive weights across domains
- `ablation_comparison.png`: Bar chart comparing ablation results
- `direction1_learning_curves.png`: Direction 1 learning curves (if available)

### Results
- `comprehensive_evaluation_results.json`: Complete evaluation results in JSON format
- `full_evaluation_results.json`: All results from the full evaluation suite

## Evaluation Metrics

### Cross-Domain Retrieval
- **Top-k accuracy**: For each source image, rank target images by similarity. Check if the correct match is in the top-k results.

### Ablation Studies
- **Transfer loss**: MSE or cosine similarity between transferred features and target features
- **k=4 vs k=8**: Compare losses when using top-4 primitives vs all 8 primitives

### Task Evaluation
- **Feature quality**: Mean norm, variance, cluster coherence
- **Classification accuracy**: (If labeled data available) Accuracy on domain-specific tasks

## Notes

1. **Direction 1 History**: Direction 1 checkpoints may not include training history. To generate Direction 1 learning curves, modify `direction1.py` to save history in checkpoints.

2. **Baseline Training**: The baseline model training can take several minutes. Adjust `baseline_epochs` to balance speed and accuracy.

3. **Ablation Types**: The ablation studies test:
   - **Full model**: Complete Direction 2 model with all components
   - **No primitives**: Only domain adapters, no primitive aggregation
   - **No adapters**: Direct projection, no domain adapters
   - **No Direction1**: Simple RoadTokenEncoder instead of Direction1RoadEncoder

4. **Dimension Mismatches**: The evaluation handles dimension mismatches by using cosine similarity instead of MSE when feature dimensions don't match.

## Troubleshooting

### Import Errors
If you encounter import errors, ensure that:
- `direction2_eval.py` is in the same directory
- `direction2.py` is accessible (or specify `direction1_module_path`)
- All dependencies are installed (torch, pandas, matplotlib, seaborn)

### Memory Issues
If you encounter memory issues:
- Reduce batch sizes in the data loaders
- Reduce the number of samples used for evaluation
- Use `torch.no_grad()` for inference

### Checkpoint Loading
If checkpoint loading fails:
- Ensure checkpoints are saved with `weights_only=False`
- Check that checkpoint paths are correct
- Verify that checkpoint structure matches expected format
