# How to Run Direction 2 Evaluation

## Quick Answer

**Use `direction2_comprehensive_eval.py` as your main entry point.** It automatically imports fixes and new visualizations from `direction2_eval_fixes.py`.

## Usage

### Option 1: Direct Function Call (Recommended)

```python
from direction2_comprehensive_eval import run_full_evaluation_suite

results = run_full_evaluation_suite(
    checkpoint_path="/path/to/direction2_checkpoint_epoch_015.pt",
    output_dir="./evaluation_results",
    direction1_checkpoint="/path/to/UDPmodel_direction1_finetune_epoch_010.pt",
    direction1_module_path="/path/to/direction1.py",  # Optional
    train_baseline=True,
    baseline_epochs=5,
    run_ablations=True,
)
```

### Option 2: Command Line (if __main__ is set up)

```bash
python direction2_comprehensive_eval.py
```

### Option 3: In Google Colab

```python
# Upload all files to Colab first, then:
from direction2_comprehensive_eval import run_full_evaluation_suite

results = run_full_evaluation_suite(
    checkpoint_path="/content/drive/MyDrive/UDP Research/weights/direction2_checkpoint_epoch_015.pt",
    output_dir="./evaluation_results",
    direction1_checkpoint="/content/drive/MyDrive/UDP Research/weights/UDPmodel_direction1_finetune_epoch_010.pt",
    train_baseline=True,
    run_ablations=True,
)
```

## What Gets Imported Automatically

When you run `direction2_comprehensive_eval.py`, it:

1. **Imports from `direction2_eval.py`**:
   - Core evaluation functions
   - Model classes
   - Data preparation functions

2. **Optionally imports from `direction2_eval_fixes.py`** (if available):
   - Fixed batch/dimension handling
   - New visualizations
   - Improved baseline training

3. **If `direction2_eval_fixes.py` is missing**:
   - Code gracefully falls back to basic functionality
   - You'll get warnings but evaluation will still run

## File Dependencies

```
direction2_comprehensive_eval.py (MAIN - use this)
    ├── imports from → direction2_eval.py
    │   └── (which should import from direction2.py)
    └── optionally imports from → direction2_eval_fixes.py
        └── (helper with fixes and new visualizations)
```

## Output Files

After running, you'll get:

**Tables:**
- `direction2_summary.csv`
- `ablation_table.csv`
- `ablation_comparison.csv`
- `backbone_comparison.csv`

**Plots:**
- `learning_curves.png`
- `primitive_heatmap.png`
- `primitive_evolution.png` (NEW - if fixes available)
- `loss_components.png` (NEW - if fixes available)
- `ablation_heatmap.png` (NEW - if fixes available)
- `retrieval_metrics.png` (NEW - if fixes available)

**Reports:**
- `evaluation_report.md` (NEW - if fixes available)
- `full_evaluation_results.json`

## Troubleshooting

### If you get import errors:

1. **Make sure all files are in the same directory:**
   - `direction2_comprehensive_eval.py`
   - `direction2_eval.py`
   - `direction2_eval_fixes.py` (optional but recommended)
   - `direction2.py` (needed by direction2_eval.py)

2. **In Colab, upload all files to the same directory**

3. **If `direction2_eval_fixes.py` is missing:**
   - Evaluation will still work
   - You just won't get the new visualizations
   - Fixes for batch/dimension mismatches are in `direction2_comprehensive_eval.py` itself

## Summary

✅ **Use**: `direction2_comprehensive_eval.py`  
❌ **Don't use directly**: `direction2_eval_fixes.py` (it's a helper module)  
✅ **Automatic**: Fixes and new visualizations are imported automatically

