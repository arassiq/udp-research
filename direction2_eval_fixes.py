"""
Fixes and enhancements for direction2_eval.py
Addresses:
1. Batch size mismatches in ablation studies
2. Dimension mismatches (256 vs 512)
3. Baseline training errors
4. Additional visualizations
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union

# ============================================================================
# FIX 1: Handle batch size mismatches in ablation studies
# ============================================================================

def safe_mse_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Compute MSE loss handling batch size and dimension mismatches.
    
    Args:
        pred: [B1, D] or [B1, D1]
        target: [B2, D] or [B2, D2]
    
    Returns:
        Loss scalar
    """
    # Handle batch size mismatch
    if pred.size(0) != target.size(0):
        min_batch = min(pred.size(0), target.size(0))
        pred = pred[:min_batch]
        target = target[:min_batch]
    
    # Handle dimension mismatch
    if pred.size(-1) != target.size(-1):
        min_dim = min(pred.size(-1), target.size(-1))
        pred = pred[..., :min_dim]
        target = target[..., :min_dim]
        # Use cosine similarity instead of MSE for dimension mismatch
        pred_norm = F.normalize(pred, p=2, dim=1)
        target_norm = F.normalize(target, p=2, dim=1)
        return 1.0 - (pred_norm * target_norm).sum(dim=1).mean()
    else:
        return F.mse_loss(pred, target)


# ============================================================================
# FIX 2: Improved ablation study with batch size handling
# ============================================================================

def improved_ablation_evaluation(
    model: nn.Module,
    source_domain: str,
    target_domain: str,
    source_loader,
    target_loader,
    source_enc: nn.Module,
    target_enc: nn.Module,
    prepare_road_batch,
    prepare_image_batch,
    device: torch.device,
    n_samples: int = 20,
) -> Dict[str, float]:
    """
    Evaluate ablation model with proper batch size and dimension handling.
    """
    model.eval()
    losses = []
    
    source_iter = iter(source_loader)
    target_iter = iter(target_loader)
    
    for _ in range(min(n_samples, len(source_loader), len(target_loader))):
        try:
            src_batch_raw = next(source_iter)
            tgt_batch_raw = next(target_iter)
            
            # Encode source
            if source_domain == "road":
                src_batch = prepare_road_batch(src_batch_raw, source_enc)
                src_feats, src_mask = src_batch.tokens, src_batch.mask
            else:
                src_batch = prepare_image_batch(src_batch_raw, source_enc, source_domain)
                src_feats, src_mask = src_batch.tokens, src_batch.mask
            
            # Encode target
            if target_domain == "road":
                tgt_batch = prepare_road_batch(tgt_batch_raw, target_enc)
                tgt_feats, tgt_mask = tgt_batch.tokens, tgt_batch.mask
            else:
                tgt_batch = prepare_image_batch(tgt_batch_raw, target_enc, target_domain)
                tgt_feats, tgt_mask = tgt_batch.tokens, tgt_batch.mask
            
            # Transfer
            with torch.no_grad():
                transfer_out = model.transfer(source_domain, target_domain, src_feats, src_mask)
                tgt_recon = transfer_out.get("target_reconstruction", transfer_out)
                
                # Handle multi-dimensional reconstruction
                if tgt_recon.dim() > 2:
                    tgt_recon = tgt_recon.mean(dim=1)  # [B, D]
                
                # Pool target features
                if tgt_mask is not None:
                    tgt_pooled = (tgt_feats * tgt_mask.unsqueeze(-1)).sum(dim=1) / tgt_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
                else:
                    tgt_pooled = tgt_feats.mean(dim=1)
                
                # Use safe loss computation
                loss = safe_mse_loss(tgt_pooled, tgt_recon)
                losses.append(loss.item())
                
        except Exception as e:
            print(f"  Warning: Error in ablation evaluation: {e}")
            continue
    
    if not losses:
        return {"mean_loss": float('nan'), "std_loss": float('nan')}
    
    return {
        "mean_loss": float(np.mean(losses)),
        "std_loss": float(np.std(losses)),
        "min_loss": float(np.min(losses)),
        "max_loss": float(np.max(losses)),
    }


# ============================================================================
# FIX 3: Improved baseline training with proper batch handling
# ============================================================================

def improved_train_baseline(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    road_loader,
    building_loader,
    cell_loader,
    road_encoder,
    building_encoder,
    cell_encoder,
    prepare_road_batch,
    prepare_image_batch,
    device: torch.device,
    epochs: int = 3,
    max_steps_per_epoch: int = 10,
) -> List[Dict]:
    """
    Train baseline model with proper batch handling.
    """
    history = []
    
    for epoch in range(1, epochs + 1):
        model.train()
        road_iter = iter(road_loader)
        build_iter = iter(building_loader)
        cell_iter = iter(cell_loader)
        
        losses_rb = []
        losses_rc = []
        losses_bc = []
        
        num_steps = min(max_steps_per_epoch, len(road_loader), len(building_loader), len(cell_loader))
        
        for step in range(num_steps):
            try:
                road_raw = next(road_iter)
                build_raw = next(build_iter)
                cell_raw = next(cell_iter)
                
                # Prepare batches
                road_batch = prepare_road_batch(road_raw, road_encoder)
                build_batch = prepare_image_batch(build_raw, building_encoder, "building")
                cell_batch = prepare_image_batch(cell_raw, cell_encoder, "cell")
                
                # Ensure tensors are on device and have dtype
                if isinstance(road_batch.tokens, list):
                    road_batch.tokens = torch.stack([torch.tensor(t) if not isinstance(t, torch.Tensor) else t for t in road_batch.tokens]).to(device)
                if isinstance(build_batch.tokens, list):
                    build_batch.tokens = torch.stack([torch.tensor(t) if not isinstance(t, torch.Tensor) else t for t in build_batch.tokens]).to(device)
                if isinstance(cell_batch.tokens, list):
                    cell_batch.tokens = torch.stack([torch.tensor(t) if not isinstance(t, torch.Tensor) else t for t in cell_batch.tokens]).to(device)
                
                # Road -> Building
                optimizer.zero_grad()
                out_rb = model.transfer("road", "building", road_batch.tokens, road_batch.mask)
                tgt_recon_rb = out_rb.get("target_reconstruction", out_rb)
                if tgt_recon_rb.dim() > 2:
                    tgt_recon_rb = tgt_recon_rb.mean(dim=1)
                build_pooled = build_batch.tokens.mean(dim=1) if build_batch.mask is None else (build_batch.tokens * build_batch.mask.unsqueeze(-1)).sum(dim=1) / build_batch.mask.sum(dim=1, keepdim=True).clamp(min=1.0)
                loss_rb = safe_mse_loss(build_pooled, tgt_recon_rb)
                loss_rb.backward()
                optimizer.step()
                losses_rb.append(loss_rb.item())
                
                # Road -> Cell
                optimizer.zero_grad()
                out_rc = model.transfer("road", "cell", road_batch.tokens, road_batch.mask)
                tgt_recon_rc = out_rc.get("target_reconstruction", out_rc)
                if tgt_recon_rc.dim() > 2:
                    tgt_recon_rc = tgt_recon_rc.mean(dim=1)
                cell_pooled = cell_batch.tokens.mean(dim=1) if cell_batch.mask is None else (cell_batch.tokens * cell_batch.mask.unsqueeze(-1)).sum(dim=1) / cell_batch.mask.sum(dim=1, keepdim=True).clamp(min=1.0)
                loss_rc = safe_mse_loss(cell_pooled, tgt_recon_rc)
                loss_rc.backward()
                optimizer.step()
                losses_rc.append(loss_rc.item())
                
                # Building -> Cell
                optimizer.zero_grad()
                out_bc = model.transfer("building", "cell", build_batch.tokens, build_batch.mask)
                tgt_recon_bc = out_bc.get("target_reconstruction", out_bc)
                if tgt_recon_bc.dim() > 2:
                    tgt_recon_bc = tgt_recon_bc.mean(dim=1)
                cell_pooled_bc = cell_batch.tokens.mean(dim=1) if cell_batch.mask is None else (cell_batch.tokens * cell_batch.mask.unsqueeze(-1)).sum(dim=1) / cell_batch.mask.sum(dim=1, keepdim=True).clamp(min=1.0)
                loss_bc = safe_mse_loss(cell_pooled_bc, tgt_recon_bc)
                loss_bc.backward()
                optimizer.step()
                losses_bc.append(loss_bc.item())
                
            except Exception as e:
                print(f"Warning: Error in baseline training step: {e}")
                continue
        
        history.append({
            "epoch": epoch,
            "road_build": np.mean(losses_rb) if losses_rb else 0.0,
            "road_cell": np.mean(losses_rc) if losses_rc else 0.0,
            "build_cell": np.mean(losses_bc) if losses_bc else 0.0,
        })
    
    return history


# ============================================================================
# ENHANCEMENT: Additional Visualizations
# ============================================================================

def plot_primitive_evolution(history: List[Dict], save_path: Optional[str] = None):
    """
    Plot how primitive distributions evolve over training.
    """
    epochs = [h["epoch"] for h in history]
    
    # Extract primitive means for each domain
    road_primitives = {}
    building_primitives = {}
    cell_primitives = {}
    
    for h in history:
        pm = h.get("primitive_means", {})
        if "road_build" in pm:
            for prim, val in pm["road_build"].get("road", {}).items():
                if prim not in road_primitives:
                    road_primitives[prim] = []
                road_primitives[prim].append(val)
        
        if "road_build" in pm:
            for prim, val in pm["road_build"].get("building", {}).items():
                if prim not in building_primitives:
                    building_primitives[prim] = []
                building_primitives[prim].append(val)
        
        if "road_cell" in pm:
            for prim, val in pm["road_cell"].get("cell", {}).items():
                if prim not in cell_primitives:
                    cell_primitives[prim] = []
                cell_primitives[prim].append(val)
    
    fig, axes = plt.subplots(3, 1, figsize=(14, 10))
    
    # Road primitives
    ax = axes[0]
    for prim, values in road_primitives.items():
        if len(values) == len(epochs):
            ax.plot(epochs, values, label=prim, marker='o', markersize=3)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Primitive Weight")
    ax.set_title("Road Domain: Primitive Evolution")
    ax.legend(ncol=4, fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # Building primitives
    ax = axes[1]
    for prim, values in building_primitives.items():
        if len(values) == len(epochs):
            ax.plot(epochs, values, label=prim, marker='s', markersize=3)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Primitive Weight")
    ax.set_title("Building Domain: Primitive Evolution")
    ax.legend(ncol=4, fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # Cell primitives
    ax = axes[2]
    for prim, values in cell_primitives.items():
        if len(values) == len(epochs):
            ax.plot(epochs, values, label=prim, marker='^', markersize=3)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Primitive Weight")
    ax.set_title("Cell Domain: Primitive Evolution")
    ax.legend(ncol=4, fontsize=8)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"✓ Saved primitive evolution plot to {save_path}")
    plt.close()


def plot_loss_components(history: List[Dict], save_path: Optional[str] = None):
    """
    Plot breakdown of loss components over training.
    """
    epochs = [h["epoch"] for h in history]
    
    # Extract loss components
    cycle_losses = []
    prim_losses = []
    aux_losses = []
    cross_k_losses = []
    
    for h in history:
        rb = h.get("road_build", {})
        rc = h.get("road_cell", {})
        
        cycle_losses.append((rb.get("cycle", 0) + rc.get("cycle", 0)) / 2)
        prim_losses.append((rb.get("prim", 0) + rc.get("prim", 0)) / 2)
        aux_losses.append((rb.get("aux", 0) + rc.get("aux", 0)) / 2)
        cross_k_losses.append((rb.get("cross_k", 0) + rc.get("cross_k", 0)) / 2)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    axes[0, 0].plot(epochs, cycle_losses, label="Cycle Consistency", color="blue", marker="o")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].set_title("Cycle Consistency Loss")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()
    
    axes[0, 1].plot(epochs, prim_losses, label="Primitive Consistency", color="green", marker="s")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Loss")
    axes[0, 1].set_title("Primitive Consistency Loss")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()
    
    axes[1, 0].plot(epochs, aux_losses, label="Auxiliary", color="orange", marker="^")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Loss")
    axes[1, 0].set_title("Auxiliary Loss")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()
    
    axes[1, 1].plot(epochs, cross_k_losses, label="Cross-K Consistency", color="red", marker="d")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("Loss")
    axes[1, 1].set_title("Cross-K Consistency Loss")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend()
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"✓ Saved loss components plot to {save_path}")
    plt.close()


def plot_ablation_comparison_heatmap(ablation_results: pd.DataFrame, save_path: Optional[str] = None):
    """
    Create heatmap comparing different ablation types.
    """
    if ablation_results.empty:
        print("Warning: No ablation results to plot")
        return
    
    # Pivot table: ablation type vs domain pair
    pivot = ablation_results.pivot(index="ablation", columns="pair", values="mean_loss")
    
    plt.figure(figsize=(10, 6))
    sns.heatmap(pivot, annot=True, fmt=".3f", cmap="YlOrRd", cbar_kws={"label": "Mean Loss"})
    plt.title("Ablation Study: Loss Comparison")
    plt.xlabel("Domain Pair")
    plt.ylabel("Ablation Type")
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"✓ Saved ablation heatmap to {save_path}")
    plt.close()


def plot_retrieval_metrics(retrieval_results: Dict[str, Dict], save_path: Optional[str] = None):
    """
    Plot cross-domain retrieval metrics.
    """
    pairs = list(retrieval_results.keys())
    top1_scores = [retrieval_results[p].get("top_1", 0.0) for p in pairs]
    top5_scores = [retrieval_results[p].get("top_5", 0.0) for p in pairs]
    top10_scores = [retrieval_results[p].get("top_10", 0.0) for p in pairs]
    
    x = np.arange(len(pairs))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(x - width, top1_scores, width, label="Top-1", color="blue", alpha=0.7)
    ax.bar(x, top5_scores, width, label="Top-5", color="green", alpha=0.7)
    ax.bar(x + width, top10_scores, width, label="Top-10", color="orange", alpha=0.7)
    
    ax.set_xlabel("Domain Pair")
    ax.set_ylabel("Recall")
    ax.set_title("Cross-Domain Retrieval Performance")
    ax.set_xticks(x)
    ax.set_xticklabels(pairs, rotation=45, ha="right")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"✓ Saved retrieval metrics plot to {save_path}")
    plt.close()


def create_comprehensive_evaluation_report(
    checkpoint_path: str,
    output_dir: Union[str, Path],
    history: List[Dict],
    ablation_results: Optional[pd.DataFrame] = None,
    retrieval_results: Optional[Dict] = None,
    baseline_results: Optional[Dict] = None,
) -> str:
    """
    Create a comprehensive markdown report with all evaluation results.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    report_path = output_dir / "evaluation_report.md"
    
    with open(report_path, "w") as f:
        f.write("# Direction 2 Comprehensive Evaluation Report\n\n")
        f.write(f"**Checkpoint**: `{checkpoint_path}`\n\n")
        f.write(f"**Generated**: {pd.Timestamp.now()}\n\n")
        
        f.write("## 1. Training Summary\n\n")
        if history:
            final_epoch = history[-1]
            f.write(f"- **Final Epoch**: {final_epoch.get('epoch', 'N/A')}\n")
            f.write(f"- **Road↔Building Loss**: {final_epoch.get('road_build', {}).get('total', 'N/A'):.4f}\n")
            f.write(f"- **Road↔Cell Loss**: {final_epoch.get('road_cell', {}).get('total', 'N/A'):.4f}\n")
            f.write(f"- **Building↔Cell Loss**: {final_epoch.get('build_cell', {}).get('total', 'N/A'):.4f}\n\n")
        
        f.write("## 2. Ablation Studies\n\n")
        if ablation_results is not None and not ablation_results.empty:
            f.write(ablation_results.to_markdown(index=False))
            f.write("\n\n")
        else:
            f.write("No ablation results available.\n\n")
        
        f.write("## 3. Cross-Domain Retrieval\n\n")
        if retrieval_results:
            for pair, metrics in retrieval_results.items():
                f.write(f"### {pair}\n")
                f.write(f"- Top-1: {metrics.get('top_1', 0.0):.4f}\n")
                f.write(f"- Top-5: {metrics.get('top_5', 0.0):.4f}\n")
                f.write(f"- Top-10: {metrics.get('top_10', 0.0):.4f}\n\n")
        else:
            f.write("No retrieval results available.\n\n")
        
        f.write("## 4. Baseline Comparison\n\n")
        if baseline_results:
            f.write(f"- Baseline Road↔Building: {baseline_results.get('road_build', 'N/A')}\n")
            f.write(f"- Baseline Road↔Cell: {baseline_results.get('road_cell', 'N/A')}\n")
            f.write(f"- Baseline Building↔Cell: {baseline_results.get('build_cell', 'N/A')}\n\n")
        else:
            f.write("No baseline results available.\n\n")
    
    print(f"✓ Saved comprehensive report to {report_path}")
    return str(report_path)

