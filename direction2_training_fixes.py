"""
Training fixes for Direction 2:
1. LR warmup and cosine decay
2. Mixed precision handling
3. Loss normalization by batch count
4. Eval mode for logging
5. Accuracy/recall@k metrics
6. EMA smoothing for plots
7. Proper tensor detachment
8. Normalization guards
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
import math

# ------------------------------------------------------------------
# 1. Learning Rate Scheduler with Warmup and Cosine Decay
# ------------------------------------------------------------------

class WarmupCosineScheduler:
    """Warmup followed by cosine decay."""
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_epochs: int = 3,
        total_epochs: int = 15,
        min_lr: float = 1e-6,
        warmup_start_lr: float = 1e-7,
    ):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        self.warmup_start_lr = warmup_start_lr
        self.base_lrs = [group['lr'] for group in optimizer.param_groups]
        self.current_epoch = 0
        
    def step(self, epoch: Optional[int] = None):
        if epoch is None:
            epoch = self.current_epoch
        self.current_epoch = epoch
        
        if epoch < self.warmup_epochs:
            # Warmup phase: linear increase
            lr_scale = (epoch + 1) / self.warmup_epochs
            warmup_lr = self.warmup_start_lr + (self.base_lrs[0] - self.warmup_start_lr) * lr_scale
            for param_group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
                param_group['lr'] = warmup_lr
        else:
            # Cosine decay phase
            progress = (epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
            cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
            for param_group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
                param_group['lr'] = self.min_lr + (base_lr - self.min_lr) * cosine_decay
        
        return self.optimizer.param_groups[0]['lr']
    
    def get_last_lr(self):
        return [group['lr'] for group in self.optimizer.param_groups]


# ------------------------------------------------------------------
# 2. Mixed Precision Training with Gradient Clipping
# ------------------------------------------------------------------

def training_step_with_amp(
    model: nn.Module,
    optim: torch.optim.Optimizer,
    scaler: Optional[torch.cuda.amp.GradScaler],
    batch_a: "BatchBundle",
    batch_b: "BatchBundle",
    lambda_cycle: float = 1.0,
    lambda_prim: float = 0.5,
    primitive_scaling: Optional[Dict[str, float]] = None,
    ablation_sizes: Optional[List[int]] = None,
    use_amp: bool = True,
    max_grad_norm: float = 1.0,
    clamp_logits: bool = True,
    clamp_value: float = 10.0,
) -> Dict[str, float]:
    """
    Training step with mixed precision and gradient clipping.
    
    Args:
        clamp_logits: Whether to clamp logits to prevent overflow
        clamp_value: Maximum absolute value for logits
    """
    model.train()
    optim.zero_grad(set_to_none=True)
    
    # Use autocast for mixed precision
    with torch.cuda.amp.autocast(enabled=use_amp):
        out_a = model.forward_domain(batch_a.domain, batch_a.feats, mask=batch_a.mask)
        out_b = model.forward_domain(batch_b.domain, batch_b.feats, mask=batch_b.mask)
        
        # Clamp logits to prevent overflow
        if clamp_logits:
            out_a["primitive_logits"] = torch.clamp(out_a["primitive_logits"], -clamp_value, clamp_value)
            out_b["primitive_logits"] = torch.clamp(out_b["primitive_logits"], -clamp_value, clamp_value)
        
        scale_a = primitive_scaling.get(batch_a.domain, 1.0) if primitive_scaling else 1.0
        scale_b = primitive_scaling.get(batch_b.domain, 1.0) if primitive_scaling else 1.0
        
        # Primitive consistency losses
        from direction2 import primitive_consistency_loss, cycle_consistency_loss, compute_primitive_means, compute_effective_count, truncate_logits, PRIMITIVE_LIST
        
        loss_prim_a = primitive_consistency_loss(
            out_a["primitive_logits"], batch_a.primitive_targets, batch_a.mask, scale=scale_a
        ) if batch_a.primitive_targets is not None else torch.tensor(0.0, device=batch_a.feats.device)
        loss_prim_b = primitive_consistency_loss(
            out_b["primitive_logits"], batch_b.primitive_targets, batch_b.mask, scale=scale_b
        ) if batch_b.primitive_targets is not None else torch.tensor(0.0, device=batch_b.feats.device)
        
        # Cycle consistency losses (detach to avoid double backward)
        transfer_ab = model.transfer(batch_a.domain, batch_b.domain, batch_a.feats.detach(), mask=batch_a.mask)
        transfer_ab = {k: (v.detach() if isinstance(v, torch.Tensor) else v) for k, v in transfer_ab.items()}
        transfer_ba = model.transfer(batch_b.domain, batch_a.domain, batch_b.feats.detach(), mask=batch_b.mask)
        transfer_ba = {k: (v.detach() if isinstance(v, torch.Tensor) else v) for k, v in transfer_ba.items()}
        
        cycle_a = cycle_consistency_loss(
            batch_a.feats.detach(),
            transfer_ba["target_reconstruction"].detach(),
            mask=batch_a.mask,
            target_mask=batch_b.mask,
        )
        cycle_b = cycle_consistency_loss(
            batch_b.feats.detach(),
            transfer_ab["target_reconstruction"].detach(),
            mask=batch_b.mask,
            target_mask=batch_a.mask,
        )
        
        loss_cycle = cycle_a + cycle_b
        
        # Normalize losses by batch size to prevent domain domination
        batch_size_a = batch_a.feats.size(0)
        batch_size_b = batch_b.feats.size(0)
        total_batch_size = batch_size_a + batch_size_b
        
        # Weight losses by batch size
        normalized_loss_prim_a = loss_prim_a * (batch_size_a / total_batch_size)
        normalized_loss_prim_b = loss_prim_b * (batch_size_b / total_batch_size)
        normalized_loss_cycle = loss_cycle  # Already averaged
        
        total_loss = lambda_prim * (normalized_loss_prim_a + normalized_loss_prim_b) + lambda_cycle * normalized_loss_cycle
    
    # Backward with gradient scaling
    if scaler is not None and use_amp:
        scaler.scale(total_loss).backward()
        # Gradient clipping
        scaler.unscale_(optim)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        scaler.step(optim)
        scaler.update()
    else:
        total_loss.backward()
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optim.step()
    
    # Compute metrics (detach before converting to float)
    means_a = compute_primitive_means(out_a["primitive_logits"].detach(), batch_a.mask, scale_a)
    means_b = compute_primitive_means(out_b["primitive_logits"].detach(), batch_b.mask, scale_b)
    
    subset_totals: Dict[int, float] = {}
    if ablation_sizes:
        with torch.no_grad():
            for k in ablation_sizes:
                if k >= len(PRIMITIVE_LIST):
                    subset_totals[k] = float((lambda_cycle * loss_cycle + lambda_prim * (loss_prim_a + loss_prim_b)).detach())
                else:
                    trunc_a = truncate_logits(out_a["primitive_logits"].detach(), k)
                    trunc_b = truncate_logits(out_b["primitive_logits"].detach(), k)
                    loss_a_k = primitive_consistency_loss(trunc_a, batch_a.primitive_targets, batch_a.mask, scale=scale_a) \
                        if batch_a.primitive_targets is not None else torch.tensor(0.0, device=batch_a.feats.device)
                    loss_b_k = primitive_consistency_loss(trunc_b, batch_b.primitive_targets, batch_b.mask, scale=scale_b) \
                        if batch_b.primitive_targets is not None else torch.tensor(0.0, device=batch_b.feats.device)
                    subset_totals[k] = float((lambda_cycle * loss_cycle + lambda_prim * (loss_a_k + loss_b_k)).detach())
    
    return {
        "total": float(total_loss.detach().cpu().item()),
        "cycle": float(loss_cycle.detach().cpu().item()),
        "prim_a": float(loss_prim_a.detach().cpu().item()),
        "prim_b": float(loss_prim_b.detach().cpu().item()),
        "primitive_means": {
            batch_a.domain: {k: float(v) for k, v in means_a.items()},
            batch_b.domain: {k: float(v) for k, v in means_b.items()},
        },
        "primitive_effective": {
            batch_a.domain: float(compute_effective_count(means_a)),
            batch_b.domain: float(compute_effective_count(means_b)),
        },
        "subset_totals": subset_totals,
        "batch_size_a": batch_size_a,
        "batch_size_b": batch_size_b,
    }


# ------------------------------------------------------------------
# 3. Evaluation Metrics (Accuracy/Recall@k)
# ------------------------------------------------------------------

def compute_retrieval_metrics(
    source_features: torch.Tensor,
    target_features: torch.Tensor,
    k_values: List[int] = [1, 5, 10],
) -> Dict[str, float]:
    """
    Compute retrieval metrics (Recall@k).
    
    Args:
        source_features: [N_source, d] source feature vectors
        target_features: [N_target, d] target feature vectors
        k_values: List of k values for Recall@k
    
    Returns:
        Dictionary with recall@k for each k
    """
    # Normalize features
    source_features = F.normalize(source_features, p=2, dim=1)
    target_features = F.normalize(target_features, p=2, dim=1)
    
    # Compute similarity matrix
    similarity = torch.mm(source_features, target_features.t())  # [N_source, N_target]
    
    # For each source, find closest targets
    _, indices = torch.topk(similarity, max(k_values), dim=1)  # [N_source, max_k]
    
    results = {}
    n_source = source_features.size(0)
    n_target = target_features.size(0)
    
    for k in k_values:
        if k > n_target:
            results[f"recall@{k}"] = 1.0  # All targets are in top-k
        else:
            # Check if correct match is in top-k (assuming paired data: i-th source matches i-th target)
            correct = 0
            for i in range(min(n_source, n_target)):
                if i in indices[i, :k].cpu().numpy():
                    correct += 1
            results[f"recall@{k}"] = correct / min(n_source, n_target)
    
    return results


def evaluate_model_metrics(
    model: nn.Module,
    dataloader_a,
    dataloader_b,
    domain_a: str,
    domain_b: str,
    encoder_a,
    encoder_b,
    device: torch.device,
    max_samples: int = 50,
) -> Dict[str, float]:
    """
    Evaluate model with accuracy/recall metrics.
    
    Returns:
        Dictionary with loss, recall@k metrics
    """
    model.eval()
    
    from direction2 import prepare_road_batch, prepare_image_batch
    
    source_features = []
    target_features = []
    source_count = 0
    target_count = 0
    
    with torch.no_grad():
        # Extract source features
        for batch_raw in dataloader_a:
            if source_count >= max_samples:
                break
            if domain_a == "road":
                batch = prepare_road_batch(batch_raw, encoder_a)
            else:
                batch = prepare_image_batch(batch_raw, encoder_a, domain_a)
            
            outputs = model.forward_domain(domain_a, batch.tokens, mask=batch.mask)
            feat_vec = outputs["primitive_tokens"].mean(dim=1)  # [B, d_primitive]
            source_features.append(feat_vec.cpu())
            source_count += feat_vec.size(0)
        
        # Extract target features
        for batch_raw in dataloader_b:
            if target_count >= max_samples:
                break
            if domain_b == "road":
                batch = prepare_road_batch(batch_raw, encoder_b)
            else:
                batch = prepare_image_batch(batch_raw, encoder_b, domain_b)
            
            outputs = model.forward_domain(domain_b, batch.tokens, mask=batch.mask)
            feat_vec = outputs["primitive_tokens"].mean(dim=1)
            target_features.append(feat_vec.cpu())
            target_count += feat_vec.size(0)
    
    if not source_features or not target_features:
        return {"error": "No features extracted"}
    
    source_features = torch.cat(source_features, dim=0)
    target_features = torch.cat(target_features, dim=0)
    
    # Compute retrieval metrics
    metrics = compute_retrieval_metrics(source_features, target_features, k_values=[1, 5, 10])
    
    return metrics


# ------------------------------------------------------------------
# 4. EMA Smoothing for Plots
# ------------------------------------------------------------------

def ema_smooth(values: List[float], beta: float = 0.9) -> List[float]:
    """
    Exponential moving average smoothing.
    
    Args:
        values: List of values to smooth
        beta: Smoothing factor (higher = more smoothing)
    
    Returns:
        Smoothed values
    """
    if not values:
        return []
    
    smoothed = [values[0]]
    for v in values[1:]:
        smoothed.append(beta * smoothed[-1] + (1 - beta) * v)
    
    return smoothed


def compute_mean_std_over_seeds(
    histories: List[List[Dict]],
    metric_key: str,
) -> Tuple[List[float], List[float]]:
    """
    Compute mean and std over multiple seeds.
    
    Args:
        histories: List of histories from different seeds
        metric_key: Key to extract from history (e.g., "road_build.total")
    
    Returns:
        (means, stds) lists
    """
    # Find maximum epoch across all histories
    max_epoch = max(len(h) for h in histories)
    
    means = []
    stds = []
    
    for epoch_idx in range(max_epoch):
        epoch_values = []
        for history in histories:
            if epoch_idx < len(history):
                # Navigate nested dict: "road_build.total" -> history[epoch_idx]["road_build"]["total"]
                keys = metric_key.split(".")
                value = history[epoch_idx]
                for key in keys:
                    if isinstance(value, dict) and key in value:
                        value = value[key]
                    else:
                        value = None
                        break
                if value is not None:
                    epoch_values.append(float(value))
        
        if epoch_values:
            means.append(float(np.mean(epoch_values)))
            stds.append(float(np.std(epoch_values)))
        else:
            means.append(0.0)
            stds.append(0.0)
    
    return means, stds


# ------------------------------------------------------------------
# 5. Enhanced Plotting with Metrics and EMA
# ------------------------------------------------------------------

def plot_learning_curves_with_metrics(
    history: List[Dict],
    recall_metrics: Optional[Dict[str, Dict[str, float]]] = None,
    save_path: Optional[str] = None,
    ema_beta: float = 0.9,
    show_std: bool = False,
    histories_multiseed: Optional[List[List[Dict]]] = None,
):
    """
    Plot learning curves with loss and recall metrics.
    
    Args:
        history: Training history
        recall_metrics: Dictionary with recall@k metrics per epoch
        ema_beta: EMA smoothing factor
        show_std: Whether to show std deviation (requires histories_multiseed)
        histories_multiseed: List of histories from multiple seeds
    """
    import matplotlib.pyplot as plt
    
    epochs = [h["epoch"] for h in history]
    rb_totals = [h.get("road_build", {}).get("total", 0.0) for h in history]
    rc_totals = [h.get("road_cell", {}).get("total", 0.0) for h in history]
    bc_totals = [h.get("build_cell", {}).get("total", 0.0) if h.get("build_cell") else None for h in history]
    
    # Apply EMA smoothing
    rb_smooth = ema_smooth(rb_totals, beta=ema_beta)
    rc_smooth = ema_smooth(rc_totals, beta=ema_beta)
    bc_smooth = ema_smooth([x for x in bc_totals if x is not None], beta=ema_beta) if any(bc_totals) else []
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: Loss curves
    ax1 = axes[0, 0]
    ax1.plot(epochs, rb_totals, label="road↔build (raw)", alpha=0.3, color="blue")
    ax1.plot(epochs, rb_smooth, label="road↔build (EMA)", color="blue", linewidth=2)
    ax1.plot(epochs, rc_totals, label="road↔cell (raw)", alpha=0.3, color="green")
    ax1.plot(epochs, rc_smooth, label="road↔cell (EMA)", color="green", linewidth=2)
    if bc_smooth:
        bc_epochs = [e for e, x in zip(epochs, bc_totals) if x is not None]
        ax1.plot(bc_epochs, [x for x in bc_totals if x is not None], label="build↔cell (raw)", alpha=0.3, color="red")
        ax1.plot(bc_epochs, bc_smooth, label="build↔cell (EMA)", color="red", linewidth=2)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Total Loss")
    ax1.set_title("Learning Curves (Loss)")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Recall@1
    ax2 = axes[0, 1]
    if recall_metrics:
        for pair, metrics in recall_metrics.items():
            if "recall@1" in metrics:
                recall_values = [metrics.get("recall@1", 0.0) for _ in epochs]  # Simplified - should track per epoch
                ax2.plot(epochs, recall_values, label=f"{pair} Recall@1", marker="o")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Recall@1")
    ax2.set_title("Retrieval Accuracy (Recall@1)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Recall@5
    ax3 = axes[1, 0]
    if recall_metrics:
        for pair, metrics in recall_metrics.items():
            if "recall@5" in metrics:
                recall_values = [metrics.get("recall@5", 0.0) for _ in epochs]
                ax3.plot(epochs, recall_values, label=f"{pair} Recall@5", marker="s")
    ax3.set_xlabel("Epoch")
    ax3.set_ylabel("Recall@5")
    ax3.set_title("Retrieval Accuracy (Recall@5)")
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Mean ± Std (if multiseed)
    ax4 = axes[1, 1]
    if histories_multiseed and show_std:
        rb_means, rb_stds = compute_mean_std_over_seeds(histories_multiseed, "road_build.total")
        rc_means, rc_stds = compute_mean_std_over_seeds(histories_multiseed, "road_cell.total")
        
        ax4.plot(range(len(rb_means)), rb_means, label="road↔build (mean)", color="blue")
        ax4.fill_between(range(len(rb_means)), 
                         [m - s for m, s in zip(rb_means, rb_stds)],
                         [m + s for m, s in zip(rb_means, rb_stds)],
                         alpha=0.3, color="blue")
        ax4.plot(range(len(rc_means)), rc_means, label="road↔cell (mean)", color="green")
        ax4.fill_between(range(len(rc_means)),
                         [m - s for m, s in zip(rc_means, rc_stds)],
                         [m + s for m, s in zip(rc_means, rc_stds)],
                         alpha=0.3, color="green")
        ax4.set_xlabel("Epoch")
        ax4.set_ylabel("Total Loss")
        ax4.set_title("Mean ± Std over Seeds")
        ax4.legend()
        ax4.grid(True, alpha=0.3)
    else:
        ax4.text(0.5, 0.5, "No multiseed data", ha="center", va="center", transform=ax4.transAxes)
        ax4.set_title("Mean ± Std over Seeds")
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"✓ Saved enhanced learning curves to {save_path}")
    plt.close()


# ------------------------------------------------------------------
# 6. Normalization Guards
# ------------------------------------------------------------------

def safe_normalize(tensor: torch.Tensor, p: float = 2, dim: int = 1, eps: float = 1e-8) -> torch.Tensor:
    """
    Safe normalization with epsilon guard.
    
    Args:
        tensor: Input tensor
        p: Norm order
        dim: Dimension to normalize over
        eps: Epsilon for numerical stability
    
    Returns:
        Normalized tensor
    """
    norm = tensor.norm(p=p, dim=dim, keepdim=True)
    # Guard against division by zero
    norm = torch.clamp(norm, min=eps)
    return tensor / norm


def safe_softmax(logits: torch.Tensor, dim: int = -1, temperature: float = 1.0, eps: float = 1e-8) -> torch.Tensor:
    """
    Safe softmax with temperature and epsilon guard.
    
    Args:
        logits: Input logits
        dim: Dimension to apply softmax over
        temperature: Temperature parameter
        eps: Epsilon for numerical stability
    
    Returns:
        Softmax probabilities
    """
    # Clamp logits to prevent overflow
    logits = torch.clamp(logits / temperature, min=-50, max=50)
    exp_logits = torch.exp(logits - logits.max(dim=dim, keepdim=True)[0])
    probs = exp_logits / (exp_logits.sum(dim=dim, keepdim=True) + eps)
    return probs


# ------------------------------------------------------------------
# 7. Enhanced Training Config
# ------------------------------------------------------------------

@dataclass
class EnhancedTrainingConfig:
    """Enhanced training configuration with all fixes."""
    # Existing config fields
    ade_root: str = "/content/drive/MyDrive/UDP Research/Data/2/ADEChallengeData2016/images/training"
    bbbc_root: str = "/content/drive/MyDrive/UDP Research/Data/2/BBBC021_v1_images_Week10_40111"
    road_image_root: Optional[str] = None
    direction1_checkpoint: Optional[str] = None
    direction1_module_path: Optional[str] = None
    road_image_size: int = 256
    road_synthetic_count: int = 2048
    road_batch_size: int = 8
    building_batch_size: int = 4
    cell_batch_size: int = 4
    epochs: int = 15
    lambda_cycle: float = 1.0
    lambda_prim: float = 0.5
    lr: float = 1e-4  # Lowered from 3e-4
    weight_decay: float = 1e-2
    log_interval: int = 25
    train_build_cell: bool = True
    primitive_scaling: Dict[str, float] = field(default_factory=lambda: {"road": 1.0, "building": 1.0, "cell": 1.0})
    primitive_ablation_sizes: List[int] = field(default_factory=lambda: [4, 8])
    checkpoint_dir: Optional[str] = None
    checkpoint_prefix: str = "direction2_checkpoint"
    save_every_n_epochs: int = 1
    resume_from_checkpoint: Optional[str] = None
    
    # New fields for fixes
    warmup_epochs: int = 3
    min_lr: float = 1e-6
    use_amp: bool = True  # Mixed precision
    max_grad_norm: float = 1.0
    clamp_logits: bool = True
    clamp_value: float = 10.0
    eval_interval: int = 5  # Evaluate metrics every N epochs
    ema_beta: float = 0.9  # EMA smoothing factor
    compute_recall_metrics: bool = True  # Whether to compute recall@k
    normalize_loss_by_batch: bool = True  # Normalize loss by batch size


if __name__ == "__main__":
    print("Training fixes module loaded successfully!")
    print("Use these functions to improve training stability and metrics.")

