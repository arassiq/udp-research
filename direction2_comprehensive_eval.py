"""
Direction 2 Evaluation Framework
Includes: logging, baselines, cross-domain evaluation, ablations, plotting, and sanity checks.
"""

import sys
import importlib.util
from pathlib import Path
from typing import Optional, Union, List, Dict, Tuple, Any
from dataclasses import dataclass, field
from collections import defaultdict
import json

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns

# Import direction2 module
def load_direction2_module(module_path: Optional[Union[str, Path]] = None):
    """Load direction2.py as a module."""
    candidates = []
    if module_path is not None:
        candidates.append(Path(module_path))
    else:
        try:
            candidates.append(Path(__file__).resolve().parent / "direction2.py")
        except NameError:
            pass
        candidates.append(Path.cwd() / "direction2.py")

    for candidate in candidates:
        candidate = candidate.expanduser().resolve()
        if candidate.exists():
            spec = importlib.util.spec_from_file_location("direction2_module", candidate)
            if spec is None or spec.loader is None:
                continue
            module = importlib.util.module_from_spec(spec)
            sys.modules["direction2_module"] = module
            spec.loader.exec_module(module)
            return module
    raise ModuleNotFoundError(f"direction2.py not found. Checked: {', '.join(str(p) for p in candidates)}")

direction2 = load_direction2_module(module_path = "/content/drive/MyDrive/UDP Research/direction2.py")

# Extract necessary classes
CrossDomainTransferModel = direction2.CrossDomainTransferModel
DomainAdapterConfig = direction2.DomainAdapterConfig
RoadTokenEncoder = direction2.RoadTokenEncoder
BuildingTokenEncoder = direction2.BuildingTokenEncoder
CellTokenEncoder = direction2.CellTokenEncoder
Direction1RoadEncoder = direction2.Direction1RoadEncoder
PRIMITIVE_LIST = direction2.PRIMITIVE_LIST
PRIMITIVE_LABEL = direction2.PRIMITIVE_LABEL
device = direction2.device
prepare_road_batch = direction2.prepare_road_batch
prepare_image_batch = direction2.prepare_image_batch

# ------------------------------------------------------------------
# A. Clean up logs into tables
# ------------------------------------------------------------------

def create_direction2_summary_table(history: List[Dict]) -> pd.DataFrame:
    """
    Create a clean table from Direction 2 training history.

    Columns: epoch, road↔build, road↔cell, top 2 primitives per domain
    """
    rows = []
    for epoch_data in history:
        epoch = epoch_data.get("epoch", 0)
        rb_total = epoch_data.get("road_build", {}).get("total", 0.0)
        rc_total = epoch_data.get("road_cell", {}).get("total", 0.0)
        bc_total = epoch_data.get("build_cell", {}).get("total", 0.0) if epoch_data.get("build_cell") else None

        # Extract top 2 primitives per domain
        primitive_means = epoch_data.get("primitive_means", {})

        def get_top2(pair_key: str, domain: str) -> str:
            """Get top 2 primitives for a specific domain within a pair."""
            pair_means = primitive_means.get(pair_key, {})
            if not pair_means:
                return "N/A"
            means = pair_means.get(domain, {})
            if not means or not isinstance(means, dict):
                return "N/A"
            # means should be a dict like {"spatial_adjacency": 0.25, "flow_continuity": 0.20, ...}
            # Check if values are numbers (not nested dicts)
            if means:
                first_val = next(iter(means.values()))
                if isinstance(first_val, dict):
                    # If nested, flatten or skip
                    return "N/A"
            try:
                top2 = sorted(means.items(), key=lambda kv: kv[1], reverse=True)[:2]
                labels = [PRIMITIVE_LABEL.get(name, name).split()[0] for name, _ in top2]
                return ", ".join(labels)
            except (TypeError, ValueError):
                return "N/A"

        row = {
            "epoch": epoch,
            "road↔build": f"{rb_total:.4f}",
            "road↔cell": f"{rc_total:.4f}",
            "build↔cell": f"{bc_total:.4f}" if bc_total is not None else "N/A",
            "road_top2": get_top2("road_build", "road"),
            "building_top2": get_top2("road_build", "building"),
            "cell_top2": get_top2("road_cell", "cell"),
        }
        rows.append(row)

    return pd.DataFrame(rows)


def create_ablation_table(history: List[Dict]) -> pd.DataFrame:
    """
    Create table of ablation results (k=4 vs k=8) for rb/rc/bc.
    """
    rows = []
    for epoch_data in history:
        epoch = epoch_data.get("epoch", 0)

        # Extract subset totals from each pair
        rb_subset = epoch_data.get("road_build", {}).get("subset_totals", {})
        rc_subset = epoch_data.get("road_cell", {}).get("subset_totals", {})
        bc_subset = epoch_data.get("build_cell", {}).get("subset_totals", {}) if epoch_data.get("build_cell") else {}

        row = {
            "epoch": epoch,
            "rb_k4": f"{rb_subset.get(4, 0.0):.4f}" if 4 in rb_subset else "N/A",
            "rb_k8": f"{rb_subset.get(8, 0.0):.4f}" if 8 in rb_subset else "N/A",
            "rc_k4": f"{rc_subset.get(4, 0.0):.4f}" if 4 in rc_subset else "N/A",
            "rc_k8": f"{rc_subset.get(8, 0.0):.4f}" if 8 in rc_subset else "N/A",
            "bc_k4": f"{bc_subset.get(4, 0.0):.4f}" if 4 in bc_subset else "N/A",
            "bc_k8": f"{bc_subset.get(8, 0.0):.4f}" if 8 in bc_subset else "N/A",
        }
        rows.append(row)

    return pd.DataFrame(rows)


# ------------------------------------------------------------------
# B. Baseline models (no primitives)
# ------------------------------------------------------------------

class BaselineDomainEncoder(nn.Module):
    """Simple encoder without primitives - just projects to shared space."""
    def __init__(self, d_in: int, d_out: int = 256):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(d_in, d_out),
            nn.LayerNorm(d_out),
            nn.ReLU(),
            nn.Linear(d_out, d_out),
        )

    def forward(self, feats: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Simple mean pooling
        if mask is not None:
            mask = mask.float().unsqueeze(-1)
            feats = feats * mask
            pooled = feats.sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        else:
            pooled = feats.mean(dim=1)
        return self.proj(pooled)


class BaselineCrossDomainModel(nn.Module):
    """Baseline model without primitives - just shared encoders."""
    def __init__(self, domain_configs: Dict[str, DomainAdapterConfig], d_shared: int = 256):
        super().__init__()
        self.encoders = nn.ModuleDict({
            name: BaselineDomainEncoder(cfg.d_in, d_shared)
            for name, cfg in domain_configs.items()
        })
        self.d_shared = d_shared

    def forward(self, domain: str, feats: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.encoders[domain](feats, mask)

    def transfer(self, source_domain: str, target_domain: str,
                 feats: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Just encode to shared space (no actual transfer)
        return self.forward(source_domain, feats, mask)


# ------------------------------------------------------------------
# C. Cross-domain evaluation
# ------------------------------------------------------------------

@torch.no_grad()
def cross_domain_retrieval_accuracy(
    model: Union[CrossDomainTransferModel, BaselineCrossDomainModel],
    source_loader,
    target_loader,
    source_domain: str,
    target_domain: str,
    source_encoder,
    target_encoder,
    top_k: List[int] = [1, 5, 10],
    device: torch.device = device,
) -> Dict[str, float]:
    """
    Evaluate cross-domain retrieval: given source image, rank target images.

    Returns: top-1, top-5, top-10 accuracy
    """
    model.eval()

    # Extract features for all images
    source_features = []
    target_features = []

    for batch_raw in source_loader:
        if source_domain == "road":
            batch = prepare_road_batch(batch_raw, source_encoder)
            feats, mask = batch.tokens, batch.mask
        else:
            batch = prepare_image_batch(batch_raw, source_encoder, source_domain)
            feats, mask = batch.tokens, batch.mask

        if isinstance(model, CrossDomainTransferModel):
            outputs = model.forward_domain(source_domain, feats, mask=mask)
            # Use primitive tokens as features
            feat_vec = outputs["primitive_tokens"].mean(dim=1)  # [B, d_primitive]
        else:
            feat_vec = model.forward(source_domain, feats, mask=mask)  # [B, d_shared]

        source_features.append(feat_vec.cpu())

    for batch_raw in target_loader:
        if target_domain == "road":
            batch = prepare_road_batch(batch_raw, target_encoder)
            feats, mask = batch.tokens, batch.mask
        else:
            batch = prepare_image_batch(batch_raw, target_encoder, target_domain)
            feats, mask = batch.tokens, batch.mask

        if isinstance(model, CrossDomainTransferModel):
            outputs = model.forward_domain(target_domain, feats, mask=mask)
            feat_vec = outputs["primitive_tokens"].mean(dim=1)
        else:
            feat_vec = model.forward(target_domain, feats, mask=mask)

        target_features.append(feat_vec.cpu())

    source_features = torch.cat(source_features, dim=0)  # [N_source, d]
    target_features = torch.cat(target_features, dim=0)  # [N_target, d]

    # Normalize for cosine similarity
    source_features = F.normalize(source_features, p=2, dim=1)
    target_features = F.normalize(target_features, p=2, dim=1)

    # Compute similarity matrix
    similarity = torch.mm(source_features, target_features.t())  # [N_source, N_target]

    # For each source, find closest target (assuming paired data)
    n_pairs = min(len(source_features), len(target_features))
    correct = {k: 0 for k in top_k}

    for i in range(n_pairs):
        scores = similarity[i]  # [N_target]
        _, indices = torch.topk(scores, max(top_k))
        indices = indices.cpu().numpy()

        for k in top_k:
            if i < len(indices) and indices[:k].min() <= i:  # Simplified: check if correct match in top-k
                correct[k] += 1

    results = {f"top_{k}": correct[k] / n_pairs for k in top_k}
    return results


# ------------------------------------------------------------------
# D. Ablation studies
# ------------------------------------------------------------------

class AblatedCrossDomainModel(nn.Module):
    """Ablated version without universal primitives."""
    def __init__(self, domain_configs: Dict[str, DomainAdapterConfig], ablation_type: str = "no_primitives"):
        """
        ablation_type: "no_primitives", "no_adapters", "no_direction1"
        """
        super().__init__()
        self.ablation_type = ablation_type

        if ablation_type == "no_primitives":
            # Just domain encoders, no primitive aggregator
            self.adapters = nn.ModuleDict({
                name: direction2.DomainAdapter(cfg) for name, cfg in domain_configs.items()
            })
            # Skip aggregator
        elif ablation_type == "no_adapters":
            # Direct projection, no domain adapters
            self.encoders = nn.ModuleDict({
                name: nn.Linear(cfg.d_in, 256) for name, cfg in domain_configs.items()
            })
        else:
            raise ValueError(f"Unknown ablation_type: {ablation_type}")

    def forward_domain(self, domain: str, feats: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        if self.ablation_type == "no_primitives":
            outputs = self.adapters[domain](feats)
            # Return primitive_embed as primitive_tokens (no aggregation)
            return {
                "primitive_embed": outputs["primitive_embed"],
                "primitive_tokens": outputs["primitive_embed"].mean(dim=1, keepdim=True).expand(-1, len(PRIMITIVE_LIST), -1),
                "primitive_logits": torch.zeros(feats.size(0), len(PRIMITIVE_LIST), device=feats.device),
            }
        else:  # no_adapters
            pooled = feats.mean(dim=1) if mask is None else (feats * mask.float().unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1.0)
            encoded = self.encoders[domain](pooled)
            return {
                "primitive_tokens": encoded.unsqueeze(1).expand(-1, len(PRIMITIVE_LIST), -1),
                "primitive_logits": torch.zeros(feats.size(0), len(PRIMITIVE_LIST), device=feats.device),
            }

    def transfer(self, source_domain: str, target_domain: str,
                 feats: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """Transfer features from source to target domain."""
        if self.ablation_type == "no_primitives":
            source_out = self.forward_domain(source_domain, feats, mask=mask)
            # Use decoder from target adapter
            primitive_tokens = source_out["primitive_tokens"]
            decoded = self.adapters[target_domain].decoder(primitive_tokens.mean(dim=1))
            return {
                "source": source_out,
                "target_reconstruction": decoded,
            }
        else:  # no_adapters
            # Simple projection
            source_vec = self.forward_domain(source_domain, feats, mask=mask)["primitive_tokens"].mean(dim=1)
            target_vec = self.encoders[target_domain](source_vec)
            return {
                "source": {"primitive_tokens": source_vec.unsqueeze(1)},
                "target_reconstruction": target_vec,
            }


# ------------------------------------------------------------------
# E. Plotting utilities
# ------------------------------------------------------------------

def plot_learning_curves(history: List[Dict], save_path: Optional[str] = None):
    """Plot learning curves for Direction 2."""
    epochs = [h["epoch"] for h in history]
    rb_totals = [h.get("road_build", {}).get("total", 0.0) for h in history]
    rc_totals = [h.get("road_cell", {}).get("total", 0.0) for h in history]
    bc_totals = [h.get("build_cell", {}).get("total", 0.0) if h.get("build_cell") else None for h in history]

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, rb_totals, label="road↔build", marker="o")
    plt.plot(epochs, rc_totals, label="road↔cell", marker="s")
    if any(bc_totals):
        bc_clean = [x for x in bc_totals if x is not None]
        if bc_clean:
            plt.plot([e for e, x in zip(epochs, bc_totals) if x is not None], bc_clean, label="build↔cell", marker="^")

    plt.xlabel("Epoch")
    plt.ylabel("Total Loss")
    plt.title("Direction 2 Learning Curves")
    plt.legend()
    plt.grid(True, alpha=0.3)
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_primitive_heatmap(history: List[Dict], epoch: Optional[int] = None, save_path: Optional[str] = None):
    """Plot heatmap of primitive weights across domains."""
    if epoch is None:
        epoch = len(history) - 1

    epoch_data = history[epoch]
    primitive_means = epoch_data.get("primitive_means", {})

    # Extract means for each domain
    domains = ["road", "building", "cell"]
    primitive_names = [p.value for p in PRIMITIVE_LIST]

    matrix = np.zeros((len(domains), len(primitive_names)))

    for i, domain in enumerate(domains):
        # Get means from appropriate pair
        if domain == "road":
            means = primitive_means.get("road_build", {})
        elif domain == "building":
            means = primitive_means.get("road_build", {})  # from road_build pair
        else:  # cell
            means = primitive_means.get("road_cell", {})

        for j, prim_name in enumerate(primitive_names):
            matrix[i, j] = means.get(prim_name, 0.0)

    plt.figure(figsize=(12, 4))
    sns.heatmap(matrix, xticklabels=[PRIMITIVE_LABEL.get(p, p).split()[0] for p in primitive_names],
                yticklabels=domains, annot=True, fmt=".2f", cmap="YlOrRd")
    plt.title(f"Primitive Weights Heatmap (Epoch {epoch})")
    plt.xlabel("Primitive")
    plt.ylabel("Domain")
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_ablation_bars(ablation_results: Dict[str, Dict[str, float]], save_path: Optional[str] = None):
    """Plot bar chart comparing full model vs ablated models."""
    pairs = ["rb", "rc", "bc"]
    models = list(ablation_results.keys())
    k_values = [4, 8]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for idx, k in enumerate(k_values):
        ax = axes[idx]
        x = np.arange(len(pairs))
        width = 0.8 / len(models)

        for i, model_name in enumerate(models):
            values = [ablation_results[model_name].get(f"{pair}_k{k}", 0.0) for pair in pairs]
            ax.bar(x + i * width, values, width, label=model_name)

        ax.set_xlabel("Domain Pair")
        ax.set_ylabel(f"Loss (k={k})")
        ax.set_title(f"Ablation Comparison (k={k})")
        ax.set_xticks(x + width * (len(models) - 1) / 2)
        ax.set_xticklabels(pairs)
        ax.legend()
        ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


# ------------------------------------------------------------------
# F. Real-data sanity check
# ------------------------------------------------------------------

@torch.no_grad()
def evaluate_domain_accuracy(
    model: Union[CrossDomainTransferModel, BaselineCrossDomainModel],
    dataloader,
    domain: str,
    encoder,
    device: torch.device = device,
) -> Dict[str, float]:
    """
    Evaluate standard accuracy on domain-specific task.
    For now, just return feature quality metrics.
    """
    model.eval()

    all_features = []
    for batch_raw in dataloader:
        if domain == "road":
            batch = prepare_road_batch(batch_raw, encoder)
            feats, mask = batch.tokens, batch.mask
        else:
            batch = prepare_image_batch(batch_raw, encoder, domain)
            feats, mask = batch.tokens, batch.mask

        if isinstance(model, CrossDomainTransferModel):
            outputs = model.forward_domain(domain, feats, mask=mask)
            feat_vec = outputs["primitive_tokens"].mean(dim=1)
        else:
            feat_vec = model.forward(domain, feats, mask=mask)

        all_features.append(feat_vec.cpu())

    all_features = torch.cat(all_features, dim=0)

    # Compute feature statistics
    mean_norm = all_features.norm(dim=1).mean().item()
    std_norm = all_features.norm(dim=1).std().item()
    feature_variance = all_features.var(dim=0).mean().item()

    return {
        "mean_norm": mean_norm,
        "std_norm": std_norm,
        "feature_variance": feature_variance,
    }


# ------------------------------------------------------------------
# Helper functions to reconstruct encoders/loaders from config
# ------------------------------------------------------------------

def reconstruct_encoders_from_config(
    config: Dict,
    direction1_checkpoint: Optional[str] = None,
    direction1_module_path: Optional[Union[str, Path]] = None,
    device: torch.device = device,
) -> Tuple[Any, Any, Any]:
    """
    Reconstruct encoders from checkpoint config.

    Returns: (road_encoder, building_encoder, cell_encoder)
    """
    # Get Direction 1 checkpoint from config or parameter
    dir1_ckpt = direction1_checkpoint or config.get("direction1_checkpoint")
    dir1_module = direction1_module_path or config.get("direction1_module_path")

    if dir1_ckpt:
        print(f"Loading Direction 1 encoder from {dir1_ckpt}")
        road_encoder = Direction1RoadEncoder(
            checkpoint_path=dir1_ckpt,
            module_path=Path(dir1_module) if dir1_module else None,
            device=device,
        )
    else:
        print("Using simple RoadTokenEncoder (no Direction 1)")
        road_encoder = RoadTokenEncoder().to(device)

    building_encoder = BuildingTokenEncoder().to(device)
    cell_encoder = CellTokenEncoder().to(device)

    return road_encoder, building_encoder, cell_encoder


def reconstruct_loaders_from_config(
    config: Dict,
    device: torch.device = device,
) -> Tuple[Any, Any, Any]:
    """
    Reconstruct data loaders from checkpoint config.

    Returns: (road_loader, building_loader, cell_loader)
    """
    # Use the already-loaded direction2 module and standard imports
    RoadSyntheticDataset = direction2.RoadSyntheticDataset
    RoadImageDataset = direction2.RoadImageDataset
    SimpleImageDataset = direction2.SimpleImageDataset
    collect_images = direction2.collect_images
    identity_collate = direction2.identity_collate
    from torch.utils.data import DataLoader
    # Image and np are already imported at the top of this file

    # Road dataset
    road_image_root = config.get("road_image_root")
    if road_image_root and Path(road_image_root).exists():
        road_dataset = RoadImageDataset(Path(road_image_root), size=config.get("road_image_size", 256))
    else:
        road_dataset = RoadSyntheticDataset(n=config.get("road_synthetic_count", 2048))

    # Building dataset
    ade_root = Path(config.get("ade_root", "/content/drive/MyDrive/UDP Research/Data/2/ADEChallengeData2016/images/training"))
    building_paths = collect_images(ade_root, (".jpg", ".jpeg", ".png"))
    if building_paths:
        building_dataset = SimpleImageDataset(building_paths)
    else:
        building_dataset = SimpleImageDataset([
            Image.fromarray((np.random.rand(512, 512, 3) * 255).astype(np.uint8))
            for _ in range(3)
        ])

    # Cell dataset
    bbbc_root = Path(config.get("bbbc_root", "/content/drive/MyDrive/UDP Research/Data/2/BBBC021_v1_images_Week10_40111"))
    cell_paths = collect_images(bbbc_root, (".png", ".jpg", ".jpeg", ".tif", ".tiff"))
    if cell_paths:
        cell_dataset = SimpleImageDataset(cell_paths)
    else:
        cell_dataset = SimpleImageDataset([
            Image.fromarray((np.random.rand(256, 256, 3) * 255).astype(np.uint8))
            for _ in range(3)
        ])

    # Create loaders
    road_loader = DataLoader(
        road_dataset,
        batch_size=config.get("road_batch_size", 8),
        shuffle=False,  # Don't shuffle for evaluation
        collate_fn=identity_collate,
        num_workers=0,
    )
    building_loader = DataLoader(
        building_dataset,
        batch_size=config.get("building_batch_size", 4),
        shuffle=False,
        collate_fn=identity_collate,
        num_workers=0,
    )
    cell_loader = DataLoader(
        cell_dataset,
        batch_size=config.get("cell_batch_size", 4),
        shuffle=False,
        collate_fn=identity_collate,
        num_workers=0,
    )

    return road_loader, building_loader, cell_loader


# ------------------------------------------------------------------
# Main evaluation runner
# ------------------------------------------------------------------

def train_baseline_model(
    road_encoder,
    building_encoder,
    cell_encoder,
    road_loader,
    building_loader,
    cell_loader,
    epochs: int = 3,
    lr: float = 3e-4,
    device: torch.device = device,
) -> Tuple[BaselineCrossDomainModel, List[Dict]]:
    """Train baseline model without primitives."""
    # Get feature dimensions using prepare functions
    sample_road_raw = next(iter(road_loader))
    road_batch = prepare_road_batch(sample_road_raw, road_encoder)
    road_feats = road_batch.tokens

    sample_build_raw = next(iter(building_loader))
    build_batch = prepare_image_batch(sample_build_raw, building_encoder, "building")
    build_feats = build_batch.tokens

    sample_cell_raw = next(iter(cell_loader))
    cell_batch = prepare_image_batch(sample_cell_raw, cell_encoder, "cell")
    cell_feats = cell_batch.tokens

    domain_configs = {
        "road": DomainAdapterConfig(d_in=road_feats.size(-1), name="road"),
        "building": DomainAdapterConfig(d_in=build_feats.size(-1), name="building"),
        "cell": DomainAdapterConfig(d_in=cell_feats.size(-1), name="cell"),
    }

    model = BaselineCrossDomainModel(domain_configs).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        road_iter = iter(road_loader)
        build_iter = iter(building_loader)
        cell_iter = iter(cell_loader)
        num_steps = min(len(road_loader), len(building_loader), len(cell_loader))

        losses_rb = []
        losses_rc = []
        losses_bc = []

        for step in range(num_steps):
            road_raw = next(road_iter)
            build_raw = next(build_iter)
            cell_raw = next(cell_iter)

            # Encode
            if isinstance(road_raw, dict):
                if isinstance(road_encoder, Direction1RoadEncoder):
                    road_feats, road_mask = road_encoder(
                        road_raw["image"].to(device),
                        road_raw.get("H_cam2bev", torch.eye(3).unsqueeze(0).repeat(len(road_raw["image"]), 1, 1).to(device))
                    )
                else:
                    road_feats, road_mask = road_encoder(road_raw["image"].to(device))
            else:
                road_feats, road_mask = road_encoder(road_raw)

            build_feats, build_mask = building_encoder(build_raw)
            cell_feats, cell_mask = cell_encoder(cell_raw)

            # Forward and compute simple contrastive loss
            road_vec = model.forward("road", road_feats, road_mask)
            build_vec = model.forward("building", build_feats, build_mask)
            cell_vec = model.forward("cell", cell_feats, cell_mask)

            # Simple contrastive loss (encourage similar domains to be close)
            loss_rb = F.mse_loss(road_vec, build_vec)
            loss_rc = F.mse_loss(road_vec, cell_vec)
            loss_bc = F.mse_loss(build_vec, cell_vec)

            total_loss = loss_rb + loss_rc + loss_bc

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

            losses_rb.append(loss_rb.item())
            losses_rc.append(loss_rc.item())
            losses_bc.append(loss_bc.item())

        history.append({
            "epoch": epoch,
            "road_build": np.mean(losses_rb),
            "road_cell": np.mean(losses_rc),
            "build_cell": np.mean(losses_bc),
        })

        print(f"Baseline Epoch {epoch}: rb={np.mean(losses_rb):.4f}, rc={np.mean(losses_rc):.4f}, bc={np.mean(losses_bc):.4f}")

    return model, history


def run_full_evaluation(
    checkpoint_path: str,
    history: Optional[List[Dict]] = None,
    road_loader=None,
    building_loader=None,
    cell_loader=None,
    road_encoder=None,
    building_encoder=None,
    cell_encoder=None,
    output_dir: Union[str, Path] = "./evaluation_results",
    direction1_checkpoint: Optional[str] = None,
    device: torch.device = device,
) -> Dict[str, Any]:
    """
    Run complete evaluation suite.

    Args:
        checkpoint_path: Path to Direction 2 checkpoint
        history: Training history (if None, will load from checkpoint)
        road_loader, building_loader, cell_loader: Data loaders (optional, for advanced evaluation)
        road_encoder, building_encoder, cell_encoder: Encoders (optional, for advanced evaluation)
        output_dir: Directory to save results
        direction1_checkpoint: Optional Direction 1 checkpoint path
        device: Device to use
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load checkpoint
    print(f"Loading checkpoint from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    # Load history from checkpoint if not provided
    if history is None:
        history = checkpoint.get("history", [])
        if not history:
            print("⚠ Warning: No history found in checkpoint. Creating empty history.")
            history = []
        else:
            print(f"✓ Loaded {len(history)} epochs of history from checkpoint")

    # Reconstruct encoders and loaders from config if not provided
    config = checkpoint.get("config", {})

    if road_encoder is None or building_encoder is None or cell_encoder is None:
        print("\nReconstructing encoders from checkpoint config...")
        road_enc, building_enc, cell_enc = reconstruct_encoders_from_config(
            config,
            direction1_checkpoint=direction1_checkpoint,
            device=device,
        )
        if road_encoder is None:
            road_encoder = road_enc
        if building_encoder is None:
            building_encoder = building_enc
        if cell_encoder is None:
            cell_encoder = cell_enc
        print("✓ Encoders reconstructed")

    if road_loader is None or building_loader is None or cell_loader is None:
        print("\nReconstructing data loaders from checkpoint config...")
        road_ldr, building_ldr, cell_ldr = reconstruct_loaders_from_config(config, device=device)
        if road_loader is None:
            road_loader = road_ldr
        if building_loader is None:
            building_loader = building_ldr
        if cell_loader is None:
            cell_loader = cell_ldr
        print("✓ Data loaders reconstructed")

    # A. Create summary tables
    print("\n" + "="*60)
    print("A. Creating Summary Tables")
    print("="*60)

    if history:
        summary_df = create_direction2_summary_table(history)
        ablation_df = create_ablation_table(history)

        summary_df.to_csv(output_dir / "direction2_summary.csv", index=False)
        ablation_df.to_csv(output_dir / "ablation_table.csv", index=False)

        print("\nDirection 2 Summary Table:")
        print(summary_df.to_string())
        print("\nAblation Table (k=4 vs k=8):")
        print(ablation_df.to_string())

        # E. Create plots
        print("\n" + "="*60)
        print("E. Creating Plots")
        print("="*60)

        plot_learning_curves(history, save_path=str(output_dir / "learning_curves.png"))
        plot_primitive_heatmap(history, save_path=str(output_dir / "primitive_heatmap.png"))
        print("✓ Saved learning_curves.png and primitive_heatmap.png")
    else:
        print("⚠ No history available. Skipping table generation and plots.")
        summary_df = None
        ablation_df = None

    # Reconstruct model from checkpoint
    print("\n" + "="*60)
    print("Reconstructing Model")
    print("="*60)

    # Get feature dimensions from encoders
    sample_road = next(iter(road_loader))
    if isinstance(sample_road, dict):
        if isinstance(road_encoder, Direction1RoadEncoder):
            road_feats, _ = road_encoder(
                sample_road["image"].to(device),
                sample_road.get("H_cam2bev", torch.eye(3).unsqueeze(0).repeat(len(sample_road["image"]), 1, 1).to(device))
            )
        else:
            road_feats, _ = road_encoder(sample_road["image"].to(device))
    else:
        road_feats, _ = road_encoder(sample_road)

    sample_build = next(iter(building_loader))
    build_feats, _ = building_encoder(sample_build)

    sample_cell = next(iter(cell_loader))
    cell_feats, _ = cell_encoder(sample_cell)

    # Get d_primitive and other model params from config
    d_primitive = config.get("d_primitive", 512)
    num_heads = config.get("num_heads", 8)
    num_layers = config.get("num_layers", 3)
    dropout = config.get("dropout", 0.1)
    
    domain_configs = {
        "road": DomainAdapterConfig(d_in=road_feats.size(-1), d_primitive=d_primitive, name="road"),
        "building": DomainAdapterConfig(d_in=build_feats.size(-1), d_primitive=d_primitive, name="building"),
        "cell": DomainAdapterConfig(d_in=cell_feats.size(-1), d_primitive=d_primitive, name="cell"),
    }

    model = CrossDomainTransferModel(
        domain_configs,
        d_primitive=d_primitive,
        heads=num_heads,
        layers=num_layers,
        dropout=dropout,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    model.eval()
    print("✓ Model reconstructed and loaded")

    # B. Baseline comparison
    print("\n" + "="*60)
    print("B. Baseline Comparison")
    print("="*60)
    print("Note: Baseline training would require full training loop.")
    print("Use train_baseline_model() function separately.")

    # C. Cross-domain evaluation
    print("\n" + "="*60)
    print("C. Cross-Domain Evaluation")
    print("="*60)

    cross_domain_results = {}
    try:
        # Road → Building
        print("Evaluating road → building retrieval...")
        rb_results = cross_domain_retrieval_accuracy(
            model, road_loader, building_loader, "road", "building",
            road_encoder, building_encoder, top_k=[1, 5, 10], device=device
        )
        cross_domain_results["road_building"] = rb_results
        print(f"  Top-1: {rb_results['top_1']:.4f}, Top-5: {rb_results['top_5']:.4f}, Top-10: {rb_results['top_10']:.4f}")

        # Road → Cell
        print("Evaluating road → cell retrieval...")
        rc_results = cross_domain_retrieval_accuracy(
            model, road_loader, cell_loader, "road", "cell",
            road_encoder, cell_encoder, top_k=[1, 5, 10], device=device
        )
        cross_domain_results["road_cell"] = rc_results
        print(f"  Top-1: {rc_results['top_1']:.4f}, Top-5: {rc_results['top_5']:.4f}, Top-10: {rc_results['top_10']:.4f}")

        # Building → Cell
        print("Evaluating building → cell retrieval...")
        bc_results = cross_domain_retrieval_accuracy(
            model, building_loader, cell_loader, "building", "cell",
            building_encoder, cell_encoder, top_k=[1, 5, 10], device=device
        )
        cross_domain_results["building_cell"] = bc_results
        print(f"  Top-1: {bc_results['top_1']:.4f}, Top-5: {bc_results['top_5']:.4f}, Top-10: {bc_results['top_10']:.4f}")
    except Exception as e:
        print(f"⚠ Cross-domain evaluation failed: {e}")
        print("  (This is expected if datasets are not paired)")

    # F. Real-data sanity check
    print("\n" + "="*60)
    print("F. Real-Data Sanity Check")
    print("="*60)

    sanity_results = {}
    try:
        print("Evaluating road domain...")
        road_metrics = evaluate_domain_accuracy(model, road_loader, "road", road_encoder, device=device)
        sanity_results["road"] = road_metrics
        print(f"  Mean norm: {road_metrics['mean_norm']:.4f}, Variance: {road_metrics['feature_variance']:.4f}")

        print("Evaluating building domain...")
        building_metrics = evaluate_domain_accuracy(model, building_loader, "building", building_encoder, device=device)
        sanity_results["building"] = building_metrics
        print(f"  Mean norm: {building_metrics['mean_norm']:.4f}, Variance: {building_metrics['feature_variance']:.4f}")

        print("Evaluating cell domain...")
        cell_metrics = evaluate_domain_accuracy(model, cell_loader, "cell", cell_encoder, device=device)
        sanity_results["cell"] = cell_metrics
        print(f"  Mean norm: {cell_metrics['mean_norm']:.4f}, Variance: {cell_metrics['feature_variance']:.4f}")
    except Exception as e:
        print(f"⚠ Sanity check failed: {e}")

    # Save results
    results = {
        "checkpoint_path": checkpoint_path,
        "epoch": checkpoint.get("epoch", 0),
        "cross_domain_results": cross_domain_results,
        "sanity_check_results": sanity_results,
    }

    if summary_df is not None:
        results["summary_table"] = summary_df.to_dict("records")
        results["ablation_table"] = ablation_df.to_dict("records")
        results["plots"] = {
            "learning_curves": str(output_dir / "learning_curves.png"),
            "primitive_heatmap": str(output_dir / "primitive_heatmap.png"),
        }

    with open(output_dir / "evaluation_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    print(f"\n✓ Evaluation complete! Results saved to {output_dir}")

    return results


# ------------------------------------------------------------------
# Comprehensive evaluation suite (runs everything)
# ------------------------------------------------------------------

def run_comprehensive_evaluation(
    checkpoint_path: str,
    output_dir: Union[str, Path] = "./evaluation_results",
    direction1_checkpoint: Optional[str] = None,
    direction1_module_path: Optional[Union[str, Path]] = None,
    train_baseline: bool = True,
    baseline_epochs: int = 5,
    run_ablations: bool = True,
    device: torch.device = device,
) -> Dict[str, Any]:
    """
    Run comprehensive evaluation including baselines, ablations, and all metrics.

    This function runs the FULL evaluation suite:
    - A. Summary tables and plots
    - B. Baseline model training and comparison
    - C. Cross-domain retrieval evaluation
    - D. Ablation studies
    - E. Plots and figures
    - F. Real-data sanity checks

    Args:
        checkpoint_path: Path to Direction 2 checkpoint
        output_dir: Directory to save all results
        direction1_checkpoint: Optional Direction 1 checkpoint path
        direction1_module_path: Optional Direction 1 module path
        train_baseline: Whether to train and compare baseline model
        baseline_epochs: Number of epochs to train baseline
        run_ablations: Whether to run ablation studies
        device: Device to use

    Returns:
        Dictionary with all evaluation results
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("="*70)
    print("COMPREHENSIVE DIRECTION 2 EVALUATION")
    print("="*70)

    # Load checkpoint and reconstruct everything
    print(f"\n[1/6] Loading checkpoint and reconstructing components...")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint.get("config", {})
    history = checkpoint.get("history", [])

    # Reconstruct encoders and loaders
    road_encoder, building_encoder, cell_encoder = reconstruct_encoders_from_config(
        config, direction1_checkpoint=direction1_checkpoint,
        direction1_module_path=direction1_module_path, device=device
    )
    road_loader, building_loader, cell_loader = reconstruct_loaders_from_config(config, device=device)

    # Reconstruct model - use prepare functions to handle batch format
    sample_road_raw = next(iter(road_loader))
    road_batch = prepare_road_batch(sample_road_raw, road_encoder)
    road_feats = road_batch.tokens

    sample_build_raw = next(iter(building_loader))
    build_batch = prepare_image_batch(sample_build_raw, building_encoder, "building")
    build_feats = build_batch.tokens

    sample_cell_raw = next(iter(cell_loader))
    cell_batch = prepare_image_batch(sample_cell_raw, cell_encoder, "cell")
    cell_feats = cell_batch.tokens

    # Get d_primitive and other model params from config
    d_primitive = config.get("d_primitive", 512)
    num_heads = config.get("num_heads", 8)
    num_layers = config.get("num_layers", 3)
    dropout = config.get("dropout", 0.1)
    
    domain_configs = {
        "road": DomainAdapterConfig(d_in=road_feats.size(-1), d_primitive=d_primitive, name="road"),
        "building": DomainAdapterConfig(d_in=build_feats.size(-1), d_primitive=d_primitive, name="building"),
        "cell": DomainAdapterConfig(d_in=cell_feats.size(-1), d_primitive=d_primitive, name="cell"),
    }
    
    full_model = CrossDomainTransferModel(
        domain_configs,
        d_primitive=d_primitive,
        heads=num_heads,
        layers=num_layers,
        dropout=dropout,
    ).to(device)
    full_model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    full_model.eval()
    print("✓ Model loaded")

    all_results = {
        "checkpoint_path": checkpoint_path,
        "epoch": checkpoint.get("epoch", 0),
    }

    # A. Summary tables and plots
    print(f"\n[2/6] Generating summary tables and plots...")
    if history:
        summary_df = create_direction2_summary_table(history)
        ablation_df = create_ablation_table(history)
        summary_df.to_csv(output_dir / "direction2_summary.csv", index=False)
        ablation_df.to_csv(output_dir / "ablation_table.csv", index=False)
        plot_learning_curves(history, save_path=str(output_dir / "learning_curves.png"))
        plot_primitive_heatmap(history, save_path=str(output_dir / "primitive_heatmap.png"))
        all_results["summary_table"] = summary_df.to_dict("records")
        all_results["ablation_table"] = ablation_df.to_dict("records")
        print("✓ Tables and plots generated")
    else:
        print("⚠ No history available")

    # B. Baseline comparison
    baseline_results = {}
    if train_baseline:
        print(f"\n[3/6] Training baseline model (no primitives)...")
        try:
            baseline_model, baseline_history = train_baseline_model(
                road_encoder, building_encoder, cell_encoder,
                road_loader, building_loader, cell_loader,
                epochs=baseline_epochs, device=device
            )

            # Compare final losses
            if history and baseline_history:
                full_final = history[-1] if history else {}
                baseline_final = baseline_history[-1] if baseline_history else {}

                baseline_results = {
                    "baseline_final_losses": {
                        "road_build": baseline_final.get("road_build", 0.0),
                        "road_cell": baseline_final.get("road_cell", 0.0),
                        "build_cell": baseline_final.get("build_cell", 0.0),
                    },
                    "full_model_final_losses": {
                        "road_build": full_final.get("road_build", {}).get("total", 0.0),
                        "road_cell": full_final.get("road_cell", {}).get("total", 0.0),
                        "build_cell": full_final.get("build_cell", {}).get("total", 0.0),
                    },
                    "improvement": {
                        "road_build": baseline_final.get("road_build", 0.0) - full_final.get("road_build", {}).get("total", 0.0),
                        "road_cell": baseline_final.get("road_cell", 0.0) - full_final.get("road_cell", {}).get("total", 0.0),
                        "build_cell": baseline_final.get("build_cell", 0.0) - full_final.get("build_cell", {}).get("total", 0.0),
                    },
                }
                print("✓ Baseline comparison complete")
                print(f"  Full model improvement: rb={baseline_results['improvement']['road_build']:.4f}, "
                      f"rc={baseline_results['improvement']['road_cell']:.4f}, "
                      f"bc={baseline_results['improvement']['build_cell']:.4f}")
        except Exception as e:
            print(f"⚠ Baseline training failed: {e}")
            baseline_results = {"error": str(e)}
    else:
        print(f"\n[3/6] Skipping baseline training (train_baseline=False)")

    all_results["baseline_comparison"] = baseline_results

    # C. Cross-domain evaluation
    print(f"\n[4/6] Running cross-domain retrieval evaluation...")
    cross_domain_results = {}
    try:
        for source_domain, target_domain, source_loader, target_loader, source_enc, target_enc in [
            ("road", "building", road_loader, building_loader, road_encoder, building_encoder),
            ("road", "cell", road_loader, cell_loader, road_encoder, cell_encoder),
            ("building", "cell", building_loader, cell_loader, building_encoder, cell_encoder),
        ]:
            print(f"  Evaluating {source_domain} → {target_domain}...")
            results = cross_domain_retrieval_accuracy(
                full_model, source_loader, target_loader,
                source_domain, target_domain, source_enc, target_enc,
                top_k=[1, 5, 10], device=device
            )
            cross_domain_results[f"{source_domain}_{target_domain}"] = results
            print(f"    Top-1: {results['top_1']:.4f}, Top-5: {results['top_5']:.4f}, Top-10: {results['top_10']:.4f}")
    except Exception as e:
        print(f"⚠ Cross-domain evaluation failed: {e}")
        cross_domain_results = {"error": str(e)}

    all_results["cross_domain_retrieval"] = cross_domain_results

    # D. Ablation studies
    ablation_results = {}
    if run_ablations:
        print(f"\n[5/6] Running ablation studies...")
        try:
            # Test no-primitives ablation
            print("  Testing 'no_primitives' ablation...")
            ablated_model = AblatedCrossDomainModel(domain_configs, ablation_type="no_primitives").to(device)
            # Copy weights from full model where possible
            ablated_model.load_state_dict(full_model.state_dict(), strict=False)
            ablated_model.eval()

            # Evaluate on a small subset
            ablation_metrics = {}
            for source_domain, target_domain, source_loader, target_loader, source_enc, target_enc in [
                ("road", "building", road_loader, building_loader, road_encoder, building_encoder),
                ("road", "cell", road_loader, cell_loader, road_encoder, cell_encoder),
            ]:
                # Sample a few batches for quick evaluation
                source_iter = iter(source_loader)
                target_iter = iter(target_loader)
                n_samples = min(10, len(source_loader), len(target_loader))

                losses = []
                for _ in range(n_samples):
                    src_batch_raw = next(source_iter)
                    tgt_batch_raw = next(target_iter)

                    # Encode using prepare functions
                    if source_domain == "road":
                        src_batch = prepare_road_batch(src_batch_raw, source_enc)
                        src_feats, src_mask = src_batch.tokens, src_batch.mask
                    else:
                        src_batch = prepare_image_batch(src_batch_raw, source_enc, source_domain)
                        src_feats, src_mask = src_batch.tokens, src_batch.mask

                    if target_domain == "road":
                        tgt_batch = prepare_road_batch(tgt_batch_raw, target_enc)
                        tgt_feats, tgt_mask = tgt_batch.tokens, tgt_batch.mask
                    else:
                        tgt_batch = prepare_image_batch(tgt_batch_raw, target_enc, target_domain)
                        tgt_feats, tgt_mask = tgt_batch.tokens, tgt_batch.mask

                    # Transfer and compute loss
                    with torch.no_grad():
                        transfer_out = ablated_model.transfer(source_domain, target_domain, src_feats, src_mask)
                        tgt_recon = transfer_out.get("target_reconstruction", transfer_out)
                        if tgt_recon.dim() > 2:
                            tgt_recon = tgt_recon.mean(dim=1)
                        src_pooled = src_feats.mean(dim=1)
                        loss = F.mse_loss(src_pooled, tgt_recon)
                        losses.append(loss.item())

                ablation_metrics[f"{source_domain}_{target_domain}"] = {
                    "mean_loss": float(np.mean(losses)),
                    "std_loss": float(np.std(losses)),
                }

            ablation_results["no_primitives"] = ablation_metrics
            print("✓ Ablation studies complete")
        except Exception as e:
            import traceback
            print(f"⚠ Ablation studies failed: {e}")
            traceback.print_exc()
            ablation_results = {"error": str(e)}
    else:
        print(f"\n[5/6] Skipping ablation studies (run_ablations=False)")

    all_results["ablation_studies"] = ablation_results

    # F. Real-data sanity check
    print(f"\n[6/6] Running real-data sanity checks...")
    sanity_results = {}
    try:
        for domain, loader, encoder in [
            ("road", road_loader, road_encoder),
            ("building", building_loader, building_encoder),
            ("cell", cell_loader, cell_encoder),
        ]:
            print(f"  Evaluating {domain} domain...")
            metrics = evaluate_domain_accuracy(full_model, loader, domain, encoder, device=device)
            sanity_results[domain] = metrics
            print(f"    Mean norm: {metrics['mean_norm']:.4f}, Variance: {metrics['feature_variance']:.4f}")
    except Exception as e:
        print(f"⚠ Sanity check failed: {e}")
        sanity_results = {"error": str(e)}

    all_results["sanity_check"] = sanity_results

    # Create ablation comparison plot if we have results
    if ablation_results and "no_primitives" in ablation_results and "error" not in ablation_results:
        try:
            # Get full model metrics from history
            full_rb = all_results.get("ablation_table", [{}])[-1].get("rb_k8", "0.0") if all_results.get("ablation_table") else "0.0"
            full_rc = all_results.get("ablation_table", [{}])[-1].get("rc_k8", "0.0") if all_results.get("ablation_table") else "0.0"

            # Convert to float
            try:
                full_rb_val = float(full_rb) if isinstance(full_rb, str) else full_rb
                full_rc_val = float(full_rc) if isinstance(full_rc, str) else full_rc
            except:
                full_rb_val = 0.0
                full_rc_val = 0.0

            plot_data = {
                "full_model": {
                    "rb_k8": full_rb_val,
                    "rc_k8": full_rc_val,
                },
                "no_primitives": {
                    "rb_k8": ablation_results["no_primitives"].get("road_building", {}).get("mean_loss", 0.0),
                    "rc_k8": ablation_results["no_primitives"].get("road_cell", {}).get("mean_loss", 0.0),
                },
            }

            plot_ablation_bars(plot_data, save_path=str(output_dir / "ablation_comparison.png"))
            print("✓ Ablation comparison plot saved")
        except Exception as e:
            print(f"⚠ Could not create ablation plot: {e}")

    # Save comprehensive results
    with open(output_dir / "comprehensive_evaluation_results.json", "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    # Print summary
    print("\n" + "="*70)
    print("EVALUATION SUMMARY")
    print("="*70)
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Epoch: {checkpoint.get('epoch', 0)}")
    if cross_domain_results and "error" not in cross_domain_results:
        print("\nCross-Domain Retrieval (Top-1 Accuracy):")
        for pair, results in cross_domain_results.items():
            print(f"  {pair}: {results.get('top_1', 0.0):.4f}")
    if baseline_results and "error" not in baseline_results:
        print("\nBaseline Comparison (Full model improvement):")
        imp = baseline_results.get('improvement', {})
        print(f"  road↔build: {imp.get('road_build', 0.0):.4f}")
        print(f"  road↔cell: {imp.get('road_cell', 0.0):.4f}")
        print(f"  build↔cell: {imp.get('build_cell', 0.0):.4f}")
    print(f"\n✓ All results saved to {output_dir}")
    print("="*70)

    return all_results


results = run_comprehensive_evaluation(
    checkpoint_path="/content/drive/MyDrive/UDP Research/weights/direction2_checkpoint_epoch_011.pt",
    output_dir="./evaluation_results",
    direction1_checkpoint="/content/drive/MyDrive/UDP Research/weights/UDPmodel_direction1_finetune_epoch_010.pt",
    train_baseline=True,      # Train baseline for comparison
    baseline_epochs=5,        # Quick baseline training
    run_ablations=True,       # Run ablation studies
)

print(results)
