# ================================================================
# Direction 2: Cross-Domain Rule Transfer – Colab Bootstrap Cell
# ================================================================

#!pip install -q torch torchvision timm transformers datasets einops scipy

import math
import random
import importlib.util
import sys
import os
import signal
import atexit
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

# Simple collate that returns the batch unchanged (useful for lists of PIL images).
def identity_collate(batch):
    return batch
# ------------------------------------------------------------------


def load_direction1_module(module_path: Optional[Union[str, Path]] = None):
    candidates: List[Path] = []
    if module_path is not None:
        candidates.append(Path(module_path))
    else:
        try:
            candidates.append(Path(__file__).resolve().parent / "direction1.py")
        except NameError:
            pass
        candidates.append(Path.cwd() / "direction1.py")

    for candidate in candidates:
        candidate = candidate.expanduser().resolve()
        if candidate.exists():
            spec = importlib.util.spec_from_file_location("direction1_module", candidate)
            if spec is None or spec.loader is None:
                continue
            module = importlib.util.module_from_spec(spec)
            sys.modules.setdefault("direction1_module", module)
            spec.loader.exec_module(module)
            return module
    raise ModuleNotFoundError(
        f"direction1.py not found. Checked: {', '.join(str(p) for p in candidates)}"
    )

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from transformers import (
    SegformerImageProcessor,
    SegformerForSemanticSegmentation,
)
import json
from datetime import datetime

# ------------------------------------------------------------------
# 0. Global config / seeds
# ------------------------------------------------------------------
torch.manual_seed(0)
np.random.seed(0)
random.seed(0)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ------------------------------------------------------------------
# 1. Universal primitive vocabulary
# ------------------------------------------------------------------
class Primitive(Enum):
    SPATIAL_ADJACENCY = "spatial_adjacency"
    FUNCTIONAL_HIERARCHY = "functional_hierarchy"
    FLOW_CONTINUITY = "flow_continuity"
    BOUNDARY_CONTAINMENT = "boundary_containment"
    SYMMETRY_BALANCE = "symmetry_balance"
    SCALE_CONSISTENCY = "scale_consistency"
    ORIENTATION_ALIGNMENT = "orientation_alignment"
    TEMPORAL_PERSISTENCE = "temporal_persistence"


PRIMITIVE_LIST: List[Primitive] = list(Primitive)
PRIMITIVE_INDEX: Dict[str, int] = {p.value: i for i, p in enumerate(PRIMITIVE_LIST)}
PRIMITIVE_LABEL: Dict[str, str] = {p.value: p.value.replace("_", " ") for p in PRIMITIVE_LIST}

# ------------------------------------------------------------------
# 2. Domain adapters (shared across road / building / cell)
# ------------------------------------------------------------------
@dataclass
class DomainAdapterConfig:
    d_in: int
    d_primitive: int = 256
    proj_layers: int = 2
    dropout: float = 0.1
    name: str = "road"

    def __post_init__(self):
        if self.proj_layers < 1:
            raise ValueError("proj_layers must be >= 1")


class DomainAdapter(nn.Module):
    def __init__(self, config: DomainAdapterConfig):
        super().__init__()
        self.config = config

        layers: List[nn.Module] = []
        d_prev = config.d_in
        for _ in range(config.proj_layers - 1):
            layers.extend([
                nn.Linear(d_prev, config.d_primitive),
                nn.LayerNorm(config.d_primitive),
                nn.GELU(),
                nn.Dropout(config.dropout),
            ])
            d_prev = config.d_primitive
        layers.append(nn.Linear(d_prev, config.d_primitive))
        self.encoder = nn.Sequential(*layers)
        
        # Boundary enhancement: small conv-like refinement for boundary features
        # This helps boost boundary_containment primitive
        self.boundary_refiner = nn.Sequential(
            nn.Linear(config.d_primitive, config.d_primitive // 2),
            nn.LayerNorm(config.d_primitive // 2),
            nn.GELU(),
            nn.Dropout(config.dropout),  # Add dropout for regularization
            nn.Linear(config.d_primitive // 2, config.d_primitive),
        )

        self.decoder = nn.Sequential(
            nn.Linear(config.d_primitive, config.d_primitive),
            nn.ReLU(inplace=True),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_primitive, config.d_in),
        )

        self.primitive_head = nn.Linear(config.d_primitive, len(PRIMITIVE_LIST))

    def forward(self, feats: torch.Tensor) -> Dict[str, torch.Tensor]:
        embed = self.encoder(feats)
        # Apply boundary refinement (helps boost boundary_containment)
        embed_refined = embed + 0.1 * self.boundary_refiner(embed)  # Residual connection
        logits = self.primitive_head(embed_refined)
        recon = self.decoder(embed_refined)
        return {
            "primitive_embed": embed_refined,
            "primitive_logits": logits,
            "reconstruction": recon,
        }


# ------------------------------------------------------------------
# 3. Primitive reasoning core (aggregation + attention)
# ------------------------------------------------------------------
class PrimitiveAttentionBlock(nn.Module):
    def __init__(self, d_primitive: int, heads: int = 8, layers: int = 3, dropout: float = 0.1):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_primitive,
            nhead=heads,
            dim_feedforward=d_primitive * 4,  # Increased from 2x to 4x
            batch_first=True,
            activation="gelu",
            dropout=dropout,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers)

    def forward(self, primitive_tokens: torch.Tensor) -> torch.Tensor:
        return self.encoder(primitive_tokens)


class PrimitiveAggregator(nn.Module):
    def __init__(self, d_primitive: int = 256, heads: int = 8, layers: int = 3, dropout: float = 0.1):
        super().__init__()
        self.num_primitives = len(PRIMITIVE_LIST)
        self.query = nn.Parameter(torch.randn(self.num_primitives, d_primitive))
        # Add LayerNorm for primitive features before mixing
        self.norm = nn.LayerNorm(d_primitive)
        # Add MLP for deeper mixing
        self.mixing_mlp = nn.Sequential(
            nn.Linear(d_primitive, d_primitive * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_primitive * 2, d_primitive),
            nn.Dropout(dropout),
        )
        self.attn = PrimitiveAttentionBlock(d_primitive, heads=heads, layers=layers, dropout=dropout)

    def forward(self, primitive_embed: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, N, D = primitive_embed.shape
        # Normalize primitive features before mixing
        primitive_embed = self.norm(primitive_embed)
        # Apply mixing MLP
        primitive_embed = self.mixing_mlp(primitive_embed)
        
        queries = self.query.unsqueeze(0).expand(B, -1, -1)  # [B, |P|, D]
        scores = torch.matmul(primitive_embed, queries.transpose(1, 2))  # [B, N, |P|]

        if mask is not None:
            # Use -1e4 instead of -1e9 for float16 compatibility (float16 max ~65504)
            # -1e4 is large enough to mask out but small enough for float16
            mask_value = torch.finfo(scores.dtype).min if scores.dtype == torch.float32 else -1e4
            scores = scores.masked_fill(mask.unsqueeze(-1) < 0.5, mask_value)

        weights = torch.softmax(scores, dim=1)  # [B, N, |P|]
        aggregated = torch.matmul(weights.transpose(1, 2), primitive_embed)  # [B, |P|, D]
        
        # Normalize aggregated primitives for better separation
        aggregated = F.layer_norm(aggregated, aggregated.shape[-1:])

        return self.attn(aggregated)

# ------------------------------------------------------------------
# 4. Cycle/primitive losses
# ------------------------------------------------------------------
def _token_mean(feats: torch.Tensor, mask: Optional[torch.Tensor] = None, eps: float = 1e-8) -> torch.Tensor:
    """Compute mean over tokens with normalization guards."""
    if feats.dim() == 2:
        return feats
    if mask is not None:
        mask = mask.float()
        if mask.size(1) != feats.size(1):
            if mask.size(1) == 0:
                mask = feats.new_ones(feats.size(0), feats.size(1))
            else:
                repeat = math.ceil(feats.size(1) / mask.size(1))
                mask = mask.unsqueeze(-1).repeat(1, 1, repeat).reshape(mask.size(0), -1)
                mask = mask[:, :feats.size(1)]
        # Guard against division by zero
        denom = mask.sum(dim=1, keepdim=True).clamp(min=eps)
        return (feats * mask.unsqueeze(-1)).sum(dim=1) / denom
    return feats.mean(dim=1)


def cycle_consistency_loss(
    source_feats: torch.Tensor,
    reconstructed_feats: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    target_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    src_vec = _token_mean(source_feats, mask=mask)
    if reconstructed_feats.dim() == 3:
        recon_vec = _token_mean(reconstructed_feats, mask=target_mask)
    else:
        recon_vec = reconstructed_feats

    if src_vec.size(0) != recon_vec.size(0):
        if src_vec.size(0) == 1:
            recon_vec = recon_vec.mean(dim=0, keepdim=True)
        elif recon_vec.size(0) == 1:
            src_vec = src_vec.mean(dim=0, keepdim=True)
        else:
            recon_vec = recon_vec.mean(dim=0, keepdim=True)
            src_vec = src_vec.mean(dim=0, keepdim=True)

    diff = src_vec - recon_vec
    return diff.pow(2).mean()


def aggregate_primitive_probs(
    logits: torch.Tensor,
    mask: Optional[torch.Tensor],
    scale: float,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Aggregate primitive probabilities with normalization guards."""
    # Clamp logits to prevent overflow
    logits = torch.clamp(logits, min=-50, max=50)
    scaled = logits * scale
    # Safe softmax: subtract max for numerical stability
    scaled_max = scaled.max(dim=-1, keepdim=True)[0]
    exp_logits = torch.exp(scaled - scaled_max)
    # Guard against division by zero
    exp_sum = exp_logits.sum(dim=-1, keepdim=True).clamp(min=eps)
    probs = exp_logits / exp_sum
    
    if probs.dim() == 3:
        if mask is None:
            mask = torch.ones(probs.shape[0], probs.shape[1], device=probs.device, dtype=probs.dtype)
        else:
            mask = mask.float()
            if mask.dim() == 1:
                mask = mask.unsqueeze(0)
            if mask.size(1) != probs.size(1):
                repeat = math.ceil(probs.size(1) / mask.size(1))
                mask = mask.unsqueeze(-1).repeat(1, 1, repeat).reshape(mask.size(0), -1)
                mask = mask[:, : probs.size(1)]
        # Guard against division by zero
        denom = mask.sum(dim=1, keepdim=True).clamp(min=eps)
        probs = (probs * mask.unsqueeze(-1)).sum(dim=1) / denom
    return probs


def primitive_consistency_loss(
    primitive_logits: torch.Tensor,
    target_distribution: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    scale: float = 1.0,
    primitive_weights: Optional[Dict[str, float]] = None,  # Per-primitive weighting
) -> torch.Tensor:
    probs = aggregate_primitive_probs(primitive_logits, mask, scale)
    log_probs = (probs.clamp_min(1e-8)).log()
    
    # Apply per-primitive weights if provided (boost flow, spatial, boundary)
    if primitive_weights:
        weight_tensor = torch.ones_like(probs)
        for prim_name, weight in primitive_weights.items():
            if prim_name in PRIMITIVE_INDEX:
                idx = PRIMITIVE_INDEX[prim_name]
                weight_tensor[:, idx] = weight
        log_probs = log_probs * weight_tensor

    return F.kl_div(
        log_probs,
        target_distribution,
        reduction="batchmean",
    )


def compute_primitive_means(
    logits: torch.Tensor,
    mask: Optional[torch.Tensor],
    scale: float,
) -> Dict[str, float]:
    probs = aggregate_primitive_probs(logits, mask, scale)
    means = probs.mean(dim=0)
    return {primitive.value: float(means[idx].detach()) for idx, primitive in enumerate(PRIMITIVE_LIST)}


def compute_effective_count(means: Dict[str, float]) -> float:
    probs = torch.tensor(list(means.values()), dtype=torch.float32)
    ent = -(probs * probs.clamp_min(1e-8).log()).sum()
    return float(ent.exp())


def truncate_logits(logits: torch.Tensor, k: int) -> torch.Tensor:
    if k >= logits.size(-1):
        return logits
    topk = torch.topk(logits, k, dim=-1).indices
    truncated = torch.full_like(logits, float("-inf"))
    truncated.scatter_(-1, topk, torch.gather(logits, -1, topk))
    return truncated

# ------------------------------------------------------------------
# 5. Cross-domain transfer scaffold
# ------------------------------------------------------------------
class CrossDomainTransferModel(nn.Module):
    def __init__(self, domain_configs: Dict[str, DomainAdapterConfig],
                 d_primitive: int = 512, heads: int = 8, layers: int = 3, dropout: float = 0.1):
        super().__init__()
        self.adapters = nn.ModuleDict({name: DomainAdapter(cfg) for name, cfg in domain_configs.items()})
        # Project adapter outputs to model's d_primitive if needed
        # Note: Now that we pass d_primitive to DomainAdapterConfig, this should usually be Identity
        self.primitive_proj = nn.ModuleDict()
        for name, cfg in domain_configs.items():
            if cfg.d_primitive != d_primitive:
                self.primitive_proj[name] = nn.Linear(cfg.d_primitive, d_primitive)
            else:
                # Use Identity - no projection needed
                self.primitive_proj[name] = nn.Identity()
        self.aggregator = PrimitiveAggregator(d_primitive=d_primitive, heads=heads, layers=layers, dropout=dropout)

    def forward_domain(self, domain: str, feats: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        adapter = self.adapters[domain]
        outputs = adapter(feats)
        # Project to larger d_primitive if needed
        primitive_embed = self.primitive_proj[domain](outputs["primitive_embed"])
        outputs["primitive_tokens"] = self.aggregator(primitive_embed, mask=mask)
        return outputs

    def transfer(self, source_domain: str, target_domain: str,
                 feats: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        source_out = self.forward_domain(source_domain, feats, mask=mask)
        primitive_tokens = source_out["primitive_tokens"]
        # Pool primitive tokens before decoding (aggregator outputs [B, |P|, d_primitive])
        if primitive_tokens.dim() == 3:
            # Aggregate across primitives: [B, |P|, d_primitive] -> [B, d_primitive]
            primitive_pooled = primitive_tokens.mean(dim=1)
        else:
            primitive_pooled = primitive_tokens
        # Project back to target adapter's d_primitive if needed
        target_adapter = self.adapters[target_domain]
        if primitive_pooled.size(-1) != target_adapter.config.d_primitive:
            # Need to project from model's d_primitive to adapter's d_primitive
            if not hasattr(self, f'_transfer_proj_{source_domain}_{target_domain}'):
                proj = nn.Linear(primitive_pooled.size(-1), target_adapter.config.d_primitive).to(primitive_pooled.device)
                self.add_module(f'_transfer_proj_{source_domain}_{target_domain}', proj)
            else:
                proj = getattr(self, f'_transfer_proj_{source_domain}_{target_domain}')
            primitive_pooled = proj(primitive_pooled)
        decoded = target_adapter.decoder(primitive_pooled)
        return {
            "source": source_out,
            "target_reconstruction": decoded,
        }

@dataclass
class BatchBundle:
    domain: str
    feats: torch.Tensor
    mask: Optional[torch.Tensor]
    primitive_targets: Optional[torch.Tensor] = None


@dataclass
class DomainBatch:
    tokens: torch.Tensor
    mask: torch.Tensor
    primitive_targets: Optional[torch.Tensor]

def training_step(
    model: CrossDomainTransferModel,
    optim: torch.optim.Optimizer,
    batch_a: BatchBundle,
    batch_b: BatchBundle,
    lambda_cycle: float = 1.0,
    lambda_prim: float = 0.5,
    primitive_scaling: Optional[Dict[str, torch.nn.Parameter]] = None,  # Now trainable parameters
    ablation_sizes: Optional[List[int]] = None,
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
    use_amp: bool = True,
    max_grad_norm: float = 1.0,
    clamp_logits: bool = True,
    clamp_value: float = 10.0,
    normalize_loss_by_batch: bool = True,
    relation_weights: Optional[Dict[str, float]] = None,  # Re-weight relations
    lambda_aux: float = 0.1,  # Auxiliary loss weight
    primitive_weights: Optional[Dict[str, float]] = None,  # Per-primitive loss weighting
    lambda_cross_k: float = 0.05,  # Cross-k consistency loss weight
) -> Dict[str, float]:
    model.train()
    optim.zero_grad(set_to_none=True)

    # Use autocast for mixed precision
    with torch.amp.autocast("cuda", enabled=use_amp):
        out_a = model.forward_domain(batch_a.domain, batch_a.feats, mask=batch_a.mask)
        out_b = model.forward_domain(batch_b.domain, batch_b.feats, mask=batch_b.mask)
        
        # Clamp logits to prevent overflow
        if clamp_logits:
            out_a["primitive_logits"] = torch.clamp(out_a["primitive_logits"], -clamp_value, clamp_value)
            out_b["primitive_logits"] = torch.clamp(out_b["primitive_logits"], -clamp_value, clamp_value)

        # Get trainable scaling factors (or default to 1.0)
        if primitive_scaling:
            scale_a = primitive_scaling.get(batch_a.domain, torch.tensor(1.0, device=batch_a.feats.device))
            scale_b = primitive_scaling.get(batch_b.domain, torch.tensor(1.0, device=batch_b.feats.device))
            # Ensure they're tensors
            if not isinstance(scale_a, torch.Tensor):
                scale_a = torch.tensor(scale_a, device=batch_a.feats.device)
            if not isinstance(scale_b, torch.Tensor):
                scale_b = torch.tensor(scale_b, device=batch_b.feats.device)
        else:
            scale_a = torch.tensor(1.0, device=batch_a.feats.device)
            scale_b = torch.tensor(1.0, device=batch_b.feats.device)

        loss_prim_a = primitive_consistency_loss(
            out_a["primitive_logits"], batch_a.primitive_targets, batch_a.mask, scale=scale_a, primitive_weights=primitive_weights
        ) if batch_a.primitive_targets is not None else torch.tensor(0.0, device=batch_a.feats.device)
        loss_prim_b = primitive_consistency_loss(
            out_b["primitive_logits"], batch_b.primitive_targets, batch_b.mask, scale=scale_b, primitive_weights=primitive_weights
        ) if batch_b.primitive_targets is not None else torch.tensor(0.0, device=batch_b.feats.device)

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
        
        # Apply relation weights (re-weight high-loss pairs like build↔cell)
        relation_key = f"{batch_a.domain}_{batch_b.domain}"
        cycle_weight = relation_weights.get(relation_key, 1.0) if relation_weights else 1.0
        loss_cycle = loss_cycle * cycle_weight
        
        # Convert scale to float early (needed for cross-k loss and metrics)
        scale_a_float = float(scale_a.item() if isinstance(scale_a, torch.Tensor) else scale_a)
        scale_b_float = float(scale_b.item() if isinstance(scale_b, torch.Tensor) else scale_b)
        
        # Normalize losses by batch size to prevent domain domination
        if normalize_loss_by_batch:
            batch_size_a = batch_a.feats.size(0)
            batch_size_b = batch_b.feats.size(0)
            total_batch_size = batch_size_a + batch_size_b
            # Weight losses by batch size
            normalized_loss_prim_a = loss_prim_a * (batch_size_a / total_batch_size)
            normalized_loss_prim_b = loss_prim_b * (batch_size_b / total_batch_size)
        else:
            normalized_loss_prim_a = loss_prim_a
            normalized_loss_prim_b = loss_prim_b
        
        # Auxiliary losses: per-primitive feature diversity
        aux_loss = 0.0
        if lambda_aux > 0:
            # Encourage diversity in primitive embeddings
            prim_embed_a = out_a.get("primitive_embed", out_a["primitive_tokens"])
            prim_embed_b = out_b.get("primitive_embed", out_b["primitive_tokens"])
            
            # Compute feature variance (higher = more diverse)
            if prim_embed_a.dim() == 3:
                # Clamp embeddings first to prevent extreme variance
                prim_embed_a = prim_embed_a.clamp(min=-10.0, max=10.0)
                prim_embed_b = prim_embed_b.clamp(min=-10.0, max=10.0)
                
                var_a = prim_embed_a.var(dim=1).mean()  # Variance across tokens
                var_b = prim_embed_b.var(dim=1).mean()
                
                # Clamp variance to prevent extreme values that could cause -inf
                var_a = var_a.clamp(min=0.0, max=100.0)  # Reasonable upper bound
                var_b = var_b.clamp(min=0.0, max=100.0)
                
                # Penalize low variance (encourage diversity)
                # Use a bounded penalty to prevent -inf
                aux_loss = -0.01 * (var_a + var_b)
                aux_loss = aux_loss.clamp(min=-2.0, max=0.0)  # Bound the loss itself
                
                # Check for NaN/Inf
                if not torch.isfinite(aux_loss):
                    aux_loss = torch.tensor(0.0, device=aux_loss.device, dtype=aux_loss.dtype)
        
        # Cross-k consistency loss: ensure k=4 and k=8 produce similar primitive distributions
        # Note: This is a consistency term, computed with gradients but clamped for stability
        cross_k_loss = 0.0
        if lambda_cross_k > 0 and ablation_sizes and len(ablation_sizes) >= 2:
            try:
                k4 = min([k for k in ablation_sizes if k < len(PRIMITIVE_LIST)], default=4)
                k8 = len(PRIMITIVE_LIST)
                
                # Get k=4 and k=8 distributions (keep gradients for this loss)
                trunc_a_k4 = truncate_logits(out_a["primitive_logits"], k4)
                trunc_a_k8 = truncate_logits(out_a["primitive_logits"], k8)
                trunc_b_k4 = truncate_logits(out_b["primitive_logits"], k4)
                trunc_b_k8 = truncate_logits(out_b["primitive_logits"], k8)
                
                probs_a_k4 = aggregate_primitive_probs(trunc_a_k4, batch_a.mask, scale_a_float)
                probs_a_k8 = aggregate_primitive_probs(trunc_a_k8, batch_a.mask, scale_a_float)
                probs_b_k4 = aggregate_primitive_probs(trunc_b_k4, batch_b.mask, scale_b_float)
                probs_b_k8 = aggregate_primitive_probs(trunc_b_k8, batch_b.mask, scale_b_float)
                
                # Ensure probabilities are valid (clamp and normalize)
                probs_a_k4 = probs_a_k4.clamp_min(1e-8)
                probs_a_k8 = probs_a_k8.clamp_min(1e-8)
                probs_b_k4 = probs_b_k4.clamp_min(1e-8)
                probs_b_k8 = probs_b_k8.clamp_min(1e-8)
                # Normalize to ensure they sum to 1
                probs_a_k4 = probs_a_k4 / probs_a_k4.sum(dim=-1, keepdim=True)
                probs_a_k8 = probs_a_k8 / probs_a_k8.sum(dim=-1, keepdim=True)
                probs_b_k4 = probs_b_k4 / probs_b_k4.sum(dim=-1, keepdim=True)
                probs_b_k8 = probs_b_k8 / probs_b_k8.sum(dim=-1, keepdim=True)
                
                # KL divergence between k=4 and k=8 distributions (should be similar)
                # Use symmetric KL for better stability
                kl_a = F.kl_div(probs_a_k4.log(), probs_a_k8, reduction="batchmean", log_target=False)
                kl_a_rev = F.kl_div(probs_a_k8.log(), probs_a_k4, reduction="batchmean", log_target=False)
                kl_b = F.kl_div(probs_b_k4.log(), probs_b_k8, reduction="batchmean", log_target=False)
                kl_b_rev = F.kl_div(probs_b_k8.log(), probs_b_k4, reduction="batchmean", log_target=False)
                cross_k_loss = 0.5 * (kl_a + kl_a_rev + kl_b + kl_b_rev)
                
                # Clamp cross_k_loss to prevent extreme values that could cause NaN
                if isinstance(cross_k_loss, torch.Tensor):
                    cross_k_loss = cross_k_loss.clamp(max=10.0)
                    # Check for NaN/Inf
                    if not torch.isfinite(cross_k_loss):
                        cross_k_loss = torch.tensor(0.0, device=cross_k_loss.device, dtype=cross_k_loss.dtype)
            except Exception as e:
                print(f"⚠ Warning: Error computing cross-k loss: {e}, skipping")
                cross_k_loss = torch.tensor(0.0, device=batch_a.feats.device)
        
        # Weighted total loss with component tracking
        total_loss = (
            lambda_prim * (normalized_loss_prim_a + normalized_loss_prim_b) +
            lambda_cycle * loss_cycle +
            lambda_aux * aux_loss +
            lambda_cross_k * cross_k_loss
        )
        
        # Ensure loss is finite (prevent NaN/Inf)
        if not torch.isfinite(total_loss):
            print(f"⚠ Warning: Non-finite loss detected! Components: prim_a={loss_prim_a.item():.4f}, prim_b={loss_prim_b.item():.4f}, cycle={loss_cycle.item():.4f}, aux={aux_loss.item() if isinstance(aux_loss, torch.Tensor) else aux_loss:.4f}, cross_k={cross_k_loss.item() if isinstance(cross_k_loss, torch.Tensor) else cross_k_loss:.4f}")
            # Try to fix by clamping individual components
            if not torch.isfinite(loss_prim_a):
                loss_prim_a = torch.clamp(loss_prim_a, min=-1e6, max=1e6)
            if not torch.isfinite(loss_prim_b):
                loss_prim_b = torch.clamp(loss_prim_b, min=-1e6, max=1e6)
            if not torch.isfinite(loss_cycle):
                loss_cycle = torch.clamp(loss_cycle, min=-1e6, max=1e6)
            if isinstance(aux_loss, torch.Tensor) and not torch.isfinite(aux_loss):
                aux_loss = torch.clamp(aux_loss, min=-1e6, max=1e6)
            if isinstance(cross_k_loss, torch.Tensor) and not torch.isfinite(cross_k_loss):
                cross_k_loss = torch.clamp(cross_k_loss, min=-1e6, max=1e6)
            # Recompute total loss
            total_loss = (
                lambda_prim * (normalized_loss_prim_a + normalized_loss_prim_b) +
                lambda_cycle * loss_cycle +
                lambda_aux * aux_loss +
                lambda_cross_k * cross_k_loss
            )
            # Final clamp if still non-finite
            if not torch.isfinite(total_loss):
                total_loss = torch.clamp(total_loss, min=-1e6, max=1e6)
    
    # Backward with gradient scaling and clipping
    if scaler is not None and use_amp:
        scaler.scale(total_loss).backward()
        try:
            scaler.unscale_(optim)
            # Clip gradient values first (per-parameter) before norm clipping
            torch.nn.utils.clip_grad_value_(model.parameters(), clip_value=0.5)
            # Check for NaN/Inf gradients before clipping
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            # Check if grad_norm is finite (handle both tensor and float)
            if isinstance(grad_norm, torch.Tensor):
                is_finite = torch.isfinite(grad_norm).item()
            else:
                is_finite = torch.isfinite(torch.tensor(float(grad_norm), dtype=torch.float32)).item()
            
            if not is_finite:
                print(f"⚠ Warning: Non-finite gradient norm detected: {grad_norm}")
                optim.zero_grad(set_to_none=True)
                scaler.update()  # Update scaler even if we skip the step to reset state
            else:
                scaler.step(optim)
                scaler.update()
        except RuntimeError as e:
            if "unscale_() has already been called" in str(e):
                # Scaler state is inconsistent, reset it
                print(f"⚠ Warning: Scaler state issue, resetting: {e}")
                optim.zero_grad(set_to_none=True)
                scaler.update()  # Reset scaler state
            else:
                raise
    else:
        total_loss.backward()
        # Clip gradient values first (per-parameter) before norm clipping
        torch.nn.utils.clip_grad_value_(model.parameters(), clip_value=0.5)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        # Check if grad_norm is finite (handle both tensor and float)
        if isinstance(grad_norm, torch.Tensor):
            is_finite = torch.isfinite(grad_norm).item()
        else:
            is_finite = torch.isfinite(torch.tensor(float(grad_norm), dtype=torch.float32)).item()
        
        if not is_finite:
            print(f"⚠ Warning: Non-finite gradient norm detected: {grad_norm}")
            optim.zero_grad(set_to_none=True)
        else:
            optim.step()

    # Compute metrics (detach before converting to float)
    # Note: scale_a_float and scale_b_float are already defined above
    means_a = compute_primitive_means(out_a["primitive_logits"].detach(), batch_a.mask, scale_a_float)
    means_b = compute_primitive_means(out_b["primitive_logits"].detach(), batch_b.mask, scale_b_float)

    subset_totals: Dict[int, float] = {}
    if ablation_sizes:
        with torch.no_grad():
            for k in ablation_sizes:
                if k >= len(PRIMITIVE_LIST):
                    subset_totals[k] = float((lambda_cycle * loss_cycle + lambda_prim * (loss_prim_a + loss_prim_b)).detach())
                else:
                    trunc_a = truncate_logits(out_a["primitive_logits"].detach(), k)
                    trunc_b = truncate_logits(out_b["primitive_logits"].detach(), k)
                    loss_a_k = primitive_consistency_loss(trunc_a, batch_a.primitive_targets, batch_a.mask, scale=scale_a_float) \
                        if batch_a.primitive_targets is not None else torch.tensor(0.0, device=batch_a.feats.device)
                    loss_b_k = primitive_consistency_loss(trunc_b, batch_b.primitive_targets, batch_b.mask, scale=scale_b_float) \
                        if batch_b.primitive_targets is not None else torch.tensor(0.0, device=batch_b.feats.device)
                    subset_totals[k] = float((lambda_cycle * loss_cycle + lambda_prim * (loss_a_k + loss_b_k)).detach())

    # Convert grad_norm to float (already computed above)
    grad_norm_float = float(grad_norm.item() if isinstance(grad_norm, torch.Tensor) else grad_norm) if is_finite else 0.0
    
    return {
        "total": float(total_loss.detach().cpu().item()),
        "cycle": float(loss_cycle.detach().cpu().item()),
        "prim_a": float(loss_prim_a.detach().cpu().item()),
        "prim_b": float(loss_prim_b.detach().cpu().item()),
        "aux": float(aux_loss.detach().cpu().item()) if lambda_aux > 0 else 0.0,
        "cross_k": float(cross_k_loss.detach().cpu().item()) if lambda_cross_k > 0 else 0.0,
        "grad_norm": grad_norm_float,  # Track gradient norm
        "primitive_means": {
            batch_a.domain: {k: float(v) for k, v in means_a.items()},
            batch_b.domain: {k: float(v) for k, v in means_b.items()},
        },
        "primitive_effective": {
            batch_a.domain: float(compute_effective_count(means_a)),
            batch_b.domain: float(compute_effective_count(means_b)),
        },
        "subset_totals": subset_totals,
    }


@torch.no_grad()
def validation_step(
    model: CrossDomainTransferModel,
    batch_a: BatchBundle,
    batch_b: BatchBundle,
    lambda_cycle: float = 1.0,
    lambda_prim: float = 0.5,
    primitive_scaling: Optional[Dict[str, torch.nn.Parameter]] = None,
    relation_weights: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """Validation step - same as training but no gradients."""
    model.eval()
    
    out_a = model.forward_domain(batch_a.domain, batch_a.feats, mask=batch_a.mask)
    out_b = model.forward_domain(batch_b.domain, batch_b.feats, mask=batch_b.mask)
    
    # Get scaling factors
    if primitive_scaling:
        scale_a = primitive_scaling.get(batch_a.domain, torch.tensor(1.0, device=batch_a.feats.device))
        scale_b = primitive_scaling.get(batch_b.domain, torch.tensor(1.0, device=batch_b.feats.device))
        if not isinstance(scale_a, torch.Tensor):
            scale_a = torch.tensor(scale_a, device=batch_a.feats.device)
        if not isinstance(scale_b, torch.Tensor):
            scale_b = torch.tensor(scale_b, device=batch_b.feats.device)
    else:
        scale_a = torch.tensor(1.0, device=batch_a.feats.device)
        scale_b = torch.tensor(1.0, device=batch_b.feats.device)
    
    loss_prim_a = primitive_consistency_loss(
        out_a["primitive_logits"], batch_a.primitive_targets, batch_a.mask, scale=float(scale_a.item())
    ) if batch_a.primitive_targets is not None else torch.tensor(0.0, device=batch_a.feats.device)
    loss_prim_b = primitive_consistency_loss(
        out_b["primitive_logits"], batch_b.primitive_targets, batch_b.mask, scale=float(scale_b.item())
    ) if batch_b.primitive_targets is not None else torch.tensor(0.0, device=batch_b.feats.device)
    
    transfer_ab = model.transfer(batch_a.domain, batch_b.domain, batch_a.feats, mask=batch_a.mask)
    transfer_ba = model.transfer(batch_b.domain, batch_a.domain, batch_b.feats, mask=batch_b.mask)
    cycle_a = cycle_consistency_loss(
        batch_a.feats,
        transfer_ba["target_reconstruction"],
        mask=batch_a.mask,
        target_mask=batch_b.mask,
    )
    cycle_b = cycle_consistency_loss(
        batch_b.feats,
        transfer_ab["target_reconstruction"],
        mask=batch_b.mask,
        target_mask=batch_a.mask,
    )
    
    loss_cycle = cycle_a + cycle_b
    
    # Apply relation weights
    relation_key = f"{batch_a.domain}_{batch_b.domain}"
    cycle_weight = relation_weights.get(relation_key, 1.0) if relation_weights else 1.0
    loss_cycle = loss_cycle * cycle_weight
    
    # Normalize by batch size
    batch_size_a = batch_a.feats.size(0)
    batch_size_b = batch_b.feats.size(0)
    total_batch_size = batch_size_a + batch_size_b
    normalized_loss_prim_a = loss_prim_a * (batch_size_a / total_batch_size)
    normalized_loss_prim_b = loss_prim_b * (batch_size_b / total_batch_size)
    
    total_loss = lambda_prim * (normalized_loss_prim_a + normalized_loss_prim_b) + lambda_cycle * loss_cycle
    
    return {
        "total": float(total_loss.item()),
        "cycle": float(loss_cycle.item()),
        "prim_a": float(loss_prim_a.item()),
        "prim_b": float(loss_prim_b.item()),
    }

# ------------------------------------------------------------------
# 6. Domain feature extractors
# ------------------------------------------------------------------
# 6a. Road (synthetic BEV) backbone – simple conv tokeniser
def lane_ribbon(H=256, W=256, x0=80, x1=80, w=8, gap=False):
    img = np.zeros((H, W), np.uint8)
    xs = np.linspace(x0, x1, H).astype(np.int32)
    for y, x in enumerate(xs):
        if gap and (H // 3 < y < H // 3 + H // 6):
            continue
        img[y, max(0, x - w // 2):min(W, x + w // 2)] = 255
    return img

def make_pair(adjacency=True, flow=True, H=256, W=256):
    base = np.zeros((H, W), np.uint8)
    edge = lane_ribbon(H, W, x0=60, x1=60, w=2, gap=False)
    near = 12 if adjacency else 40
    lane = lane_ribbon(H, W, x0=60 + near, x1=60 + near, w=6, gap=(not flow))
    mask = np.maximum(edge, lane)
    rgb = np.stack([mask, mask, mask], -1).astype(np.float32) / 255.0
    targets = {"adj": int(adjacency), "flow": int(flow)}
    return rgb, targets

class RoadSyntheticDataset(Dataset):
    def __init__(self, n=1024, H=256, W=256):
        self.n = n
        self.H, self.W = H, W

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        adjacency = np.random.rand() > 0.5
        flow = np.random.rand() > 0.5
        img, tgt = make_pair(adjacency, flow, self.H, self.W)
        return {
            "image": torch.from_numpy(img).permute(2, 0, 1),
            "H_cam2bev": torch.eye(3, dtype=torch.float32),
            "targets": tgt,
        }


class RoadImageDataset(Dataset):
    def __init__(self, root: Path, size: int = 256):
        self.paths = sorted([p for p in Path(root).rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}])
        if not self.paths:
            raise ValueError(f"No road images found under {root}")
        self.transform = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        return {
            "image": self.transform(img),
            "H_cam2bev": torch.eye(3, dtype=torch.float32),
        }

class RoadTokenEncoder(nn.Module):
    def __init__(self, in_channels=3, patch=16, d_out=256):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 128, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, d_out, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(d_out),
            nn.ReLU(inplace=True),
        )

    def forward(self, imgs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.conv(imgs)                # [B, d_out, H/4, W/4]
        B, C, H, W = feat.shape
        tokens = feat.flatten(2).transpose(1, 2)  # [B, P, C]
        mask = torch.ones(B, tokens.size(1), device=feat.device)
        return tokens, mask

# 6b. Building domain – SegFormer ADE20K encoder
class BuildingTokenEncoder(nn.Module):
    def __init__(self, model_id="nvidia/segformer-b2-finetuned-ade-512-512"):
        super().__init__()
        self.processor = SegformerImageProcessor.from_pretrained(model_id)
        self.model = SegformerForSemanticSegmentation.from_pretrained(model_id)
        self.model.eval()

    @torch.no_grad()
    def forward(self, pil_batch: List[Image.Image]) -> Tuple[torch.Tensor, torch.Tensor]:
        batch = self.processor(images=pil_batch, return_tensors="pt")
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = self.model(**batch, output_hidden_states=True, return_dict=True)

        if outputs.hidden_states is None:
            raise RuntimeError(
                "SegFormer did not return hidden states. Ensure `output_hidden_states=True`."
            )

        hidden = outputs.hidden_states[-1]
        if hidden.dim() == 4:
            hidden = hidden.flatten(2).transpose(1, 2)  # [B, N, hidden]
        elif hidden.dim() == 3:
            hidden = hidden.transpose(1, 2) if hidden.size(1) < hidden.size(2) else hidden
        else:
            raise ValueError(f"Unexpected hidden state shape: {hidden.shape}")

        mask = torch.ones(hidden.size(0), hidden.size(1), device=hidden.device)
        return hidden, mask

# 6c. Cell domain – ConvNeXt feature tokens (proxy for BBBC021)
import timm

class CellTokenEncoder(nn.Module):
    def __init__(self, model_name="convnext_small.in12k", img_size=256):
        super().__init__()
        self.model = timm.create_model(model_name, pretrained=True,
                                       features_only=True, out_indices=(3,))
        self.model.eval()
        self.size = img_size
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
        ])

    @torch.no_grad()
    def forward(self, pil_batch: List[Image.Image]) -> Tuple[torch.Tensor, torch.Tensor]:
        imgs = torch.stack([self.transform(img) for img in pil_batch]).to(device)
        feats = self.model(imgs)[0]            # [B, C, H, W]
        B, C, H, W = feats.shape
        tokens = feats.flatten(2).transpose(1, 2)
        mask = torch.ones(B, tokens.size(1), device=feats.device)
        return tokens, mask


class Direction1RoadEncoder(nn.Module):
    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        module_path: Optional[Union[str, Path]] = None,
        device: torch.device = device,
    ):
        super().__init__()
        prev_load_flag = os.environ.get("DIRECTION1_LOAD_ONLY")
        prev_ckpt = os.environ.get("DIRECTION1_CHECKPOINT")
        if checkpoint_path:
            os.environ["DIRECTION1_CHECKPOINT"] = str(checkpoint_path)
        os.environ["DIRECTION1_LOAD_ONLY"] = "1"

        module = load_direction1_module(module_path)
        UDPModel = getattr(module, "UDPModel")

        self.model = UDPModel(
            K=48,
            rules=("adj", "flow"),
            Hb=256,
            Wb=256,
            backbone_type="grounding",
            backbone_kwargs={
                "model_id": "IDEA-Research/grounding-dino-base",
                "prompts": ["road lane", "lane marking"],
                "nodes_per_detection": 3,
                "max_detections": 96,
            },
        ).to(device)

        if checkpoint_path is not None:
            state = torch.load(checkpoint_path, map_location=device)
            if isinstance(state, dict):
                if "model_state_dict" in state:
                    state = state["model_state_dict"]
                elif "state_dict" in state:
                    state = state["state_dict"]
                elif "model" in state:
                    state = state["model"]
            try:
                self.model.load_state_dict(state, strict=False)
            except Exception as exc:
                raise RuntimeError(f"Failed to load Direction1 checkpoint: {exc}") from exc

        if prev_ckpt is None:
            os.environ.pop("DIRECTION1_CHECKPOINT", None)
        else:
            os.environ["DIRECTION1_CHECKPOINT"] = prev_ckpt
        if prev_load_flag is None:
            os.environ.pop("DIRECTION1_LOAD_ONLY", None)
        else:
            os.environ["DIRECTION1_LOAD_ONLY"] = prev_load_flag

        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, imgs: torch.Tensor, H: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        if H is None:
            H = torch.eye(3, dtype=imgs.dtype, device=imgs.device).unsqueeze(0).repeat(imgs.size(0), 1, 1)

        backbone_out = self.model.backbone(imgs)
        valid_mask = None
        if isinstance(backbone_out, (tuple, list)):
            if len(backbone_out) == 3:
                tokens, coords, valid_mask = backbone_out
            else:
                tokens, coords = backbone_out[:2]
        else:
            tokens, coords = backbone_out

        X, _, _, node_mask = self.model.rel(tokens, coords, H, valid_mask=valid_mask)
        H_nodes, _, _ = self.model.udp(X)
        if node_mask is None:
            node_mask = torch.ones(H_nodes.size(0), H_nodes.size(1), device=H_nodes.device)
        return H_nodes, node_mask.float()

# ------------------------------------------------------------------
# 7. Lightweight domain datasets
# ------------------------------------------------------------------


class SimpleImageDataset(Dataset):
    """
    Wraps a list of image file paths (or in-memory PIL images).  Point this dataset
    at your ADE20K / BBBC021 directories for full runs; during quick experiments
    you can pass a handful of generated PIL images instead.
    """

    def __init__(self, images: Sequence[Union[str, Path, Image.Image]]):
        if not images:
            raise ValueError("SimpleImageDataset requires at least one image path.")
        self._items: List[Tuple[str, Union[str, Image.Image]]] = []
        for entry in images:
            if isinstance(entry, (str, Path)):
                self._items.append(("path", str(entry)))
            elif isinstance(entry, Image.Image):
                self._items.append(("pil", entry.copy()))
            else:
                raise TypeError(f"Unsupported dataset entry type: {type(entry)}")

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int) -> Image.Image:
        kind, value = self._items[idx % len(self._items)]
        if kind == "path":
            return Image.open(value).convert("RGB")  # type: ignore[arg-type]
        else:
            # Return a copy to avoid in-place augmentations mutating the stored image.
            return value.copy()  # type: ignore[return-value]

# ------------------------------------------------------------------
# 8. Primitive priors per domain (very rough heuristics)
# ------------------------------------------------------------------
def primitive_prior(domain: str, batch_size: int, temperature: float = 0.2, 
                    temp_min: float = 0.03, temp_max: float = 0.5) -> torch.Tensor:
    """Generate a prior distribution over primitives for a given domain.
    
    Args:
        domain: Domain name ("road", "building", "cell")
        batch_size: Batch size
        temperature: Temperature parameter (will be clamped to [temp_min, temp_max])
        temp_min: Minimum temperature (default 0.03)
        temp_max: Maximum temperature (default 0.5)
    """
    # Clamp temperature to prevent artificial loss collapses
    temperature = max(temp_min, min(temp_max, temperature))
    
    base = torch.full((batch_size, len(PRIMITIVE_LIST)), 1e-2)
    if domain == "road":
        emphasise = ["spatial_adjacency", "flow_continuity", "orientation_alignment"]
    elif domain == "building":
        emphasise = ["boundary_containment", "symmetry_balance", "functional_hierarchy"]
    else:  # cell
        emphasise = ["scale_consistency", "temporal_persistence", "spatial_adjacency"]
    for name in emphasise:
        base[:, PRIMITIVE_INDEX[name]] += 1.0
    base = base / base.sum(dim=-1, keepdim=True)
    return (base / temperature).softmax(dim=-1)


def prepare_road_batch(raw_batch, encoder: nn.Module) -> DomainBatch:
    imgs = torch.stack([sample["image"] for sample in raw_batch]).to(device)
    H = None
    if "H_cam2bev" in raw_batch[0]:
        H = torch.stack([sample["H_cam2bev"] for sample in raw_batch]).to(device)
    with torch.no_grad():
        if isinstance(encoder, Direction1RoadEncoder):
            tokens, mask = encoder(imgs, H)
        else:
            tokens, mask = encoder(imgs)
    priors = primitive_prior("road", tokens.size(0)).to(device)
    return DomainBatch(tokens, mask, priors)


def prepare_image_batch(raw_batch, encoder: nn.Module, domain: str) -> DomainBatch:
    with torch.no_grad():
        tokens, mask = encoder(raw_batch)
    tokens = tokens.to(device)
    mask = mask.to(device)
    priors = primitive_prior(domain, tokens.size(0)).to(device)
    return DomainBatch(tokens, mask, priors)


def domain_batch_to_bundle(name: str, batch: DomainBatch) -> BatchBundle:
    return BatchBundle(
        domain=name,
        feats=batch.tokens,
        mask=batch.mask,
        primitive_targets=batch.primitive_targets,
    )

# ------------------------------------------------------------------
# 9. Assemble everything and run a tiny demo loop
# ------------------------------------------------------------------
# Attempt to use real datasets if available; otherwise fall back to noise.
ADE_ROOT = Path("/content/drive/MyDrive/UDP Research/Data/2/ADEChallengeData2016/images/training")
BBBC_ROOT = Path("/content/drive/MyDrive/UDP Research/Data/2/BBBC021_v1_images_Week10_40111")

def collect_images(root: Path, suffixes: Tuple[str, ...]) -> List[str]:
    files: List[str] = []
    if root.exists():
        for suffix in suffixes:
            files.extend(str(p) for p in root.rglob(f"*{suffix}"))
    return sorted(files)

@dataclass
class TrainingConfig:
    ade_root: Path = ADE_ROOT
    bbbc_root: Path = BBBC_ROOT
    road_image_root: Optional[Path] = None
    direction1_checkpoint: Optional[str] = "/content/drive/MyDrive/UDP Research/weights/UDPmodel_direction1_finetune_epoch_010.pt"
    direction1_module_path: Optional[Path] = "/content/drive/MyDrive/UDP Research/direction1.py"
    road_image_size: int = 256
    road_synthetic_count: int = 2048
    road_batch_size: int = 8
    building_batch_size: int = 4
    cell_batch_size: int = 4
    epochs: int = 15
    lambda_cycle: float = 1.5  # Increased from 1.0 to push rb/rc alignment down (×1.5)
    lambda_prim: float = 0.5  # Keep as is
    lambda_aux: float = 0.1  # Auxiliary loss weight
    lambda_cross_k: float = 0.05  # Cross-k consistency loss weight
    primitive_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "flow_continuity": 1.3,  # Boost flow supervision
            "spatial_adjacency": 1.3,  # Boost spatial supervision
            "boundary_containment": 1.4,  # Boost boundary supervision
        }
    )
    lr: float = 1e-4  # Target LR after warmup
    early_epoch_lr: float = 5e-5  # Lower LR for first 1-2 epochs to reduce gradient noise
    weight_decay: float = 1e-4  # Reduced from 1.5e-2 as requested
    min_lr_final: float = 3e-5  # Final LR after cosine decay (by epoch 10)
    warmup_percent: float = 0.05  # Warmup for 5% of steps
    log_interval: int = 25
    train_build_cell: bool = True
    primitive_scaling: Dict[str, float] = field(
        default_factory=lambda: {"road": 1.0, "building": 1.0, "cell": 1.0}
    )
    primitive_ablation_sizes: List[int] = field(default_factory=lambda: [4, len(PRIMITIVE_LIST)])
    checkpoint_dir: Optional[Path] = None
    checkpoint_prefix: str = "direction2_checkpoint"
    save_every_n_epochs: int = 1
    resume_from_checkpoint: Optional[str] = None
    # New fields for training stability
    warmup_epochs: int = 3
    warmup_steps: int = 500  # Alternative: warmup by steps instead of epochs
    min_lr: float = 1e-6
    use_amp: bool = True  # Mixed precision
    max_grad_norm: float = 1.0  # As requested: grad-clip=1.0
    clamp_logits: bool = True
    clamp_value: float = 10.0
    normalize_loss_by_batch: bool = True  # Normalize loss by batch size
    compute_recall_metrics: bool = True  # Compute recall@k metrics
    eval_interval: int = 5  # Evaluate metrics every N epochs
    use_cosine_scheduler: bool = True  # Use cosine decay instead of ReduceLROnPlateau
    # Model capacity
    d_primitive: int = 512  # Increased from 256
    num_heads: int = 8  # Increased from 4
    num_layers: int = 3  # Increased from 2
    dropout: float = 0.1
    # Relation re-weighting
    relation_weights: Dict[str, float] = field(
        default_factory=lambda: {"building_cell": 1.2}  # Boost build↔cell
    )
    # Validation
    val_split: float = 0.1  # 10% for validation
    val_interval: int = 1  # Validate every N epochs
    # Logging and evaluation
    log_dir: Optional[Path] = Path("./logs")  # Directory to save logs and plots
    save_metrics_every_n_steps: int = 50  # Save step-level metrics every N steps
    compute_map_metrics: bool = True  # Compute mAP, precision, recall
    plot_loss_per_relationship: bool = True  # Plot loss per relationship
    # Early stopping
    early_stopping_patience: int = 5  # Stop if no improvement for N epochs
    early_stopping_min_delta: float = 1e-4  # Minimum change to qualify as improvement
    early_stopping_metric: str = "val_total"  # Metric to monitor (val_total, map, etc.)
    # Best model tracking
    save_best_model: bool = True  # Save best model based on validation metrics
    best_model_metric: str = "val_total"  # Metric to use for best model selection
    # Gradient norm collapse detection
    grad_norm_collapse_threshold_low: float = 1e-6  # Threshold for vanishing gradients (too small)
    grad_norm_collapse_threshold_high: float = 100.0  # Threshold for exploding gradients (too large)
    grad_norm_collapse_window: int = 5  # Number of consecutive steps/epochs to check for collapse
    # Backbone freezing
    freeze_backbones_after_epoch: int = 2  # Freeze backbones after this epoch (train only adapters + primitive heads)
    freeze_backbones_until_epoch: int = 6  # Unfreeze backbones at this epoch (if > freeze_backbones_after_epoch)
    # Baseline checkpoint
    save_baseline_at_epoch: int = 3  # Save baseline checkpoint at this epoch (best val point)
    # Temperature clamping (for contrastive losses if used)
    temperature_min: float = 0.03  # Minimum temperature for contrastive losses
    temperature_max: float = 0.5  # Maximum temperature for contrastive losses


# ------------------------------------------------------------------
# Evaluation Metrics (mAP, Precision, Recall)
# ------------------------------------------------------------------

def compute_retrieval_metrics(
    model: CrossDomainTransferModel,
    source_loader: DataLoader,
    target_loader: DataLoader,
    source_encoder: nn.Module,
    target_encoder: nn.Module,
    source_domain: str,
    target_domain: str,
    device: torch.device,
    max_samples: int = 50,
    top_k_list: List[int] = [1, 5, 10],
) -> Dict[str, float]:
    """
    Compute mAP, precision@k, and recall@k for cross-domain retrieval.
    
    Returns:
        Dictionary with 'map', 'precision@1', 'precision@5', 'recall@1', 'recall@5', etc.
    """
    model.eval()
    source_features = []
    target_features = []
    
    with torch.no_grad():
        error_count = 0
        for i, (src_batch_raw, tgt_batch_raw) in enumerate(zip(source_loader, target_loader)):
            if i >= max_samples:
                break
            try:
                # Prepare batches
                if source_domain == "road":
                    src_batch = prepare_road_batch(src_batch_raw, source_encoder)
                else:
                    src_batch = prepare_image_batch(src_batch_raw, source_encoder, source_domain)
                
                if target_domain == "road":
                    tgt_batch = prepare_road_batch(tgt_batch_raw, target_encoder)
                else:
                    tgt_batch = prepare_image_batch(tgt_batch_raw, target_encoder, target_domain)
                
                # Extract features
                src_out = model.forward_domain(source_domain, src_batch.tokens, mask=src_batch.mask)
                tgt_out = model.forward_domain(target_domain, tgt_batch.tokens, mask=tgt_batch.mask)
                
                # Pool features (use primitive tokens from aggregator output)
                # forward_domain returns: {"primitive_embed": [B, N, d], "primitive_tokens": [B, |P|, d_primitive]}
                # We want to use the pooled primitive representation
                if "primitive_tokens" in src_out:
                    src_feat = src_out["primitive_tokens"]  # [B, |P|, d_primitive] where |P| = 8
                    if src_feat.dim() == 3:
                        # Pool across primitives: [B, 8, d_primitive] -> [B, d_primitive]
                        src_feat = src_feat.mean(dim=1)
                    elif src_feat.dim() == 2:
                        # Already pooled
                        pass
                    else:
                        # Unexpected shape, flatten or take mean
                        src_feat = src_feat.view(src_feat.size(0), -1)
                elif "primitive_embed" in src_out:
                    # Use primitive_embed and pool it if needed
                    src_feat = src_out["primitive_embed"]
                    if src_feat.dim() == 3:
                        src_feat = src_feat.mean(dim=1)  # [B, d_primitive]
                else:
                    # Fallback: create zeros with correct dimension
                    batch_size = src_batch.tokens.size(0) if hasattr(src_batch, 'tokens') else 1
                    src_feat = torch.zeros(batch_size, 512, device=device)
                
                if "primitive_tokens" in tgt_out:
                    tgt_feat = tgt_out["primitive_tokens"]  # [B, |P|, d_primitive] where |P| = 8
                    if tgt_feat.dim() == 3:
                        # Pool across primitives: [B, 8, d_primitive] -> [B, d_primitive]
                        tgt_feat = tgt_feat.mean(dim=1)
                    elif tgt_feat.dim() == 2:
                        # Already pooled
                        pass
                    else:
                        # Unexpected shape, flatten or take mean
                        tgt_feat = tgt_feat.view(tgt_feat.size(0), -1)
                elif "primitive_embed" in tgt_out:
                    # Use primitive_embed and pool it if needed
                    tgt_feat = tgt_out["primitive_embed"]
                    if tgt_feat.dim() == 3:
                        tgt_feat = tgt_feat.mean(dim=1)  # [B, d_primitive]
                else:
                    # Fallback: create zeros with correct dimension
                    batch_size = tgt_batch.tokens.size(0) if hasattr(tgt_batch, 'tokens') else 1
                    tgt_feat = torch.zeros(batch_size, 512, device=device)
                
                # Ensure features are on CPU before appending
                source_features.append(src_feat.detach().cpu())
                target_features.append(tgt_feat.detach().cpu())
            except Exception as e:
                error_count += 1
                if error_count <= 3:  # Only print first few errors
                    print(f"  ⚠ Warning: Error in compute_retrieval_metrics batch {i}: {e}")
                continue
    
    if not source_features or not target_features:
        if error_count > 0:
            print(f"  ⚠ Warning: Failed to extract features ({error_count} errors). Returning zeros.")
        else:
            print(f"  ⚠ Warning: No features extracted (source_features={len(source_features)}, target_features={len(target_features)}). Returning zeros.")
        return {"map": 0.0, "precision@1": 0.0, "recall@1": 0.0, "precision@5": 0.0, "recall@5": 0.0, "precision@10": 0.0, "recall@10": 0.0, "f1@1": 0.0, "f1@5": 0.0}
    
    try:
        source_features_cat = torch.cat(source_features, dim=0)  # [N, d]
        target_features_cat = torch.cat(target_features, dim=0)  # [M, d]
        
        if source_features_cat.size(0) == 0 or target_features_cat.size(0) == 0:
            print(f"  ⚠ Warning: Empty feature tensors (source: {source_features_cat.size(0)}, target: {target_features_cat.size(0)}). Returning zeros.")
            return {"map": 0.0, "precision@1": 0.0, "recall@1": 0.0, "precision@5": 0.0, "recall@5": 0.0, "precision@10": 0.0, "recall@10": 0.0, "f1@1": 0.0, "f1@5": 0.0}
        
        # Debug: print feature shapes
        print(f"  ℹ Features extracted: source={source_features_cat.shape}, target={target_features_cat.shape}, error_count={error_count}")
        
        source_features = source_features_cat
        target_features = target_features_cat
    except Exception as e:
        print(f"  ⚠ Warning: Error concatenating features: {e}")
        import traceback
        traceback.print_exc()
        return {"map": 0.0, "precision@1": 0.0, "recall@1": 0.0, "precision@5": 0.0, "recall@5": 0.0, "precision@10": 0.0, "recall@10": 0.0, "f1@1": 0.0, "f1@5": 0.0}
    
    # Normalize features
    source_features = F.normalize(source_features, p=2, dim=1)
    target_features = F.normalize(target_features, p=2, dim=1)
    
    # Compute similarity matrix
    similarities = torch.matmul(source_features, target_features.t())  # [N, M]
    
    # For each source, rank targets by similarity
    n_source = source_features.size(0)
    n_target = target_features.size(0)
    
    # For simplicity, assume 1:1 correspondence (first source matches first target, etc.)
    # In a real scenario, you'd have ground truth correspondences
    # For now, use ranking quality as a proxy
    precision_scores = {}
    recall_scores = {}
    ap_scores = []
    
    for k in top_k_list:
        k = min(k, n_target)
        top_k_indices = similarities.topk(k, dim=1)[1]  # [N, k]
        
        # Precision@k: fraction of top-k that are "correct" (for proxy, use if top-1 is within top-k)
        # For simplicity, we'll use a ranking-based metric
        correct_at_k = 0
        for i in range(n_source):
            if i < n_target and i in top_k_indices[i]:
                correct_at_k += 1
        precision_scores[f"precision@{k}"] = correct_at_k / n_source if n_source > 0 else 0.0
        
        # Recall@k: fraction of relevant items found in top-k
        # For proxy, use if the corresponding item is in top-k
        relevant_found = 0
        for i in range(min(n_source, n_target)):
            if i in top_k_indices[i]:
                relevant_found += 1
        recall_scores[f"recall@{k}"] = relevant_found / min(n_source, n_target) if min(n_source, n_target) > 0 else 0.0
        
        # AP@k: Average Precision
        ap_k = 0.0
        for i in range(min(n_source, n_target)):
            rank = (top_k_indices[i] == i).nonzero(as_tuple=True)[0]
            if rank.numel() > 0:
                rank_pos = rank[0].item() + 1
                ap_k += 1.0 / rank_pos
        ap_k = ap_k / min(n_source, n_target) if min(n_source, n_target) > 0 else 0.0
        ap_scores.append(ap_k)
    
    # mAP: mean of AP@k for all k
    map_score = sum(ap_scores) / len(ap_scores) if ap_scores else 0.0
    
    # Compute F1 scores: F1@k = 2 * (precision@k * recall@k) / (precision@k + recall@k)
    f1_scores = {}
    for k in top_k_list:
        k = min(k, n_target)
        prec = precision_scores.get(f"precision@{k}", 0.0)
        rec = recall_scores.get(f"recall@{k}", 0.0)
        if prec + rec > 0:
            f1_scores[f"f1@{k}"] = 2.0 * (prec * rec) / (prec + rec)
        else:
            f1_scores[f"f1@{k}"] = 0.0
    
    results = {
        "map": map_score,
        **precision_scores,
        **recall_scores,
        **f1_scores,  # Add F1 scores
    }
    
    return results


def plot_loss_per_relationship(
    history: List[Dict],
    output_dir: Path,
    save_step_level: bool = True,
) -> None:
    """Plot loss per relationship over epochs and steps, including learning rate and gradient norms."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    import matplotlib.pyplot as plt
    import numpy as np
    
    # Extract epoch-level losses
    epochs = [h["epoch"] for h in history]
    relationships = ["road_build", "road_cell", "build_cell"]
    
    # Create figure with more subplots (add LR and grad norm plots)
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    axes = [
        fig.add_subplot(gs[0, 0]),  # Total loss
        fig.add_subplot(gs[0, 1]),  # Cycle loss
        fig.add_subplot(gs[0, 2]),  # Primitive loss
        fig.add_subplot(gs[1, 0]),  # Train vs Val
        fig.add_subplot(gs[1, 1]),  # Learning rate
        fig.add_subplot(gs[1, 2]),  # Gradient norm
        fig.add_subplot(gs[2, :]),  # mAP metrics (full width)
    ]
    
    # Plot 1: Total loss per relationship (epoch-level)
    ax = axes[0]
    for rel in relationships:
        losses = []
        for h in history:
            rel_data = h.get(rel, {})
            if isinstance(rel_data, dict):
                losses.append(rel_data.get("total", 0.0))
            else:
                losses.append(0.0)
        if any(l > 0 for l in losses):
            ax.plot(epochs, losses, label=rel.replace("_", "↔"), marker='o', markersize=4)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Total Loss")
    ax.set_title("Total Loss per Relationship (Epoch-level)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Cycle loss per relationship
    ax = axes[1]
    for rel in relationships:
        losses = []
        for h in history:
            rel_data = h.get(rel, {})
            if isinstance(rel_data, dict):
                losses.append(rel_data.get("cycle", 0.0))
            else:
                losses.append(0.0)
        if any(l > 0 for l in losses):
            ax.plot(epochs, losses, label=rel.replace("_", "↔"), marker='s', markersize=4)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cycle Loss")
    ax.set_title("Cycle Loss per Relationship")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Primitive loss per relationship
    ax = axes[2]
    for rel in relationships:
        losses = []
        for h in history:
            rel_data = h.get(rel, {})
            if isinstance(rel_data, dict):
                prim_a = rel_data.get("prim_a", 0.0)
                prim_b = rel_data.get("prim_b", 0.0)
                losses.append((prim_a + prim_b) / 2)
            else:
                losses.append(0.0)
        if any(l > 0 for l in losses):
            ax.plot(epochs, losses, label=rel.replace("_", "↔"), marker='^', markersize=4)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Primitive Loss")
    ax.set_title("Primitive Loss per Relationship")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Validation vs Training loss comparison
    ax = axes[3]
    for rel in relationships:
        train_losses = []
        val_losses = []
        for h in history:
            rel_data = h.get(rel, {})
            val_data = h.get(f"val_{rel}", {})
            if isinstance(rel_data, dict):
                train_losses.append(rel_data.get("total", 0.0))
            else:
                train_losses.append(0.0)
            if isinstance(val_data, dict):
                val_losses.append(val_data.get("total", 0.0))
            else:
                val_losses.append(0.0)
        if any(l > 0 for l in train_losses):
            ax.plot(epochs, train_losses, label=f"{rel.replace('_', '↔')} (train)", linestyle='-', marker='o', markersize=3)
        if any(l > 0 for l in val_losses):
            ax.plot(epochs, val_losses, label=f"{rel.replace('_', '↔')} (val)", linestyle='--', marker='s', markersize=3)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training vs Validation Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 5: Learning rate over epochs
    ax = axes[4]
    lrs = [h.get("learning_rate", 0.0) for h in history]
    if any(lr > 0 for lr in lrs):
        ax.plot(epochs, lrs, label="Learning Rate", color='green', marker='o', markersize=4)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Learning Rate")
        ax.set_title("Learning Rate Schedule")
        ax.set_yscale('log')  # Log scale for better visualization
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # Plot 6: Gradient norm over epochs (average per epoch)
    ax = axes[5]
    # Extract gradient norms from history (need to average them per epoch)
    grad_norms_by_epoch = {}
    for h in history:
        epoch = h.get("epoch", 0)
        # Look for grad_norm in relationship stats (if tracked)
        grad_norms = []
        for rel in relationships:
            rel_data = h.get(rel, {})
            if isinstance(rel_data, dict) and "grad_norm" in rel_data:
                grad_norms.append(rel_data["grad_norm"])
        if grad_norms:
            grad_norms_by_epoch[epoch] = sum(grad_norms) / len(grad_norms)
    
    if grad_norms_by_epoch:
        epochs_with_grad = sorted(grad_norms_by_epoch.keys())
        grad_norms_values = [grad_norms_by_epoch[e] for e in epochs_with_grad]
        ax.plot(epochs_with_grad, grad_norms_values, label="Gradient Norm", color='red', marker='s', markersize=4)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Gradient Norm")
        ax.set_title("Gradient Norm (Average)")
        ax.set_yscale('log')  # Log scale for better visualization
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # Plot 7: mAP metrics over epochs (only plot epochs where mAP was computed)
    ax = axes[6]
    map_data = {}  # {rel_key: [(epoch, map_value), ...]}
    
    for rel_key in ["road_building", "road_cell", "building_cell"]:
        map_data[rel_key] = []
        for h in history:
            epoch_num = h.get("epoch", 0)
            map_metrics = h.get("map_metrics", {})
            
            # Check if map_metrics is not empty (means mAP was computed this epoch)
            if map_metrics:
                rel_metrics = map_metrics.get(rel_key, {})
                map_val = rel_metrics.get("map")
                
                # Only add if we have a valid mAP value (even if 0.0, as long as it was computed)
                if map_val is not None:
                    map_data[rel_key].append((epoch_num, map_val))
    
    # Plot only relationships that have data
    has_any_data = False
    for rel_key, data_points in map_data.items():
        if data_points:
            has_any_data = True
            epochs_plot = [e for e, m in data_points]
            maps_plot = [m for e, m in data_points]
            ax.plot(epochs_plot, maps_plot, label=rel_key.replace("_", "↔"), marker='o', markersize=4, linewidth=2)
    
    if has_any_data:
        ax.set_xlabel("Epoch")
        ax.set_ylabel("mAP")
        ax.set_title("mAP Metrics over Epochs")
        ax.legend()
        ax.grid(True, alpha=0.3)
        # Set y-axis to start from 0 for better visualization
        ax.set_ylim(bottom=0)
    else:
        # No mAP data available - show helpful message
        ax.text(0.5, 0.5, 
                "No mAP data available\n\n"
                "mAP is computed every eval_interval epochs\n"
                "(default: every 5 epochs)\n\n"
                "To see mAP data:\n"
                "1. Wait for eval_interval epochs\n"
                "2. Or set eval_interval=1 in config", 
                ha='center', va='center', transform=ax.transAxes, fontsize=9, 
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
                family='monospace')
        ax.set_xlabel("Epoch")
        ax.set_ylabel("mAP")
        ax.set_title("mAP Metrics over Epochs (No Data)")
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / "loss_per_relationship.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✓ Saved comprehensive plots to {output_dir / 'loss_per_relationship.png'}")


def save_metrics_to_file(
    metrics: Dict[str, Any],
    output_dir: Path,
    filename: str,
    epoch: Optional[int] = None,
    step: Optional[int] = None,
) -> None:
    """Save metrics to JSON file."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    import json
    
    # Add epoch/step info with actual timestamp
    from datetime import datetime
    metrics_with_meta = {
        "epoch": epoch,
        "step": step,
        "timestamp": datetime.now().isoformat(),  # Actual timestamp
        **metrics,
    }
    
    filepath = output_dir / filename
    with open(filepath, 'w') as f:
        json.dump(metrics_with_meta, f, indent=2)


def save_metrics_csv(
    history: List[Dict],
    output_dir: Path,
    filename: str = "metrics.csv",
) -> None:
    """Save metrics history to CSV file."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    import pandas as pd
    
    rows = []
    for h in history:
        epoch = h.get("epoch", 0)
        row = {"epoch": epoch}
        
        # Add losses for each relationship
        for rel in ["road_build", "road_cell", "build_cell"]:
            rel_data = h.get(rel, {})
            if isinstance(rel_data, dict):
                row[f"{rel}_total"] = rel_data.get("total", 0.0)
                row[f"{rel}_cycle"] = rel_data.get("cycle", 0.0)
                row[f"{rel}_prim_a"] = rel_data.get("prim_a", 0.0)
                row[f"{rel}_prim_b"] = rel_data.get("prim_b", 0.0)
            else:
                row[f"{rel}_total"] = 0.0
                row[f"{rel}_cycle"] = 0.0
                row[f"{rel}_prim_a"] = 0.0
                row[f"{rel}_prim_b"] = 0.0
        
        # Add validation losses
        for rel in ["road_build", "road_cell", "build_cell"]:
            val_data = h.get(f"val_{rel}", {})
            if isinstance(val_data, dict):
                row[f"val_{rel}_total"] = val_data.get("total", 0.0)
            else:
                row[f"val_{rel}_total"] = 0.0
        
        # Add recall metrics
        recall_metrics = h.get("recall_metrics", {})
        for rel_key, recall_data in recall_metrics.items():
            if isinstance(recall_data, dict):
                for metric_name, metric_value in recall_data.items():
                    row[f"{rel_key}_{metric_name}"] = metric_value
        
        # Add mAP metrics
        map_metrics = h.get("map_metrics", {})
        for rel_key, map_data in map_metrics.items():
            if isinstance(map_data, dict):
                for metric_name, metric_value in map_data.items():
                    row[f"{rel_key}_{metric_name}"] = metric_value
        
        # Add learning rate
        row["learning_rate"] = h.get("learning_rate", 0.0)
        
        # Add gradient norm (from epoch summary)
        row["grad_norm_avg"] = h.get("grad_norm_avg", 0.0)
        # Add gradient collapse status
        collapse_status = h.get("grad_collapse_status", {})
        row["grad_collapse_vanishing"] = collapse_status.get("vanishing", False)
        row["grad_collapse_exploding"] = collapse_status.get("exploding", False)
        row["grad_collapse_stable"] = collapse_status.get("stable", True)
        
        rows.append(row)
    
    df = pd.DataFrame(rows)
    df.to_csv(output_dir / filename, index=False)
    print(f"✓ Saved metrics CSV to {output_dir / filename}")


def average_nested_dict(dicts: List[Dict[str, Union[float, Dict]]]) -> Dict[str, Union[float, Dict]]:
    result: Dict[str, Union[float, Dict]] = {}
    all_keys = set()
    for d in dicts:
        all_keys.update(d.keys())
    for key in all_keys:
        values = [d[key] for d in dicts if key in d]
        if not values:
            continue
        first = values[0]
        if isinstance(first, dict):
            result[key] = average_nested_dict(values)  # type: ignore[arg-type]
        else:
            result[key] = float(sum(values) / len(values))  # type: ignore[assignment]
    return result


def summarize_stats(stats_list: List[Dict[str, Union[float, Dict]]]) -> Dict[str, Union[float, Dict]]:
    if not stats_list:
        return {}
    return average_nested_dict(stats_list)


# ------------------------------------------------------------------
# Checkpointing functions
# ------------------------------------------------------------------

def save_direction2_checkpoint(
    model: "CrossDomainTransferModel",
    optimizer: torch.optim.Optimizer,
    scheduler: Union[torch.optim.lr_scheduler.ReduceLROnPlateau, "WarmupCosineScheduler"],
    history: List[Dict],
    epoch: int,
    config: TrainingConfig,
    checkpoint_path: Union[str, Path],
    additional_info: Optional[Dict] = None,
) -> None:
    """Save a Direction 2 training checkpoint."""
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Save scheduler state - handle both ReduceLROnPlateau and WarmupCosineScheduler
    if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
        # ReduceLROnPlateau doesn't have state_dict, so we save scheduler attributes manually
        scheduler_state = {
            "type": "ReduceLROnPlateau",
            "mode": scheduler.mode,
            "factor": scheduler.factor,
            "patience": scheduler.patience,
            "threshold": scheduler.threshold,
            "threshold_mode": scheduler.threshold_mode,
            "cooldown": scheduler.cooldown,
            "eps": scheduler.eps,
            "best": scheduler.best,
            "num_bad_epochs": scheduler.num_bad_epochs,
            "last_epoch": scheduler.last_epoch,
            "_last_lr": getattr(scheduler, "_last_lr", None),
        }
        # min_lr might not exist (it's a list/parameter group attribute, not a direct attribute)
        if hasattr(scheduler, "min_lr"):
            scheduler_state["min_lr"] = scheduler.min_lr
    else:
        # WarmupCosineScheduler - save its state
        scheduler_state = {
            "type": "WarmupCosineScheduler",
            "warmup_epochs": scheduler.warmup_epochs,
            "total_epochs": scheduler.total_epochs,
            "min_lr": scheduler.min_lr,
            "warmup_start_lr": scheduler.warmup_start_lr,
            "base_lrs": scheduler.base_lrs,
            "current_epoch": scheduler.current_epoch,
        }
    
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state": scheduler_state,
        "history": history,
        "config": asdict(config),
        "additional_info": additional_info or {},
    }
    
    torch.save(checkpoint, checkpoint_path)
    print(f"✓ Saved checkpoint to {checkpoint_path} (epoch {epoch})")


def load_direction2_checkpoint(
    checkpoint_path: Union[str, Path],
    model: "CrossDomainTransferModel",
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Union[torch.optim.lr_scheduler.ReduceLROnPlateau, "WarmupCosineScheduler"]] = None,
) -> Tuple[int, List[Dict], Optional[Dict]]:
    """Load a Direction 2 training checkpoint."""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    
    # Restore scheduler state - handle both types
    if scheduler is not None and "scheduler_state" in checkpoint:
        sched_state = checkpoint["scheduler_state"]
        sched_type = sched_state.get("type", "ReduceLROnPlateau")  # Default for old checkpoints
        
        if sched_type == "ReduceLROnPlateau" and isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            # Restore ReduceLROnPlateau state manually
            scheduler.best = sched_state.get("best", float("inf"))
            scheduler.num_bad_epochs = sched_state.get("num_bad_epochs", 0)
            scheduler.last_epoch = sched_state.get("last_epoch", -1)
            if "_last_lr" in sched_state and sched_state["_last_lr"] is not None:
                scheduler._last_lr = sched_state["_last_lr"]
            # Note: mode, factor, patience, etc. are set at init and shouldn't change
        elif sched_type == "WarmupCosineScheduler" and hasattr(scheduler, "warmup_epochs"):
            # Restore WarmupCosineScheduler state
            scheduler.warmup_epochs = sched_state.get("warmup_epochs", scheduler.warmup_epochs)
            scheduler.total_epochs = sched_state.get("total_epochs", scheduler.total_epochs)
            scheduler.min_lr = sched_state.get("min_lr", scheduler.min_lr)
            scheduler.warmup_start_lr = sched_state.get("warmup_start_lr", scheduler.warmup_start_lr)
            scheduler.base_lrs = sched_state.get("base_lrs", scheduler.base_lrs)
            scheduler.current_epoch = sched_state.get("current_epoch", scheduler.current_epoch)
    
    epoch = checkpoint.get("epoch", 0)
    history = checkpoint.get("history", [])
    additional_info = checkpoint.get("additional_info", {})
    
    print(f"✓ Loaded checkpoint from {checkpoint_path} (epoch {epoch})")
    return epoch, history, additional_info


def run_training(config: TrainingConfig) -> Tuple[CrossDomainTransferModel, List[Dict[str, Dict[str, float]]]]:
    if config.road_image_root and config.road_image_root.exists():
        road_dataset = RoadImageDataset(config.road_image_root, size=config.road_image_size)
        print(f"✓ Found {len(road_dataset):,} road images from {config.road_image_root}")
    else:
        road_dataset = RoadSyntheticDataset(n=config.road_synthetic_count)
        print(f"✓ Using {len(road_dataset):,} synthetic road images")

    building_paths = collect_images(config.ade_root, (".jpg", ".jpeg", ".png"))
    if building_paths:
        print(f"✓ Found {len(building_paths):,} building images from ADE20K")
        building_dataset = SimpleImageDataset(building_paths)
    else:
        print(f"⚠ ADE20K path '{config.ade_root}' missing or empty; falling back to 3 Gaussian noise images.")
        building_dataset = SimpleImageDataset([
            Image.fromarray((np.random.rand(512, 512, 3) * 255).astype(np.uint8))
            for _ in range(3)
        ])

    cell_paths = collect_images(config.bbbc_root, (".png", ".jpg", ".jpeg", ".tif", ".tiff"))
    if cell_paths:
        print(f"✓ Found {len(cell_paths):,} cell images from BBBC021")
        cell_dataset = SimpleImageDataset(cell_paths)
    else:
        print(f"⚠ BBBC021 path '{config.bbbc_root}' missing or empty; falling back to 3 Gaussian noise images.")
        cell_dataset = SimpleImageDataset([
            Image.fromarray((np.random.rand(256, 256, 3) * 255).astype(np.uint8))
            for _ in range(3)
        ])

    # Split datasets into train/val
    from torch.utils.data import random_split
    
    val_split = config.val_split
    road_val_size = int(len(road_dataset) * val_split)
    road_train_size = len(road_dataset) - road_val_size
    road_train_dataset, road_val_dataset = random_split(road_dataset, [road_train_size, road_val_size], generator=torch.Generator().manual_seed(42))
    
    building_val_size = int(len(building_dataset) * val_split)
    building_train_size = len(building_dataset) - building_val_size
    building_train_dataset, building_val_dataset = random_split(building_dataset, [building_train_size, building_val_size], generator=torch.Generator().manual_seed(42))
    
    cell_val_size = int(len(cell_dataset) * val_split)
    cell_train_size = len(cell_dataset) - cell_val_size
    cell_train_dataset, cell_val_dataset = random_split(cell_dataset, [cell_train_size, cell_val_size], generator=torch.Generator().manual_seed(42))
    
    road_loader = DataLoader(
        road_train_dataset,
        batch_size=config.road_batch_size,
        shuffle=True,
        collate_fn=identity_collate,
        num_workers=0,
    )
    road_val_loader = DataLoader(
        road_val_dataset,
        batch_size=config.road_batch_size,
        shuffle=False,
        collate_fn=identity_collate,
        num_workers=0,
    )
    building_loader = DataLoader(
        building_train_dataset,
        batch_size=config.building_batch_size,
        shuffle=True,
        collate_fn=identity_collate,
        num_workers=0,
    )
    building_val_loader = DataLoader(
        building_val_dataset,
        batch_size=config.building_batch_size,
        shuffle=False,
        collate_fn=identity_collate,
        num_workers=0,
    )
    cell_loader = DataLoader(
        cell_train_dataset,
        batch_size=config.cell_batch_size,
        shuffle=True,
        collate_fn=identity_collate,
        num_workers=0,
    )
    cell_val_loader = DataLoader(
        cell_val_dataset,
        batch_size=config.cell_batch_size,
        shuffle=False,
        collate_fn=identity_collate,
        num_workers=0,
    )

    # Log dataset sizes
    print(f"\n{'='*60}")
    print(f"Dataset Sizes (Train / Val):")
    print(f"  Road:     {road_train_size:,} / {road_val_size:,} images → {len(road_loader)} / {len(road_val_loader)} batches/epoch (batch_size={config.road_batch_size})")
    print(f"  Building: {building_train_size:,} / {building_val_size:,} images → {len(building_loader)} / {len(building_val_loader)} batches/epoch (batch_size={config.building_batch_size})")
    print(f"  Cell:     {cell_train_size:,} / {cell_val_size:,} images → {len(cell_loader)} / {len(cell_val_loader)} batches/epoch (batch_size={config.cell_batch_size})")
    num_steps_per_epoch = min(len(road_loader), len(building_loader), len(cell_loader))
    total_images_per_epoch = (
        num_steps_per_epoch * config.road_batch_size +
        num_steps_per_epoch * config.building_batch_size +
        num_steps_per_epoch * config.cell_batch_size
    )
    print(f"\nTraining Configuration:")
    print(f"  Steps per epoch: {num_steps_per_epoch}")
    print(f"  Total images per epoch: {total_images_per_epoch} ({num_steps_per_epoch * config.road_batch_size} road + {num_steps_per_epoch * config.building_batch_size} building + {num_steps_per_epoch * config.cell_batch_size} cell)")
    print(f"  Epochs: {config.epochs}")
    print(f"  Total training steps: {num_steps_per_epoch * config.epochs}")
    print(f"  Total images seen: {total_images_per_epoch * config.epochs:,}")
    print(f"{'='*60}\n")

    dir1_ckpt = config.direction1_checkpoint or os.environ.get("DIRECTION1_CHECKPOINT")
    dir1_module = config.direction1_module_path or os.environ.get("DIRECTION1_MODULE")

    if dir1_ckpt:
        road_encoder: nn.Module = Direction1RoadEncoder(
            checkpoint_path=dir1_ckpt,
            module_path=dir1_module,
            device=device,
        )
    else:
        road_encoder = RoadTokenEncoder().to(device)
    building_encoder = BuildingTokenEncoder().to(device)
    cell_encoder = CellTokenEncoder().to(device)

    # Get samples from train datasets (after split)
    sample_road = prepare_road_batch([road_train_dataset[0]], road_encoder)
    sample_build = prepare_image_batch([building_train_dataset[0]], building_encoder, "building")
    sample_cell = prepare_image_batch([cell_train_dataset[0]], cell_encoder, "cell")

    domain_configs = {
        "road": DomainAdapterConfig(d_in=sample_road.tokens.size(-1), d_primitive=config.d_primitive, name="road"),
        "building": DomainAdapterConfig(d_in=sample_build.tokens.size(-1), d_primitive=config.d_primitive, name="building"),
        "cell": DomainAdapterConfig(d_in=sample_cell.tokens.size(-1), d_primitive=config.d_primitive, name="cell"),
    }

    model = CrossDomainTransferModel(
        domain_configs,
        d_primitive=config.d_primitive,
        heads=config.num_heads,
        layers=config.num_layers,
        dropout=config.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    
    # Set up mixed precision training
    scaler = torch.amp.GradScaler("cuda", enabled=config.use_amp) if device.type == "cuda" and config.use_amp else None
    
    # Use cosine scheduler with warmup if enabled, otherwise use ReduceLROnPlateau
    if config.use_cosine_scheduler:
        # Create custom warmup + cosine scheduler
        class WarmupCosineScheduler:
            def __init__(self, optimizer, warmup_epochs, total_epochs, min_lr, warmup_start_lr=1e-7, warmup_steps=0):
                self.optimizer = optimizer
                self.warmup_epochs = warmup_epochs
                self.total_epochs = total_epochs
                self.min_lr = min_lr
                self.warmup_start_lr = warmup_start_lr
                self.warmup_steps = warmup_steps
                self.base_lrs = [group['lr'] for group in optimizer.param_groups]
                self.current_epoch = 0
                self.current_step = 0
            def step(self, epoch=None, step=None, steps_per_epoch=None):
                """Step scheduler by epoch or by step (for step-based warmup)."""
                if step is not None and steps_per_epoch is not None and self.warmup_steps > 0:
                    # Step-based warmup (e.g., 500 steps)
                    total_step = (epoch - 1) * steps_per_epoch + step if epoch else step
                    self.current_step = total_step
                    if total_step < self.warmup_steps:
                        lr_scale = (total_step + 1) / self.warmup_steps
                        warmup_lr = self.warmup_start_lr + (self.base_lrs[0] - self.warmup_start_lr) * lr_scale
                        for param_group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
                            param_group['lr'] = warmup_lr
                        return warmup_lr
                    # After warmup, use epoch-based cosine
                    if epoch is not None:
                        self.current_epoch = epoch
                elif epoch is not None:
                    self.current_epoch = epoch
                elif epoch is None:
                    epoch = self.current_epoch
                
                # Epoch-based scheduling
                if epoch < self.warmup_epochs:
                    lr_scale = (epoch + 1) / self.warmup_epochs
                    warmup_lr = self.warmup_start_lr + (self.base_lrs[0] - self.warmup_start_lr) * lr_scale
                    for param_group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
                        param_group['lr'] = warmup_lr
                else:
                    import math
                    # Cosine decay: warmup to base_lr (1e-4), then decay to min_lr_final (3e-5) by epoch 10
                    # After epoch 10, continue decaying to min_lr
                    if epoch <= 10:
                        # Decay from base_lr (1e-4) to min_lr_final (3e-5) by epoch 10
                        progress = (epoch - self.warmup_epochs) / (10 - self.warmup_epochs) if self.warmup_epochs < 10 else 1.0
                        progress = min(progress, 1.0)
                        cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
                        target_lr = self.min_lr + (self.base_lrs[0] - self.min_lr) * cosine_decay
                        # Ensure we reach min_lr_final (3e-5) by epoch 10
                        # min_lr is set to min_lr_final in the scheduler initialization
                        if epoch == 10:
                            target_lr = self.min_lr  # Should be 3e-5 (min_lr_final)
                    else:
                        # After epoch 10, continue decaying from 3e-5 to min_lr
                        progress = (epoch - 10) / (self.total_epochs - 10) if self.total_epochs > 10 else 1.0
                        progress = min(progress, 1.0)
                        cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
                        target_lr = self.min_lr + (3e-5 - self.min_lr) * cosine_decay
                    
                    for param_group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
                        param_group['lr'] = target_lr
                return self.optimizer.param_groups[0]['lr']
            def get_last_lr(self):
                return [group['lr'] for group in self.optimizer.param_groups]
        
        # Calculate warmup steps (5% of total steps) - need to do this after num_steps_per_epoch is known
        # This will be recalculated later, but we need a placeholder here
        scheduler = WarmupCosineScheduler(
            optimizer, 
            warmup_epochs=config.warmup_epochs,
            total_epochs=config.epochs,
            min_lr=config.min_lr_final,  # Use min_lr_final (3e-5) instead of min_lr
            warmup_steps=config.warmup_steps,  # Will be updated with calculated value
        )
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    history: List[Dict[str, Dict[str, float]]] = []
    start_epoch = 1
    
    # Early stopping and best model tracking (persist across epochs)
    best_metric_value = float('inf')  # Lower is better for loss
    best_epoch = 0
    patience_counter = 0
    
    # Gradient norm collapse tracking (persist across epochs)
    grad_norm_history: List[float] = []  # Track gradient norms over time

    # Load checkpoint if resuming
    if config.resume_from_checkpoint:
        checkpoint_path = Path(config.resume_from_checkpoint)
        if checkpoint_path.exists():
            start_epoch, history, _ = load_direction2_checkpoint(
                checkpoint_path, model, optimizer, scheduler
            )
            start_epoch += 1  # Resume from next epoch
            print(f"Resuming training from epoch {start_epoch}")
            # Restore best model tracking from history
            if history:
                best_epoch = max([h.get("best_epoch", 0) for h in history], default=0)
                best_metric_value = min([h.get("best_metric_value", float('inf')) for h in history], default=float('inf'))
                patience_counter = max([h.get("patience_counter", 0) for h in history], default=0)
                print(f"Resuming best model tracking: epoch {best_epoch}, metric={best_metric_value:.4f}, patience={patience_counter}")
        else:
            print(f"⚠ Warning: Checkpoint {checkpoint_path} not found, starting from scratch")

    # Set up checkpoint directory
    if config.checkpoint_dir is None:
        checkpoint_dir = Path("/content/drive/MyDrive/UDP Research/weights") if str(Path.cwd()).startswith("/content") else Path("./weights")
    else:
        checkpoint_dir = Path(config.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    # Set up log directory
    if config.log_dir is None:
        log_dir = Path("./logs")
    else:
        log_dir = Path(config.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"✓ Log directory: {log_dir}")

    # Set up signal handlers and atexit for saving on interruption
    # Use a mutable container to track the latest checkpoint path
    checkpoint_state = {"last_path": None, "model": model, "optimizer": optimizer, 
                        "scheduler": scheduler, "history": history, "config": config, "epoch": 0}
    
    def save_on_exit():
        """Save checkpoint on exit/interruption."""
        try:
            # Always save on exit, even if no checkpoint was saved yet
            if checkpoint_state["last_path"] is None:
                # Create a new checkpoint path
                exit_checkpoint_path = checkpoint_dir / f"{config.checkpoint_prefix}_exit_epoch_{checkpoint_state['epoch']:03d}.pt"
            else:
                exit_checkpoint_path = checkpoint_state["last_path"]
            
            save_direction2_checkpoint(
                checkpoint_state["model"], checkpoint_state["optimizer"], 
                checkpoint_state["scheduler"], checkpoint_state["history"], 
                checkpoint_state["epoch"], checkpoint_state["config"],
                exit_checkpoint_path, 
                additional_info={"exit_reason": "interrupted"}
            )
            print("✓ Checkpoint saved on exit")
        except Exception as e:
            print(f"⚠ Failed to save checkpoint on exit: {e}")
    
    def signal_handler(signum, frame):
        """Handle interrupt signals."""
        print(f"\n⚠ Received signal {signum}, saving checkpoint...")
        save_on_exit()
        sys.exit(0)
    
    # Register handlers
    atexit.register(save_on_exit)
    try:
        if hasattr(signal, 'SIGINT'):
            signal.signal(signal.SIGINT, signal_handler)
        if hasattr(signal, 'SIGTERM'):
            signal.signal(signal.SIGTERM, signal_handler)
    except (ValueError, OSError):
        # Signal handlers may not work in all environments (e.g., some notebook environments)
        pass

    # Make primitive scaling trainable parameters with better initialization
    # Initialize with slight boosts for road/boundary and building/spatial
    initial_scaling = {
        "road": 1.1,  # Boost road primitives
        "building": 1.15,  # Boost building/spatial primitives
        "cell": 1.0,  # Keep cell at baseline
    }
    primitive_scaling_params = nn.ParameterDict({
        domain: nn.Parameter(torch.tensor(
            float(config.primitive_scaling.get(domain, initial_scaling.get(domain, 1.0))), 
            device=device
        ))
        for domain in ["road", "building", "cell"]
    })
    # Add to optimizer with slightly lower LR for scaling factors (they're more sensitive)
    optimizer.add_param_group({"params": list(primitive_scaling_params.values()), "lr": config.lr * 0.5})
    print(f"Primitive scaling factors (trainable): {[f'{k}={v.item():.3f}' for k, v in primitive_scaling_params.items()]}")

    for epoch in range(start_epoch, config.epochs + 1):
        checkpoint_state["epoch"] = epoch
        checkpoint_state["history"] = history
        model.train()
        road_iter = iter(road_loader)
        build_iter = iter(building_loader)
        cell_iter = iter(cell_loader)
        num_steps = min(len(road_loader), len(building_loader), len(cell_loader))

        stats_rb_epoch: List[Dict[str, float]] = []
        stats_rc_epoch: List[Dict[str, float]] = []
        stats_bc_epoch: List[Dict[str, float]] = []

        # Freeze/unfreeze backbones based on epoch
        if epoch == config.freeze_backbones_after_epoch + 1:
            # Freeze backbones after epoch 2 (start of epoch 3)
            print(f"\n🔒 Freezing backbones (epoch {epoch}): Training only adapters + primitive heads")
            for encoder in [road_encoder, building_encoder, cell_encoder]:
                for param in encoder.parameters():
                    param.requires_grad = False
        elif epoch == config.freeze_backbones_until_epoch + 1:
            # Unfreeze backbones at epoch 7 (start of epoch 7, if freeze_backbones_until_epoch=6)
            if config.freeze_backbones_until_epoch > config.freeze_backbones_after_epoch:
                print(f"\n🔓 Unfreezing backbones (epoch {epoch}): Resuming full training")
                for encoder in [road_encoder, building_encoder, cell_encoder]:
                    for param in encoder.parameters():
                        param.requires_grad = True
        
        for step in range(num_steps):
            road_raw = next(road_iter)
            build_raw = next(build_iter)
            cell_raw = next(cell_iter)

            road_batch = prepare_road_batch(road_raw, road_encoder)
            building_batch = prepare_image_batch(build_raw, building_encoder, "building")
            
            # Update scheduler by step (for step-based warmup)
            if config.use_cosine_scheduler and hasattr(scheduler, 'step'):
                scheduler.step(epoch=epoch, step=step, steps_per_epoch=num_steps)
            
            stats_rb = training_step(
                model,
                optimizer,
                domain_batch_to_bundle("road", road_batch),
                domain_batch_to_bundle("building", building_batch),
                lambda_cycle=config.lambda_cycle,
                lambda_prim=config.lambda_prim,
                primitive_scaling=primitive_scaling_params,
                ablation_sizes=config.primitive_ablation_sizes,
                scaler=scaler,
                use_amp=config.use_amp,
                max_grad_norm=config.max_grad_norm,
                clamp_logits=config.clamp_logits,
                clamp_value=config.clamp_value,
                normalize_loss_by_batch=config.normalize_loss_by_batch,
                relation_weights=config.relation_weights,
                lambda_aux=config.lambda_aux,
                primitive_weights=config.primitive_weights,
                lambda_cross_k=config.lambda_cross_k,
            )
            stats_rb_epoch.append(stats_rb)

            road_batch = prepare_road_batch(road_raw, road_encoder)
            cell_batch = prepare_image_batch(cell_raw, cell_encoder, "cell")
            stats_rc = training_step(
                model,
                optimizer,
                domain_batch_to_bundle("road", road_batch),
                domain_batch_to_bundle("cell", cell_batch),
                lambda_cycle=config.lambda_cycle,
                lambda_prim=config.lambda_prim,
                primitive_scaling=primitive_scaling_params,
                ablation_sizes=config.primitive_ablation_sizes,
                scaler=scaler,
                use_amp=config.use_amp,
                max_grad_norm=config.max_grad_norm,
                clamp_logits=config.clamp_logits,
                clamp_value=config.clamp_value,
                normalize_loss_by_batch=config.normalize_loss_by_batch,
                relation_weights=config.relation_weights,
                lambda_aux=config.lambda_aux,
                primitive_weights=config.primitive_weights,
                lambda_cross_k=config.lambda_cross_k,
            )
            stats_rc_epoch.append(stats_rc)

            if config.train_build_cell:
                building_batch = prepare_image_batch(build_raw, building_encoder, "building")
                cell_batch = prepare_image_batch(cell_raw, cell_encoder, "cell")
                stats_bc = training_step(
                    model,
                    optimizer,
                    domain_batch_to_bundle("building", building_batch),
                    domain_batch_to_bundle("cell", cell_batch),
                    lambda_cycle=config.lambda_cycle,
                    lambda_prim=config.lambda_prim,
                    primitive_scaling=primitive_scaling_params,
                    ablation_sizes=config.primitive_ablation_sizes,
                    scaler=scaler,
                    use_amp=config.use_amp,
                    max_grad_norm=config.max_grad_norm,
                    clamp_logits=config.clamp_logits,
                    clamp_value=config.clamp_value,
                    normalize_loss_by_batch=config.normalize_loss_by_batch,
                    relation_weights=config.relation_weights,
                    lambda_aux=config.lambda_aux,
                    primitive_weights=config.primitive_weights,
                    lambda_cross_k=config.lambda_cross_k,
                )
                stats_bc_epoch.append(stats_bc)
            else:
                stats_bc = None

            # Update scheduler by step if using step-based warmup
            if config.use_cosine_scheduler and hasattr(scheduler, 'warmup_steps') and scheduler.warmup_steps > 0:
                scheduler.step(epoch=epoch, step=step, steps_per_epoch=num_steps)
            
            # Save step-level metrics if enabled
            if config.save_metrics_every_n_steps > 0 and step % config.save_metrics_every_n_steps == 0:
                step_metrics = {
                    "road_build": stats_rb,
                    "road_cell": stats_rc,
                    "build_cell": stats_bc if stats_bc else {},
                }
                save_metrics_to_file(
                    step_metrics,
                    log_dir,
                    f"step_metrics_epoch_{epoch:03d}_step_{step:04d}.json",
                    epoch=epoch,
                    step=step,
                )
            
            if step % config.log_interval == 0:
                log_msg = (
                    f"[epoch {epoch:02d} step {step:04d}] "
                    f"road↔build total {stats_rb['total']:.4f}, "
                    f"road↔cell total {stats_rc['total']:.4f}"
                )
                if stats_bc is not None:
                    log_msg += f", build↔cell total {stats_bc['total']:.4f}"
                if config.lambda_aux > 0 and 'aux' in stats_rb:
                    log_msg += f" | aux {stats_rb.get('aux', 0):.4f}"
                if config.lambda_cross_k > 0 and 'cross_k' in stats_rb:
                    log_msg += f" | cross_k {stats_rb.get('cross_k', 0):.4f}"

                def format_domain(stats_dict: Dict[str, Union[float, Dict]], domain: str, suffix: str = "") -> Optional[str]:
                    means = stats_dict.get("primitive_means", {}).get(domain, {})  # type: ignore[index]
                    if not means:
                        return None
                    eff = stats_dict.get("primitive_effective", {}).get(domain, float("nan"))  # type: ignore[index]
                    top_items = sorted(means.items(), key=lambda kv: kv[1], reverse=True)[:2]
                    pieces = []
                    for name, val in top_items:
                        label = PRIMITIVE_LABEL.get(name, name).split()[0]
                        pieces.append(f"{label}={val:.2f}")
                    return f"{domain}{suffix}[{' '.join(pieces)}]eff={eff:.2f}"

                domain_logs: List[str] = []
                entries = [
                    ("road", stats_rb, ""),
                    ("building", stats_rb, ""),
                    ("road", stats_rc, "~"),
                    ("cell", stats_rc, ""),
                ]
                if stats_bc is not None:
                    entries.extend([
                        ("building", stats_bc, "*"),
                        ("cell", stats_bc, "*"),
                    ])
                for domain_name, stats_dict, suffix in entries:
                    formatted = format_domain(stats_dict, domain_name, suffix=suffix)
                    if formatted:
                        domain_logs.append(formatted)
                subset_info = stats_rb.get("subset_totals", {})
                if subset_info:
                    subset_msg = " ".join(f"k={k}:{subset_info[k]:.3f}" for k in sorted(subset_info))
                    log_msg += f" | rb_ablate[{subset_msg}]"
                subset_info = stats_rc.get("subset_totals", {})
                if subset_info:
                    subset_msg = " ".join(f"k={k}:{subset_info[k]:.3f}" for k in sorted(subset_info))
                    log_msg += f" | rc_ablate[{subset_msg}]"
                if stats_bc is not None and stats_bc.get("subset_totals"):
                    subset_info = stats_bc["subset_totals"]
                    subset_msg = " ".join(f"k={k}:{subset_info[k]:.3f}" for k in sorted(subset_info))
                    log_msg += f" | bc_ablate[{subset_msg}]"
                if domain_logs:
                    log_msg += " | " + " ".join(domain_logs)

                print(log_msg)

        summary_rb = summarize_stats(stats_rb_epoch)
        summary_rc = summarize_stats(stats_rc_epoch)
        summary_bc = summarize_stats(stats_bc_epoch)
        
        # Collect gradient norms from this epoch and detect collapse
        epoch_grad_norms = []
        for stats_dict in [stats_rb_epoch, stats_rc_epoch, stats_bc_epoch]:
            for step_stats in stats_dict:
                if 'grad_norm' in step_stats and step_stats['grad_norm'] > 0:
                    epoch_grad_norms.append(step_stats['grad_norm'])
        
        # Compute average gradient norm for this epoch
        avg_grad_norm = sum(epoch_grad_norms) / len(epoch_grad_norms) if epoch_grad_norms else 0.0
        grad_norm_history.append(avg_grad_norm)
        
        # Detect gradient norm collapse
        grad_collapse_status = {"vanishing": False, "exploding": False, "stable": True}
        if len(grad_norm_history) >= config.grad_norm_collapse_window:
            recent_norms = grad_norm_history[-config.grad_norm_collapse_window:]
            
            # Check for vanishing gradients (consistently very small)
            if all(n < config.grad_norm_collapse_threshold_low for n in recent_norms):
                grad_collapse_status["vanishing"] = True
                grad_collapse_status["stable"] = False
                print(f"⚠ WARNING: Gradient norm collapse detected (VANISHING gradients)!")
                print(f"   Last {config.grad_norm_collapse_window} epochs: {[f'{n:.2e}' for n in recent_norms]}")
                print(f"   All below threshold: {config.grad_norm_collapse_threshold_low:.2e}")
                print(f"   Possible causes: learning rate too high, model converged, or gradient clipping too aggressive")
                print(f"   Recommendations: reduce learning rate, check if training has converged, reduce gradient clipping")
            
            # Check for exploding gradients (consistently very large)
            if any(n > config.grad_norm_collapse_threshold_high for n in recent_norms):
                grad_collapse_status["exploding"] = True
                grad_collapse_status["stable"] = False
                print(f"⚠ WARNING: Gradient norm collapse detected (EXPLODING gradients)!")
                print(f"   Last {config.grad_norm_collapse_window} epochs: {[f'{n:.2e}' for n in recent_norms]}")
                print(f"   Some above threshold: {config.grad_norm_collapse_threshold_high:.2e}")
                print(f"   Possible causes: learning rate too high, loss instability, or insufficient gradient clipping")
                print(f"   Recommendations: reduce learning rate, increase gradient clipping, reduce batch size, add gradient scaling")
            
            # Check for sudden drops (potential collapse indicator)
            if len(grad_norm_history) >= 2:
                prev_avg = grad_norm_history[-2] if len(grad_norm_history) >= 2 else 0.0
                if prev_avg > 1e-3 and avg_grad_norm < prev_avg * 0.1 and avg_grad_norm > 0:
                    print(f"⚠ WARNING: Sudden gradient norm drop detected!")
                    print(f"   Previous: {prev_avg:.2e} → Current: {avg_grad_norm:.2e} (drop of {prev_avg/avg_grad_norm:.1f}x)")
                    print(f"   This may indicate vanishing gradients or model convergence")
            
            # Check for sudden spikes (potential instability)
            if len(grad_norm_history) >= 2:
                prev_avg = grad_norm_history[-2] if len(grad_norm_history) >= 2 else 0.0
                if prev_avg > 0 and avg_grad_norm > prev_avg * 10.0:
                    print(f"⚠ WARNING: Sudden gradient norm spike detected!")
                    print(f"   Previous: {prev_avg:.2e} → Current: {avg_grad_norm:.2e} (spike of {avg_grad_norm/prev_avg:.1f}x)")
                    print(f"   This may indicate exploding gradients or training instability")
        
        # Loss trend monitoring: check if losses are decreasing
        if len(history) > 0:
            prev_rb = history[-1].get("road_build", {}).get("total", float('inf'))
            prev_rc = history[-1].get("road_cell", {}).get("total", float('inf'))
            curr_rb = summary_rb.get("total", float('inf'))
            curr_rc = summary_rc.get("total", float('inf'))
            
            rb_improving = curr_rb < prev_rb
            rc_improving = curr_rc < prev_rc
            
            if not rb_improving and not rc_improving and epoch > 3:
                print(f"⚠ Warning: Losses not decreasing. Consider adjusting learning rate or loss weights.")
            elif rb_improving and rc_improving:
                print(f"✓ Losses decreasing: rb {prev_rb:.4f}→{curr_rb:.4f}, rc {prev_rc:.4f}→{curr_rc:.4f}")
        
        # Validation loop
        val_summary_rb = {}
        val_summary_rc = {}
        val_summary_bc = {}
        
        if epoch % config.val_interval == 0:
            model.eval()
            with torch.no_grad():
                val_road_iter = iter(road_val_loader)
                val_build_iter = iter(building_val_loader)
                val_cell_iter = iter(cell_val_loader)
                num_val_steps = min(len(road_val_loader), len(building_val_loader), len(cell_val_loader), 10)  # Limit to 10 steps for speed
                
                val_stats_rb_epoch = []
                val_stats_rc_epoch = []
                val_stats_bc_epoch = []
                
                # Fix seed for reproducibility in validation
                import random
                val_seed = 42 + epoch  # Deterministic but different per epoch
                random.seed(val_seed)
                torch.manual_seed(val_seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed(val_seed)
                
                for val_step in range(num_val_steps):
                    try:
                        road_raw = next(val_road_iter)
                        build_raw = next(val_build_iter)
                        cell_raw = next(val_cell_iter)
                        
                        road_batch = prepare_road_batch(road_raw, road_encoder)
                        building_batch = prepare_image_batch(build_raw, building_encoder, "building")
                        val_rb = validation_step(
                            model,
                            domain_batch_to_bundle("road", road_batch),
                            domain_batch_to_bundle("building", building_batch),
                            lambda_cycle=config.lambda_cycle,
                            lambda_prim=config.lambda_prim,
                            primitive_scaling=primitive_scaling_params,
                            relation_weights=config.relation_weights,
                        )
                        val_stats_rb_epoch.append(val_rb)
                        
                        road_batch = prepare_road_batch(road_raw, road_encoder)
                        cell_batch = prepare_image_batch(cell_raw, cell_encoder, "cell")
                        val_rc = validation_step(
                            model,
                            domain_batch_to_bundle("road", road_batch),
                            domain_batch_to_bundle("cell", cell_batch),
                            lambda_cycle=config.lambda_cycle,
                            lambda_prim=config.lambda_prim,
                            primitive_scaling=primitive_scaling_params,
                            relation_weights=config.relation_weights,
                        )
                        val_stats_rc_epoch.append(val_rc)
                        
                        if config.train_build_cell:
                            building_batch = prepare_image_batch(build_raw, building_encoder, "building")
                            cell_batch = prepare_image_batch(cell_raw, cell_encoder, "cell")
                            val_bc = validation_step(
                                model,
                                domain_batch_to_bundle("building", building_batch),
                                domain_batch_to_bundle("cell", cell_batch),
                                lambda_cycle=config.lambda_cycle,
                                lambda_prim=config.lambda_prim,
                                primitive_scaling=primitive_scaling_params,
                                relation_weights=config.relation_weights,
                            )
                            val_stats_bc_epoch.append(val_bc)
                    except StopIteration:
                        break
            
            val_summary_rb = summarize_stats(val_stats_rb_epoch) if val_stats_rb_epoch else {}
            val_summary_rc = summarize_stats(val_stats_rc_epoch) if val_stats_rc_epoch else {}
            val_summary_bc = summarize_stats(val_stats_bc_epoch) if val_stats_bc_epoch else {}
            model.train()

        # Update scheduler (cosine or ReduceLROnPlateau)
        # Note: For step-based warmup, scheduler is updated during training loop
        if config.use_cosine_scheduler:
            # Only update by epoch if not using step-based warmup
            if config.warmup_steps == 0 or not hasattr(scheduler, 'current_step'):
                scheduler.step(epoch)
        else:
            combined_cycle = []
            if summary_rb.get("cycle") is not None:
                combined_cycle.append(summary_rb["cycle"])
            if summary_rc.get("cycle") is not None:
                combined_cycle.append(summary_rc["cycle"])
            if summary_bc.get("cycle") is not None:
                combined_cycle.append(summary_bc["cycle"])
            avg_cycle = sum(combined_cycle) / max(len(combined_cycle), 1)
            scheduler.step(avg_cycle)
        
        # Compute mAP, precision, and recall metrics if enabled (every eval_interval epochs)
        # Also compute every epoch for baseline checkpoint at epoch 3
        recall_metrics = {}
        map_metrics = {}
        should_compute_metrics = (
            (config.compute_recall_metrics or config.compute_map_metrics) and 
            (epoch % config.eval_interval == 0 or epoch == config.save_baseline_at_epoch)
        )
        if should_compute_metrics:
            model.eval()
            with torch.no_grad():
                try:
                    # Compute mAP, precision, and recall using our function
                    if config.compute_map_metrics:
                        print(f"\n🔄 Computing mAP metrics (Epoch {epoch})...")
                        try:
                            map_rb = compute_retrieval_metrics(
                                model, road_loader, building_loader, "road", "building",
                                road_encoder, building_encoder, device, max_samples=50, top_k_list=[1, 5, 10]
                            )
                            map_rc = compute_retrieval_metrics(
                                model, road_loader, cell_loader, "road", "cell",
                                road_encoder, cell_encoder, device, max_samples=50, top_k_list=[1, 5, 10]
                            )
                            map_metrics = {
                                "road_building": map_rb,
                                "road_cell": map_rc,
                            }
                            if config.train_build_cell:
                                map_bc = compute_retrieval_metrics(
                                    model, building_loader, cell_loader, "building", "cell",
                                    building_encoder, cell_encoder, device, max_samples=50, top_k_list=[1, 5, 10]
                                )
                                map_metrics["building_cell"] = map_bc
                            
                            # Log mAP metrics immediately after computation
                            print(f"✓ mAP Metrics Computed (Epoch {epoch}):")
                            for rel_key, metrics in map_metrics.items():
                                if isinstance(metrics, dict) and 'map' in metrics:
                                    map_val = metrics.get('map', 0.0)
                                    print(f"  {rel_key}: mAP={map_val:.4f}, "
                                          f"P@1={metrics.get('precision@1', 0.0):.4f}, "
                                          f"R@1={metrics.get('recall@1', 0.0):.4f}, "
                                          f"R@5={metrics.get('recall@5', 0.0):.4f}, "
                                          f"R@10={metrics.get('recall@10', 0.0):.4f}")
                        except Exception as e:
                            print(f"⚠ Error computing mAP metrics: {e}")
                            import traceback
                            traceback.print_exc()
                            map_metrics = {}
                    
                    # Also compute recall metrics from direction2_eval if available
                    if config.compute_recall_metrics:
                        try:
                            from direction2_eval import cross_domain_retrieval_accuracy
                            # Evaluate on a subset for speed
                            recall_rb = cross_domain_retrieval_accuracy(
                                model, road_loader, building_loader, "road", "building",
                                road_encoder, building_encoder, top_k=[1, 5, 10], device=device, max_samples=20
                            )
                            recall_rc = cross_domain_retrieval_accuracy(
                                model, road_loader, cell_loader, "road", "cell",
                                road_encoder, cell_encoder, top_k=[1, 5, 10], device=device, max_samples=20
                            )
                            recall_metrics = {
                                "road_building": recall_rb,
                                "road_cell": recall_rc,
                            }
                            if config.train_build_cell:
                                recall_bc = cross_domain_retrieval_accuracy(
                                    model, building_loader, cell_loader, "building", "cell",
                                    building_encoder, cell_encoder, top_k=[1, 5, 10], device=device, max_samples=20
                                )
                                recall_metrics["building_cell"] = recall_bc
                            
                            # Log Recall@k metrics per pair per epoch
                            print(f"\n📈 Recall Metrics (Epoch {epoch}):")
                            for pair_key, recall_data in recall_metrics.items():
                                if isinstance(recall_data, dict):
                                    print(f"  {pair_key}: R@1={recall_data.get('top_1', 0.0):.4f}, "
                                          f"R@5={recall_data.get('top_5', 0.0):.4f}, "
                                          f"R@10={recall_data.get('top_10', 0.0):.4f}")
                        except Exception as e:
                            print(f"⚠ Error computing recall metrics from direction2_eval: {e}")
                            recall_metrics = {}
                except Exception as e:
                    print(f"⚠ Error computing retrieval metrics: {e}")
                    import traceback
                    traceback.print_exc()
                    if not map_metrics:  # Only reset if not already set
                        map_metrics = {}
                    if not recall_metrics:  # Only reset if not already set
                        recall_metrics = {}
            model.train()
        
        # Ensure map_metrics is always initialized (even if not computed this epoch)
        if not map_metrics:
            map_metrics = {}

        lr = scheduler.get_last_lr()[0] if hasattr(scheduler, 'get_last_lr') else optimizer.param_groups[0]['lr']
        
        # Extract metric value for early stopping (before creating epoch_summary)
        if config.early_stopping_metric.startswith("val_"):
            # Validation metric (e.g., "val_total")
            metric_key = config.early_stopping_metric.replace("val_", "")
            if metric_key == "total":
                # Average validation loss across relationships
                val_losses = []
                for rel_summary in [val_summary_rb, val_summary_rc, val_summary_bc]:
                    if isinstance(rel_summary, dict):
                        val_losses.append(rel_summary.get("total", float('inf')))
                current_metric_value = sum(val_losses) / len(val_losses) if val_losses else float('inf')
            else:
                current_metric_value = val_summary_rb.get(metric_key, float('inf'))
        elif config.early_stopping_metric == "map":
            # Average mAP across relationships (negate for minimization since higher mAP is better)
            map_values = []
            for rel_key in map_metrics.keys():
                map_values.append(map_metrics[rel_key].get("map", 0.0))
            current_metric_value = -sum(map_values) / len(map_values) if map_values else float('inf')  # Negate for minimization
        else:
            # Training metric (e.g., "total")
            current_metric_value = summary_rb.get(config.early_stopping_metric, float('inf'))
        
        # Check for best model (improvement = lower metric value for loss, higher for mAP)
        improvement_delta = best_metric_value - current_metric_value
        if improvement_delta > config.early_stopping_min_delta:
            # New best model
            best_metric_value = current_metric_value
            best_epoch = epoch
            patience_counter = 0
            
            # Save best model if enabled
            if config.save_best_model:
                best_model_path = checkpoint_dir / f"{config.checkpoint_prefix}_best.pt"
                # Save checkpoint with current state (history will be updated below)
                save_direction2_checkpoint(
                    model, optimizer, scheduler, history, epoch, config,
                    best_model_path,
                    additional_info={"best_metric": config.best_model_metric, "best_value": best_metric_value, "best_epoch": best_epoch}
                )
                if config.early_stopping_metric == "map":
                    print(f"✓ Saved best model (epoch {epoch}, {config.best_model_metric}={-best_metric_value:.4f}, improvement={-improvement_delta:.4f})")
                else:
                    print(f"✓ Saved best model (epoch {epoch}, {config.best_model_metric}={best_metric_value:.4f}, improvement={improvement_delta:.4f})")
        else:
            patience_counter += 1
        
        # Create epoch summary with all metrics including best model info
        epoch_summary = {
            "epoch": epoch,
            "road_build": summary_rb,
            "road_cell": summary_rc,
            "build_cell": summary_bc,
            "val_road_build": val_summary_rb,
            "val_road_cell": val_summary_rc,
            "val_build_cell": val_summary_bc,
            "primitive_means": {
                "road_build": summary_rb.get("primitive_means", {}),
                "road_cell": summary_rc.get("primitive_means", {}),
                "build_cell": summary_bc.get("primitive_means", {}),
            },
            "primitive_effective": {
                "road_build": summary_rb.get("primitive_effective", {}),
                "road_cell": summary_rc.get("primitive_effective", {}),
                "build_cell": summary_bc.get("primitive_effective", {}),
            },
            "primitive_scaling": {k: float(v.item()) for k, v in primitive_scaling_params.items()},
            "recall_metrics": recall_metrics,  # Add recall metrics
            "map_metrics": map_metrics,  # Add mAP, precision, recall metrics
            "learning_rate": lr,
            "best_metric_value": best_metric_value,
            "best_epoch": best_epoch,
            "patience_counter": patience_counter,
            "grad_norm_avg": avg_grad_norm,  # Average gradient norm for this epoch
            "grad_collapse_status": grad_collapse_status,  # Collapse detection status
        }
        history.append(epoch_summary)
        
        # Save epoch-level metrics
        save_metrics_to_file(
            epoch_summary,
            log_dir,
            f"epoch_metrics_{epoch:03d}.json",
            epoch=epoch,
            step=None,
        )
        
        # Save metrics CSV (append mode)
        save_metrics_csv(history, log_dir, "metrics.csv")
        
        # Plot loss per relationship if enabled
        if config.plot_loss_per_relationship:
            plot_loss_per_relationship(history, log_dir, save_step_level=True)
        
        # Early stopping check (after saving epoch summary)
        if config.early_stopping_patience > 0 and patience_counter >= config.early_stopping_patience and epoch >= config.warmup_epochs:
            print(f"\n⚠ Early stopping triggered: No improvement for {patience_counter} epochs")
            if config.early_stopping_metric == "map":
                # Show actual mAP (negated value)
                print(f"   Best epoch: {best_epoch}, Best {config.early_stopping_metric}: {-best_metric_value:.4f}")
            else:
                print(f"   Best epoch: {best_epoch}, Best {config.early_stopping_metric}: {best_metric_value:.4f}")
            break
        
        # Calculate loss improvements (compare to previous epoch, not current)
        loss_improvements = {}
        if len(history) > 1:  # Need at least 2 epochs to compare
            prev = history[-2]  # Previous epoch (not the one we just added)
            for pair in ["road_build", "road_cell", "build_cell"]:
                prev_loss = prev.get(pair, {}).get("total", None)
                curr_loss = {"road_build": summary_rb, "road_cell": summary_rc, "build_cell": summary_bc}.get(pair, {}).get("total", None)
                if prev_loss is not None and curr_loss is not None:
                    improvement = prev_loss - curr_loss  # Positive = improvement (loss decreased)
                    loss_improvements[pair] = improvement
        
        print(
            f"Epoch {epoch:02d} complete | "
            f"road↔build total {summary_rb.get('total', 0):.4f} | "
            f"road↔cell total {summary_rc.get('total', 0):.4f} | "
            f"LR: {lr:.2e}"
        )
        
        # Show loss improvements
        if loss_improvements:
            imp_str = " | ".join([f"{k}: {v:+.4f}" for k, v in loss_improvements.items()])
            print(f"  Loss change: {imp_str}")
        
        # Log mAP metrics if computed (always show when available)
        if map_metrics:
            print(f"\n📊 mAP Metrics (Epoch {epoch}):")
            for rel_key, metrics in map_metrics.items():
                if isinstance(metrics, dict):
                    print(f"  {rel_key}: mAP={metrics.get('map', 0.0):.4f}, "
                          f"P@1={metrics.get('precision@1', 0.0):.4f}, "
                          f"R@1={metrics.get('recall@1', 0.0):.4f}, "
                          f"R@5={metrics.get('recall@5', 0.0):.4f}, "
                          f"R@10={metrics.get('recall@10', 0.0):.4f}, "
                          f"F1@1={metrics.get('f1@1', 0.0):.4f}, "
                          f"F1@5={metrics.get('f1@5', 0.0):.4f}")
        elif config.compute_map_metrics and epoch % config.eval_interval != 0:
            # Remind user when mAP is not computed this epoch
            next_eval_epoch = ((epoch // config.eval_interval) + 1) * config.eval_interval
            print(f"  ℹ mAP metrics computed every {config.eval_interval} epochs (next at epoch {next_eval_epoch})")
        if val_summary_rb:
            val_rb = val_summary_rb.get('total', 0)
            val_rc = val_summary_rc.get('total', 0)
            val_bc = val_summary_bc.get('total', 0)
            train_rb = summary_rb.get('total', 0)
            train_rc = summary_rc.get('total', 0)
            
            # Check for overfitting (val loss >> train loss)
            overfit_rb = val_rb > train_rb * 1.2 if train_rb > 0 else False
            overfit_rc = val_rc > train_rc * 1.2 if train_rc > 0 else False
            
            print(
                f"  Val: road↔build {val_rb:.4f} | "
                f"road↔cell {val_rc:.4f} | "
                f"build↔cell {val_bc:.4f}"
            )
            if overfit_rb or overfit_rc:
                print(f"  ⚠ Warning: Possible overfitting detected (val >> train). Consider regularization.")
        # Log primitive scaling values
        scaling_str = " ".join([f"{k}={v.item():.3f}" for k, v in primitive_scaling_params.items()])
        print(f"  Primitive scaling: {scaling_str}")
        if recall_metrics:
            for pair, metrics in recall_metrics.items():
                if "top_1" in metrics:
                    print(f"  {pair}: Recall@1={metrics.get('top_1', 0):.4f}, Recall@5={metrics.get('top_5', 0):.4f}, Recall@10={metrics.get('top_10', 0):.4f}")

        # Save baseline checkpoint at epoch 3 (best val point)
        if epoch == config.save_baseline_at_epoch:
            baseline_path = checkpoint_dir / f"{config.checkpoint_prefix}_baseline_epoch_{epoch:03d}.pt"
            save_direction2_checkpoint(
                model, optimizer, scheduler, history, epoch, config,
                baseline_path,
                additional_info={"checkpoint_type": "baseline", "epoch": epoch}
            )
            print(f"✓ Saved baseline checkpoint to {baseline_path} (epoch {epoch})")
        
        # Save checkpoint periodically
        if epoch % config.save_every_n_epochs == 0 or epoch == config.epochs:
            checkpoint_path = checkpoint_dir / f"{config.checkpoint_prefix}_epoch_{epoch:03d}.pt"
            save_direction2_checkpoint(
                model, optimizer, scheduler, history, epoch, config, checkpoint_path
            )
            
            # Also save as "latest" checkpoint (this is what gets saved on exit)
            latest_path = checkpoint_dir / f"{config.checkpoint_prefix}_latest.pt"
            save_direction2_checkpoint(
                model, optimizer, scheduler, history, epoch, config, latest_path
            )
            checkpoint_state["last_path"] = latest_path

    model.eval()
    with torch.no_grad():
        sample_tokens = model.forward_domain(
            "road",
            sample_road.tokens,
            mask=sample_road.mask,
        )["primitive_tokens"]
    print("Primitive tokens sample:", sample_tokens.shape)

    # Save final checkpoint
    final_checkpoint_path = checkpoint_dir / f"{config.checkpoint_prefix}_final.pt"
    save_direction2_checkpoint(
        model, optimizer, scheduler, history, config.epochs, config, final_checkpoint_path,
        additional_info={"exit_reason": "completed"}
    )
    
    # Print summary table
    print("\n" + "="*60)
    print("Training Summary Table")
    print("="*60)
    try:
        from direction2_eval import create_direction2_summary_table, create_ablation_table
        summary_df = create_direction2_summary_table(history)
        ablation_df = create_ablation_table(history)
        print("\nDirection 2 Summary:")
        print(summary_df.to_string())
        print("\nAblation Results (k=4 vs k=8):")
        print(ablation_df.to_string())
    except ImportError:
        print("(Install pandas to see formatted tables)")
    except Exception as e:
        print(f"(Could not generate tables: {e})")

    return model, history


if __name__ == "__main__":
    # Example usage with checkpointing
    cfg = TrainingConfig(
        epochs=15,
        road_synthetic_count=512,
        log_interval=10,
        # Checkpoint configuration
        checkpoint_dir=Path("/content/drive/MyDrive/UDP Research/weights") if str(Path.cwd()).startswith("/content") else Path("./weights"),
        checkpoint_prefix="direction2_checkpoint",
        save_every_n_epochs=1,  # Save after every epoch
        resume_from_checkpoint=None
    )
    model, history = run_training(cfg)
    
    # Example: Resume from checkpoint
    # cfg.resume_from_checkpoint = "/content/drive/MyDrive/UDP Research/weights/direction2_checkpoint_latest.pt"
    # model, history = run_training(cfg)