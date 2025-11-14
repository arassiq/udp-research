"""Utility helpers to reset the edit head, diagnose collapsing features,
and provide an emergency training step with diversity regularisation."""

from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


MIN_VARIANCE_DEFAULT = 0.03


def _reseed_conv(module: nn.Module) -> None:
    if hasattr(module, "weight") and module.weight is not None:
        if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
        elif isinstance(module, nn.Linear):
            nn.init.kaiming_uniform_(module.weight, a=5 ** 0.5)
    if hasattr(module, "bias") and module.bias is not None:
        nn.init.zeros_(module.bias)


def apply_nuclear_fixes(model: nn.Module, min_variance: float = MIN_VARIANCE_DEFAULT) -> nn.Module:
    """Re-initialise the edit head and attach nuclear-fix metadata."""

    if hasattr(model, "edit_head"):
        for sub in model.edit_head.modules():
            if isinstance(sub, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
                _reseed_conv(sub)

    # Stash metadata for later use
    nuclear_state = getattr(model, "nuclear_fix_state", {})
    nuclear_state.update({
        "min_variance": float(min_variance),
        "applied": True,
    })
    setattr(model, "nuclear_fix_state", nuclear_state)

    return model


@torch.no_grad()
def diagnose_feature_uniformity(model: nn.Module, batch: Dict[str, Any]) -> Dict[str, Any]:
    """Run a light forward pass and report variance/entropy statistics."""

    mode = model.training
    model.eval()

    device = next(model.parameters()).device
    img = batch["image"].to(device)
    H = batch["H_cam2bev"].to(device)

    scene_logits, node_scores, edit_pred, _, node_mask = model(img, H)

    report: Dict[str, Any] = {}
    report["scene_entropy"] = float(_binary_entropy(torch.sigmoid(scene_logits)).mean().cpu())

    node_variance: Dict[str, float] = {}
    for rule, logits in node_scores.items():
        probs = torch.sigmoid(logits)
        mask = node_mask if node_mask is not None else torch.ones_like(probs)
        denom = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        mean = (probs * mask).sum(dim=1, keepdim=True) / denom
        var = ((probs - mean) ** 2 * mask).sum(dim=1, keepdim=True) / denom
        node_variance[rule] = float(var.mean().cpu())
    report["node_variance"] = node_variance

    edit_entropy = _binary_entropy(edit_pred).mean()
    report["edit_entropy"] = float(edit_entropy.cpu())

    if node_mask is not None:
        report["node_utilisation"] = float(node_mask.mean().cpu())

    model.train(mode)
    return report


def _binary_entropy(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x = x.clamp(eps, 1 - eps)
    return -(x * x.log() + (1 - x) * (1 - x).log())


def emergency_training_step(model: nn.Module, opt: torch.optim.Optimizer, scaler: torch.cuda.amp.GradScaler,
                            batch: Dict[str, Any], *, lambda_edit: float = 0.5, lambda_diversity: float = 0.1,
                            clip_grad: float = 1.0) -> Dict[str, Any]:
    """Proxy to the enhanced training step inside encodertest."""

    from encodertest import _nuclear_training_step  # Local import to avoid circular dependency

    return _nuclear_training_step(
        model,
        opt,
        scaler,
        batch,
        lambda_edit=lambda_edit,
        clip_grad=clip_grad,
        lambda_diversity=lambda_diversity,
    )
