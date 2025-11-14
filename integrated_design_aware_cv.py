# -*- coding: utf-8 -*-
"""
Integrated Design-Aware Computer Vision System

This file integrates all 4 research directions into a unified framework.
Shows how to use them together with your existing UDP model.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from typing import Dict, List, Optional

# Import all directions
from direction1_rule_discovery import (
    RuleDiscoveryModule, 
    rule_discovery_loss,
    UDPModelWithRuleDiscovery
)
from direction2_universal_primitives import (
    UniversalDesignPrimitives,
    PrimitiveViolationDetector,
    CrossDomainTrainer,
    UDPModelWithUniversalPrimitives
)
from direction3_generative_synthesis import (
    ConstraintGuidedDiffusion,
    MultiObjectiveGenerator
)
from direction4_neurosymbolic_hybrid import (
    NeuralSymbolicBridge,
    ExplainableViolationDetector,
    UDPModelWithNeurosymbolic
)


class UnifiedDesignAwareCV(nn.Module):
    """
    Ultimate integrated model combining all 4 research directions.
    
    Capabilities:
    1. Discovers rules from data (Direction 1)
    2. Transfers knowledge across domains (Direction 2)
    3. Generates constraint-satisfying scenes (Direction 3)
    4. Provides interpretable symbolic reasoning (Direction 4)
    """
    def __init__(self, base_udp_model, config=None):
        super().__init__()
        
        self.config = config or self._default_config()
        
        # Base perception model
        self.base_model = base_udp_model
        
        # Direction 1: Rule Discovery
        self.rule_discovery = RuleDiscoveryModule(
            d_scene=256,
            n_latent_rules=self.config['n_latent_rules'],
            n_output_rules=2
        )
        
        # Direction 2: Universal Primitives
        self.primitives = UniversalDesignPrimitives(
            d_model=256,
            n_primitives=self.config['n_primitives']
        )
        self.primitive_detector = PrimitiveViolationDetector(
            n_primitives=self.config['n_primitives'],
            d_model=256
        )
        
        # Direction 3: Generative Model (optional, can be separate)
        if self.config['enable_generation']:
            self.generator = ConstraintGuidedDiffusion(
                img_size=256,
                in_channels=3,
                d_model=256,
                timesteps=1000
            )
        else:
            self.generator = None
        
        # Direction 4: Neuro-Symbolic
        self.symbolic_bridge = NeuralSymbolicBridge(
            d_features=256,
            n_predicates=self.config['n_predicates']
        )
        self.explainer = ExplainableViolationDetector(self.symbolic_bridge)
        
        # Integration layer: combines insights from all modules
        self.fusion = nn.Sequential(
            nn.Linear(256 * 4, 512),  # Combine all features
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, 2)  # Final violation prediction
        )
        
    def _default_config(self):
        return {
            'n_latent_rules': 8,
            'n_primitives': 8,
            'n_predicates': 20,
            'enable_generation': False,  # Heavy, can enable separately
            'use_rule_discovery': True,
            'use_primitives': True,
            'use_symbolic': True,
        }
    
    def extract_scene_features(self, img, H):
        """Extract scene features using base model."""
        tokens, coords = self.base_model.backbone(img)
        X, E, coords_bev = self.base_model.rel(tokens, coords, H)
        H_nodes, H_scene, attn = self.base_model.udp(X)
        return H_scene, H_nodes, coords_bev
    
    def forward(self, img, H, domain="roads", context=None, mode="train"):
        """
        Unified forward pass integrating all capabilities.
        
        Args:
            img: [B, 3, H, W] input images
            H: [B, 3, 3] homography matrices
            domain: which domain (for primitives)
            context: optional environmental context
            mode: 'train', 'eval', or 'explain'
            
        Returns:
            dict with all predictions and analyses
        """
        # Base model predictions
        scene_logits, node_scores, edit_mask, coords_bev = self.base_model(img, H)
        
        # Extract shared features
        H_scene, H_nodes, coords_bev_feat = self.extract_scene_features(img, H)
        
        outputs = {
            "base_scene_logits": scene_logits,
            "node_scores": node_scores,
            "edit_mask": edit_mask,
            "coords_bev": coords_bev
        }
        
        # === Direction 1: Rule Discovery ===
        if self.config['use_rule_discovery']:
            discovered_violations, rule_mu, rule_logvar, interpretations = \
                self.rule_discovery(H_scene, return_interpretations=True)
            
            outputs["discovered_violations"] = discovered_violations
            outputs["rule_mu"] = rule_mu
            outputs["rule_logvar"] = rule_logvar
            outputs["rule_interpretations"] = interpretations
        
        # === Direction 2: Universal Primitives ===
        if self.config['use_primitives']:
            primitive_scores, primitive_features, prim_attn = \
                self.primitives.encode_to_primitives(H_scene, domain)
            
            primitive_violations = self.primitive_detector(primitive_features)
            
            outputs["primitive_scores"] = primitive_scores
            outputs["primitive_violations"] = primitive_violations
            outputs["primitive_attention"] = prim_attn
        
        # === Direction 4: Neuro-Symbolic ===
        if self.config['use_symbolic']:
            symbolic_output = self.symbolic_bridge(H_scene, context)
            
            outputs["symbolic"] = symbolic_output
            
            # Get explanations in explain mode
            if mode == "explain":
                violation_score, explanation = self.explainer(H_scene, context)
                text_explanation = self.explainer.generate_text_explanation(explanation)
                
                outputs["violation_score"] = violation_score
                outputs["explanation"] = explanation
                outputs["text_explanation"] = text_explanation
        
        # === Fusion: Combine all signals ===
        feature_list = [H_scene]
        
        if self.config['use_rule_discovery']:
            feature_list.append(rule_mu)
        if self.config['use_primitives']:
            # Expand primitive_scores to match dimension
            prim_feat = primitive_scores
            if prim_feat.shape[-1] < 256:
                prim_feat = F.pad(prim_feat, (0, 256 - prim_feat.shape[-1]))
            elif prim_feat.shape[-1] > 256:
                prim_feat = prim_feat[:, :256]
            feature_list.append(prim_feat)
        
        if self.config['use_symbolic']:
            # Use symbolic actions
            sym_feat = symbolic_output["actions"]
            feature_list.append(sym_feat)
        
        # Pad to 4 features if needed
        while len(feature_list) < 4:
            feature_list.append(torch.zeros_like(H_scene))
        
        fused_features = torch.cat(feature_list, dim=-1)
        unified_prediction = self.fusion(fused_features)
        
        outputs["unified_prediction"] = unified_prediction
        
        return outputs
    
    def generate_constrained_scene(self, constraints, batch_size=1):
        """
        Generate new scenes satisfying constraints (Direction 3).
        
        Args:
            constraints: dict of design constraints
            batch_size: number of scenes to generate
            
        Returns:
            generated_scenes: [B, 3, H, W]
        """
        if self.generator is None:
            raise ValueError("Generation not enabled. Set enable_generation=True in config")
        
        return self.generator.sample(
            batch_size=batch_size,
            constraints=constraints,
            constraint_weight=1.0
        )
    
    def transfer_to_domain(self, img, H, source_domain, target_domain):
        """
        Transfer understanding from source to target domain (Direction 2).
        
        Args:
            img: [B, 3, H, W] from source domain
            H: [B, 3, 3] homography
            source_domain: e.g., "roads"
            target_domain: e.g., "cells"
            
        Returns:
            dict with transfer results
        """
        H_scene, _, _ = self.extract_scene_features(img, H)
        
        # Transfer via primitives
        transferred_features, transfer_primitives = self.primitives.transfer(
            H_scene, source_domain, target_domain
        )
        
        # Encode target domain representation
        target_scores, target_features, _ = self.primitives.encode_to_primitives(
            transferred_features, target_domain
        )
        
        return {
            "transferred_features": transferred_features,
            "transfer_primitives": transfer_primitives,
            "target_primitive_scores": target_scores
        }


class IntegratedTrainer:
    """
    Training strategy for the integrated system.
    Balances losses from all 4 directions.
    """
    def __init__(self, model, optimizer, device="cuda"):
        self.model = model
        self.optimizer = optimizer
        self.device = device
        
        # Loss weights (tune these)
        self.weights = {
            "base_scene": 1.0,
            "base_node": 0.5,
            "base_edit": 0.1,
            "rule_discovery": 0.3,
            "primitives": 0.4,
            "symbolic": 0.2,
            "unified": 1.0
        }
    
    def compute_integrated_loss(self, outputs, targets, domain="roads"):
        """
        Compute combined loss from all components.
        
        Args:
            outputs: dict from model forward
            targets: dict with ground truth
            domain: which domain
            
        Returns:
            total_loss: scalar
            loss_dict: breakdown of losses
        """
        losses = {}
        
        # Base model losses (from your original code)
        # Scene loss
        y = torch.stack([targets["adj"], targets["flow"]], dim=1).float()
        losses["base_scene"] = F.binary_cross_entropy_with_logits(
            outputs["base_scene_logits"], y
        )
        
        # Node loss (already improved)
        from encodertest import node_mean_bce
        losses["base_node"] = node_mean_bce(outputs["node_scores"]["adj"], targets, "adj") + \
                             node_mean_bce(outputs["node_scores"]["flow"], targets, "flow")
        
        # Edit loss
        edit_tgt = targets.get("edit_mask_bev")
        if edit_tgt is not None:
            from encodertest import dice_loss
            has_violation = (edit_tgt.sum(dim=(1, 2, 3)) > 0)
            if has_violation.any():
                losses["base_edit"] = dice_loss(
                    outputs["edit_mask"][has_violation], 
                    edit_tgt[has_violation]
                )
            else:
                losses["base_edit"] = torch.tensor(0.0, device=self.device)
            
            # Add BCE for all samples
            losses["base_edit"] += 0.5 * F.binary_cross_entropy(
                outputs["edit_mask"], edit_tgt
            )
        
        # Direction 1: Rule discovery loss
        if "rule_mu" in outputs:
            rule_loss, rule_loss_dict = rule_discovery_loss(
                outputs["discovered_violations"],
                targets,
                outputs["rule_mu"],
                outputs["rule_logvar"],
                beta=0.01
            )
            losses["rule_discovery"] = rule_loss
        
        # Direction 2: Primitive loss
        if "primitive_violations" in outputs:
            # Supervise with known violations
            prim_targets = y  # Reuse scene-level targets
            losses["primitives"] = F.binary_cross_entropy_with_logits(
                outputs["primitive_violations"][:, :2],  # First 2 primitives = adj/flow
                prim_targets
            )
        
        # Direction 4: Symbolic loss
        if "symbolic" in outputs:
            # Encourage predicates to be informative
            predicates = outputs["symbolic"]["predicates"]
            
            # Entropy loss: predicates should be decisive (near 0 or 1)
            entropy = -(predicates * torch.log(predicates + 1e-8) + 
                       (1 - predicates) * torch.log(1 - predicates + 1e-8))
            losses["symbolic"] = entropy.mean()
        
        # Unified prediction loss
        if "unified_prediction" in outputs:
            losses["unified"] = F.binary_cross_entropy_with_logits(
                outputs["unified_prediction"], y
            )
        
        # Weighted combination
        total_loss = sum(self.weights.get(k, 1.0) * v for k, v in losses.items())
        
        loss_dict = {k: v.item() if torch.is_tensor(v) else v for k, v in losses.items()}
        loss_dict["total"] = total_loss.item()
        
        return total_loss, loss_dict
    
    def training_step(self, batch, domain="roads"):
        """Single training step."""
        self.model.train()
        
        # Forward
        outputs = self.model(
            batch["image"],
            batch["H_cam2bev"],
            domain=domain,
            mode="train"
        )
        
        # Loss
        loss, loss_dict = self.compute_integrated_loss(
            outputs, batch["udp_targets"], domain
        )
        
        # Backward
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        
        return loss_dict
    
    @torch.no_grad()
    def evaluate(self, dataloader, domain="roads"):
        """Evaluate on validation set."""
        self.model.eval()
        
        all_losses = []
        all_predictions = []
        all_targets = []
        
        for batch in dataloader:
            # Move to device
            batch = {k: v.to(self.device) if torch.is_tensor(v) else v 
                    for k, v in batch.items()}
            
            outputs = self.model(
                batch["image"],
                batch["H_cam2bev"],
                domain=domain,
                mode="eval"
            )
            
            _, loss_dict = self.compute_integrated_loss(
                outputs, batch["udp_targets"], domain
            )
            all_losses.append(loss_dict)
            
            # Collect predictions
            unified_pred = torch.sigmoid(outputs["unified_prediction"])
            all_predictions.append(unified_pred.cpu())
            all_targets.append(
                torch.stack([batch["udp_targets"]["adj"], 
                           batch["udp_targets"]["flow"]], dim=1).cpu()
            )
        
        # Aggregate
        avg_losses = {k: np.mean([d[k] for d in all_losses]) 
                     for k in all_losses[0].keys()}
        
        predictions = torch.cat(all_predictions, dim=0)
        targets = torch.cat(all_targets, dim=0)
        
        # Compute metrics
        accuracy = ((predictions > 0.5) == targets).float().mean().item()
        
        return {
            "losses": avg_losses,
            "accuracy": accuracy,
            "predictions": predictions,
            "targets": targets
        }


def demo_usage():
    """Demonstration of how to use the integrated system."""
    
    print("=" * 60)
    print("INTEGRATED DESIGN-AWARE CV SYSTEM")
    print("=" * 60)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 1. Create base UDP model (from your encodertest.py)
    from encodertest import UDPModel
    base_model = UDPModel(K=48, rules=("adj","flow"), Hb=256, Wb=256).to(device)
    
    # 2. Wrap with integrated system
    integrated_model = UnifiedDesignAwareCV(
        base_udp_model=base_model,
        config={
            'n_latent_rules': 8,
            'n_primitives': 8,
            'n_predicates': 20,
            'enable_generation': False,
            'use_rule_discovery': True,
            'use_primitives': True,
            'use_symbolic': True,
        }
    ).to(device)
    
    print(f"\nModel created with {sum(p.numel() for p in integrated_model.parameters())} parameters")
    
    # 3. Demo forward pass
    print("\n" + "="*60)
    print("DEMO: Forward Pass")
    print("="*60)
    
    B = 2
    img = torch.randn(B, 3, 256, 256).to(device)
    H = torch.eye(3).unsqueeze(0).expand(B, -1, -1).to(device)
    
    outputs = integrated_model(img, H, domain="roads", mode="explain")
    
    print(f"\nOutputs:")
    for key in outputs.keys():
        if torch.is_tensor(outputs[key]):
            print(f"  {key}: {outputs[key].shape}")
        elif isinstance(outputs[key], dict):
            print(f"  {key}: dict with {len(outputs[key])} keys")
        elif isinstance(outputs[key], str):
            print(f"  {key}: (text explanation)")
    
    if "text_explanation" in outputs:
        print(f"\n{outputs['text_explanation']}")
    
    # 4. Demo cross-domain transfer
    print("\n" + "="*60)
    print("DEMO: Cross-Domain Transfer (Roads -> Cells)")
    print("="*60)
    
    transfer_results = integrated_model.transfer_to_domain(
        img, H, 
        source_domain="roads",
        target_domain="cells"
    )
    
    print(f"Transfer primitive consistency: "
          f"{F.mse_loss(transfer_results['transfer_primitives'], transfer_results['target_primitive_scores']).item():.4f}")
    
    # 5. Demo rule discovery analysis
    print("\n" + "="*60)
    print("DEMO: Discovered Rule Interpretations")
    print("="*60)
    
    if "rule_interpretations" in outputs:
        interp = outputs["rule_interpretations"]
        print("\nInterpretable dimensions:")
        for name, score in interp.items():
            print(f"  {name}: {score[0].item():.3f}")
    
    print("\n" + "="*60)
    print("DEMO Complete!")
    print("="*60)


if __name__ == "__main__":
    demo_usage()

