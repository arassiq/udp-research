# -*- coding: utf-8 -*-
"""
Direction 2: Cross-Domain Rule Transfer via Universal Design Primitives

This module implements a universal design ontology that enables zero-shot transfer
across engineered domains (roads, buildings, industrial layouts) and even biological systems.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
from enum import Enum


class DesignPrimitive(Enum):
    """Universal design primitives that exist across domains"""
    SPATIAL_ADJACENCY = "spatial_adjacency"           # Proximity relationships
    FUNCTIONAL_HIERARCHY = "functional_hierarchy"     # Importance ordering
    FLOW_CONTINUITY = "flow_continuity"               # Connectivity/paths
    BOUNDARY_CONTAINMENT = "boundary_containment"     # Inside/outside relationships
    SYMMETRY_BALANCE = "symmetry_balance"             # Structural symmetry
    SCALE_CONSISTENCY = "scale_consistency"           # Size relationships
    ORIENTATION_ALIGNMENT = "orientation_alignment"   # Directional relationships
    TEMPORAL_PERSISTENCE = "temporal_persistence"     # Stability over time


class UniversalDesignPrimitives(nn.Module):
    """
    Core module for universal primitive learning.
    
    Maps domain-specific scenes to a universal primitive space where:
    - Roads: "adjacency" = lanes close together
    - Buildings: "adjacency" = rooms sharing walls  
    - Cells: "adjacency" = organelles near nucleus
    
    This enables zero-shot transfer and cross-domain reasoning.
    """
    
    PRIMITIVES = [p.value for p in DesignPrimitive]
    
    def __init__(self, d_model=256, n_primitives=None):
        super().__init__()
        
        # Use all primitives if not specified
        self.n_primitives = n_primitives or len(self.PRIMITIVES)
        self.primitive_names = self.PRIMITIVES[:self.n_primitives]
        
        # Learnable primitive embeddings (universal representations)
        self.primitive_embeddings = nn.Parameter(
            torch.randn(self.n_primitives, d_model)
        )
        
        # Domain-specific adapters
        self.domain_adapters = nn.ModuleDict({
            "roads": self._make_adapter(d_model),
            "buildings": self._make_adapter(d_model),
            "industrial": self._make_adapter(d_model),
            "cells": self._make_adapter(d_model),
            "urban": self._make_adapter(d_model),
        })
        
        # Primitive relation encoder (primitives interact)
        self.primitive_relation = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=4,
            batch_first=True
        )
        
        # Primitive strength predictor
        self.strength_predictor = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        
    def _make_adapter(self, d_model):
        """Create domain-specific adapter network"""
        return nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(d_model, d_model)
        )
    
    def encode_to_primitives(self, scene_features, domain="roads"):
        """
        Project scene features to universal primitive space.
        
        Args:
            scene_features: [B, d_model] domain-specific scene features
            domain: which domain this scene is from
            
        Returns:
            primitive_scores: [B, n_primitives] how active each primitive is
            primitive_features: [B, n_primitives, d_model] detailed representations
        """
        # Domain adaptation
        adapted = self.domain_adapters[domain](scene_features)  # [B, d_model]
        
        # Measure alignment with each primitive
        adapted_expanded = adapted.unsqueeze(1)  # [B, 1, d_model]
        primitives_expanded = self.primitive_embeddings.unsqueeze(0)  # [1, P, d_model]
        
        # Cosine similarity
        similarity = F.cosine_similarity(
            adapted_expanded, 
            primitives_expanded, 
            dim=-1
        )  # [B, n_primitives]
        
        # Get detailed primitive features via attention
        # Query: scene features, Keys/Values: primitives
        query = adapted.unsqueeze(1)  # [B, 1, d_model]
        keys = values = primitives_expanded.expand(adapted.shape[0], -1, -1)  # [B, P, d_model]
        
        primitive_features, attn_weights = self.primitive_relation(
            query, keys, values
        )  # [B, 1, d_model], [B, 1, P]
        
        # Predict primitive strengths
        primitive_strengths = []
        for i in range(self.n_primitives):
            prim_feat = primitives_expanded[:, i, :]  # [1, d_model] -> [B, d_model]
            prim_feat = prim_feat.expand(adapted.shape[0], -1)
            combined = adapted * prim_feat  # Element-wise interaction
            strength = self.strength_predictor(combined)  # [B, 1]
            primitive_strengths.append(strength)
        
        primitive_strengths = torch.cat(primitive_strengths, dim=-1)  # [B, P]
        primitive_strengths = torch.sigmoid(primitive_strengths)
        
        return primitive_strengths, primitive_features.squeeze(1), attn_weights.squeeze(1)
    
    def decode_from_primitives(self, primitive_scores, target_domain="roads"):
        """
        Generate domain-specific features from primitive activations.
        
        Args:
            primitive_scores: [B, n_primitives] primitive activation scores
            target_domain: target domain to generate for
            
        Returns:
            reconstructed_features: [B, d_model] domain-specific features
        """
        # Weighted sum of primitives
        features = torch.matmul(
            primitive_scores,  # [B, P]
            self.primitive_embeddings  # [P, d_model]
        )  # [B, d_model]
        
        # Apply domain-specific adaptation
        adapted = self.domain_adapters[target_domain](features)
        
        return adapted
    
    def transfer(self, scene_features, source_domain, target_domain):
        """
        Transfer knowledge from source to target domain via primitives.
        
        Args:
            scene_features: [B, d_model] features from source domain
            source_domain: e.g., "roads"
            target_domain: e.g., "cells"
            
        Returns:
            transferred_features: [B, d_model] features in target domain
            primitive_scores: [B, n_primitives] for interpretability
        """
        # Encode to universal primitives
        primitive_scores, _, _ = self.encode_to_primitives(scene_features, source_domain)
        
        # Decode to target domain
        transferred_features = self.decode_from_primitives(primitive_scores, target_domain)
        
        return transferred_features, primitive_scores


class PrimitiveViolationDetector(nn.Module):
    """
    Detects violations of design primitives.
    Each primitive has its own violation detector.
    """
    def __init__(self, n_primitives=8, d_model=256):
        super().__init__()
        self.n_primitives = n_primitives
        
        # Per-primitive violation heads
        self.violation_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, 128),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Linear(64, 1)  # Binary violation
            ) for _ in range(n_primitives)
        ])
        
    def forward(self, primitive_features):
        """
        Detect violations for each primitive.
        
        Args:
            primitive_features: [B, d_model] or [B, n_primitives, d_model]
            
        Returns:
            violations: [B, n_primitives] violation logits
        """
        if primitive_features.dim() == 2:
            # Single feature for all primitives
            primitive_features = primitive_features.unsqueeze(1).expand(-1, self.n_primitives, -1)
        
        violations = []
        for i, head in enumerate(self.violation_heads):
            v = head(primitive_features[:, i, :])  # [B, 1]
            violations.append(v)
        
        violations = torch.cat(violations, dim=-1)  # [B, n_primitives]
        return violations


class PrimitiveRuleEngine(nn.Module):
    """
    Encodes explicit rules about how primitives should behave.
    
    Examples:
    - IF spatial_adjacency is HIGH AND functional_hierarchy is LOW -> violation
    - IF flow_continuity is LOW -> check boundary_containment
    """
    def __init__(self, n_primitives=8):
        super().__init__()
        self.n_primitives = n_primitives
        
        # Rule composition: learns logical combinations of primitives
        self.rule_composer = nn.Sequential(
            nn.Linear(n_primitives, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 16)  # Latent rule representation
        )
        
        # Rule violation predictor
        self.rule_violation = nn.Sequential(
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1)
        )
        
    def forward(self, primitive_scores):
        """
        Compose primitives into high-level rules and check violations.
        
        Args:
            primitive_scores: [B, n_primitives]
            
        Returns:
            composed_violation: [B, 1] overall violation score
            rule_representation: [B, 16] interpretable rule state
        """
        rule_repr = self.rule_composer(primitive_scores)
        violation = self.rule_violation(rule_repr)
        return violation, rule_repr


class MultiDomainDataset:
    """
    Handles data from multiple domains with aligned primitive annotations.
    """
    def __init__(self):
        self.domains = ["roads", "buildings", "cells", "industrial"]
        
        # Primitive mapping: how each primitive manifests per domain
        self.primitive_mappings = {
            "roads": {
                "spatial_adjacency": "lane_spacing",
                "flow_continuity": "lane_continuity",
                "functional_hierarchy": "road_type_hierarchy",
                "boundary_containment": "lane_boundaries",
                "orientation_alignment": "lane_parallelism"
            },
            "buildings": {
                "spatial_adjacency": "room_adjacency",
                "flow_continuity": "corridor_connectivity",
                "functional_hierarchy": "floor_levels",
                "boundary_containment": "wall_enclosure",
                "symmetry_balance": "facade_symmetry"
            },
            "cells": {
                "spatial_adjacency": "organelle_proximity",
                "flow_continuity": "metabolic_pathways",
                "functional_hierarchy": "nuclear_centrality",
                "boundary_containment": "membrane_integrity",
                "scale_consistency": "organelle_size_distribution"
            }
        }
    
    def get_primitive_labels(self, domain, scene_data):
        """
        Extract primitive ground truth labels for a given scene.
        
        Returns:
            primitive_labels: [n_primitives] binary/continuous labels
        """
        # This would be implemented based on your dataset
        # For now, placeholder
        pass


class CrossDomainTrainer:
    """
    Training strategy for cross-domain primitive learning.
    """
    def __init__(self, primitive_module, device="cuda"):
        self.primitive_module = primitive_module
        self.device = device
        
        self.violation_detector = PrimitiveViolationDetector(
            n_primitives=primitive_module.n_primitives,
            d_model=256
        ).to(device)
        
        self.rule_engine = PrimitiveRuleEngine(
            n_primitives=primitive_module.n_primitives
        ).to(device)
        
    def supervised_loss(self, primitive_scores, primitive_labels):
        """
        Supervised loss when primitive labels are available.
        
        Args:
            primitive_scores: [B, n_primitives]
            primitive_labels: [B, n_primitives]
            
        Returns:
            loss: scalar
        """
        return F.binary_cross_entropy(primitive_scores, primitive_labels)
    
    def reconstruction_loss(self, scene_features, reconstructed_features):
        """
        Ensure primitives preserve information.
        
        Args:
            scene_features: [B, d_model] original
            reconstructed_features: [B, d_model] after encode->decode
            
        Returns:
            loss: scalar
        """
        return F.mse_loss(scene_features, reconstructed_features)
    
    def transfer_consistency_loss(self, source_scores, target_scores):
        """
        Ensure primitives are consistent across domains.
        
        Args:
            source_scores: [B, n_primitives] from source domain
            target_scores: [B, n_primitives] from target domain (same scene)
            
        Returns:
            loss: scalar
        """
        # Primitives should be similar for equivalent scenes
        return F.mse_loss(source_scores, target_scores)
    
    def contrastive_loss(self, anchor_scores, positive_scores, negative_scores, margin=0.5):
        """
        Contrastive learning: similar scenes have similar primitive activations.
        
        Args:
            anchor_scores: [B, n_primitives]
            positive_scores: [B, n_primitives] similar scenes
            negative_scores: [B, n_primitives] dissimilar scenes
            margin: contrastive margin
            
        Returns:
            loss: scalar
        """
        pos_dist = F.pairwise_distance(anchor_scores, positive_scores)
        neg_dist = F.pairwise_distance(anchor_scores, negative_scores)
        
        loss = F.relu(pos_dist - neg_dist + margin).mean()
        return loss
    
    def training_step(self, batch, domain, mode="supervised"):
        """
        Single training step.
        
        Args:
            batch: dict with scene_features and labels
            domain: which domain this batch is from
            mode: "supervised", "reconstruction", or "transfer"
            
        Returns:
            loss: scalar
            metrics: dict
        """
        scene_features = batch["scene_features"]  # [B, d_model]
        
        # Encode to primitives
        primitive_scores, primitive_features, attn = \
            self.primitive_module.encode_to_primitives(scene_features, domain)
        
        if mode == "supervised":
            # Need primitive labels
            primitive_labels = batch["primitive_labels"]  # [B, n_primitives]
            loss = self.supervised_loss(primitive_scores, primitive_labels)
            
        elif mode == "reconstruction":
            # Decode back and ensure information preservation
            reconstructed = self.primitive_module.decode_from_primitives(
                primitive_scores, domain
            )
            loss = self.reconstruction_loss(scene_features, reconstructed)
            
        elif mode == "transfer":
            # Transfer to another domain and back
            target_domain = batch["target_domain"]
            transferred, _ = self.primitive_module.transfer(
                scene_features, domain, target_domain
            )
            # Decode back to source
            back_transferred, back_scores = self.primitive_module.transfer(
                transferred, target_domain, domain
            )
            
            # Cycle consistency
            loss = self.reconstruction_loss(scene_features, back_transferred)
            loss += 0.5 * self.transfer_consistency_loss(primitive_scores, back_scores)
        
        metrics = {
            "loss": loss.item(),
            "primitive_activations": primitive_scores.mean(dim=0).cpu().numpy()
        }
        
        return loss, metrics


# Integration with existing model
class UDPModelWithUniversalPrimitives(nn.Module):
    """
    Extended UDP model with universal primitive reasoning.
    """
    def __init__(self, base_udp_model, n_primitives=8):
        super().__init__()
        self.base_model = base_udp_model
        
        # Universal primitives
        self.primitives = UniversalDesignPrimitives(
            d_model=256,
            n_primitives=n_primitives
        )
        
        # Violation detection
        self.violation_detector = PrimitiveViolationDetector(
            n_primitives=n_primitives,
            d_model=256
        )
        
        # Rule engine
        self.rule_engine = PrimitiveRuleEngine(n_primitives=n_primitives)
        
    def forward(self, img, H, domain="roads", transfer_to=None):
        """
        Forward with universal primitive analysis.
        
        Args:
            img: [B, 3, H, W]
            H: [B, 3, 3] homography
            domain: source domain
            transfer_to: optional target domain for zero-shot transfer
            
        Returns:
            dict with original outputs + primitive analysis
        """
        # Original forward
        scene_logits, node_scores, edit_mask, coords_bev = self.base_model(img, H)
        
        # Extract scene features
        tokens, coords = self.base_model.backbone(img)
        X, E, _ = self.base_model.rel(tokens, coords, H)
        H_nodes, H_scene, attn = self.base_model.udp(X)
        
        # Analyze with primitives
        primitive_scores, primitive_features, prim_attn = \
            self.primitives.encode_to_primitives(H_scene, domain)
        
        # Detect primitive violations
        primitive_violations = self.violation_detector(primitive_features)
        
        # High-level rule violation
        composed_violation, rule_repr = self.rule_engine(primitive_scores)
        
        outputs = {
            "scene_logits": scene_logits,
            "node_scores": node_scores,
            "edit_mask": edit_mask,
            "coords_bev": coords_bev,
            "primitive_scores": primitive_scores,
            "primitive_violations": primitive_violations,
            "composed_violation": composed_violation,
            "rule_representation": rule_repr,
            "primitive_attention": prim_attn
        }
        
        # Zero-shot transfer if requested
        if transfer_to is not None:
            transferred_features, transfer_primitives = self.primitives.transfer(
                H_scene, domain, transfer_to
            )
            outputs["transferred_features"] = transferred_features
            outputs["transfer_primitives"] = transfer_primitives
        
        return outputs


if __name__ == "__main__":
    """Demo usage"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Create primitive module
    primitives = UniversalDesignPrimitives(d_model=256, n_primitives=8).to(device)
    
    # Dummy scene features from different domains
    B = 4
    road_features = torch.randn(B, 256).to(device)
    cell_features = torch.randn(B, 256).to(device)
    
    # Encode roads to primitives
    road_prims, road_feats, road_attn = primitives.encode_to_primitives(
        road_features, domain="roads"
    )
    print(f"Road primitive scores: {road_prims.shape}")
    print(f"Primitive activations: {road_prims[0]}")
    
    # Transfer from roads to cells
    transferred, transfer_prims = primitives.transfer(
        road_features, source_domain="roads", target_domain="cells"
    )
    print(f"\nTransferred features: {transferred.shape}")
    print(f"Transfer primitive consistency: {F.mse_loss(road_prims, transfer_prims).item():.4f}")
    
    # Decode back to roads
    reconstructed = primitives.decode_from_primitives(road_prims, target_domain="roads")
    print(f"\nReconstruction error: {F.mse_loss(road_features, reconstructed).item():.4f}")
    
    print(f"\nPrimitive names: {primitives.primitive_names}")

