# -*- coding: utf-8 -*-
"""
Direction 1: Inverse Design Inference - Rule Discovery Module

This module learns latent design rules from observations instead of hard-coding them.
Uses VAE architecture to discover interpretable rule representations.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Tuple, Optional


class RuleDiscoveryModule(nn.Module):
    """
    Learns latent 'design grammar' from observed scenes using VAE.
    
    Architecture:
    - Encoder: Scene features -> Latent rule distribution (mu, logvar)
    - Decoder: Latent rules -> Violation predictions
    
    The latent space should capture interpretable design principles like:
    - Spatial proximity rules
    - Continuity constraints
    - Hierarchical relationships
    """
    def __init__(self, d_scene=256, n_latent_rules=8, n_output_rules=2):
        super().__init__()
        self.n_latent_rules = n_latent_rules
        self.n_output_rules = n_output_rules
        
        # Encoder: Scene -> Latent rules
        self.rule_encoder = nn.Sequential(
            nn.Linear(d_scene, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, n_latent_rules * 2)  # mean + logvar
        )
        
        # Decoder: Latent rules -> Predictions
        self.rule_decoder = nn.Sequential(
            nn.Linear(n_latent_rules, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, n_output_rules)  # predict adj/flow violations
        )
        
        # Rule interpreter: Makes latent rules interpretable
        self.rule_interpreter = nn.ModuleList([
            nn.Sequential(
                nn.Linear(n_latent_rules, 32),
                nn.ReLU(),
                nn.Linear(32, 1)
            ) for _ in range(5)  # 5 interpretable dimensions
        ])
        
        # Names for interpretable dimensions
        self.interpretation_names = [
            "spatial_proximity",
            "continuity_strength", 
            "geometric_regularity",
            "hierarchical_order",
            "safety_margin"
        ]
        
    def encode(self, H_scene):
        """
        Extract latent rules from scene features.
        
        Args:
            H_scene: [B, d_scene] scene-level features
            
        Returns:
            mu: [B, n_latent_rules] mean of latent distribution
            logvar: [B, n_latent_rules] log variance of latent distribution
        """
        z = self.rule_encoder(H_scene)  # [B, n_latent_rules * 2]
        mu, logvar = z.chunk(2, dim=-1)
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        """
        Reparameterization trick for VAE training.
        
        Args:
            mu: [B, n_latent_rules]
            logvar: [B, n_latent_rules]
            
        Returns:
            z: [B, n_latent_rules] sampled latent rules
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        """
        Predict violations from latent rules.
        
        Args:
            z: [B, n_latent_rules] latent rule representation
            
        Returns:
            logits: [B, n_output_rules] violation predictions
        """
        return self.rule_decoder(z)
    
    def interpret_rules(self, z):
        """
        Make latent rules human-interpretable.
        
        Args:
            z: [B, n_latent_rules] latent rules
            
        Returns:
            interpretations: Dict mapping dimension names to scores [B, 1]
        """
        interpretations = {}
        for i, (head, name) in enumerate(zip(self.rule_interpreter, self.interpretation_names)):
            score = torch.sigmoid(head(z))  # [B, 1]
            interpretations[name] = score
        return interpretations
    
    def forward(self, H_scene, return_interpretations=False):
        """
        Full forward pass: encode -> sample -> decode.
        
        Args:
            H_scene: [B, d_scene] scene features
            return_interpretations: whether to compute interpretable rule scores
            
        Returns:
            discovered_violations: [B, n_output_rules] predicted violations
            mu: [B, n_latent_rules]
            logvar: [B, n_latent_rules]
            interpretations: Optional[Dict] if return_interpretations=True
        """
        mu, logvar = self.encode(H_scene)
        z = self.reparameterize(mu, logvar)
        discovered_violations = self.decode(z)
        
        if return_interpretations:
            interpretations = self.interpret_rules(z)
            return discovered_violations, mu, logvar, interpretations
        
        return discovered_violations, mu, logvar


class RuleClustering(nn.Module):
    """
    Clusters discovered latent rules to identify distinct rule types.
    Uses soft clustering with learnable prototypes.
    """
    def __init__(self, n_latent_rules=8, n_clusters=6):
        super().__init__()
        self.n_clusters = n_clusters
        
        # Learnable cluster centers
        self.prototypes = nn.Parameter(torch.randn(n_clusters, n_latent_rules))
        
        # Cluster names (can be discovered/assigned during analysis)
        self.cluster_names = [
            "adjacency_rules",
            "continuity_rules",
            "spacing_rules",
            "alignment_rules",
            "safety_rules",
            "accessibility_rules"
        ]
        
    def forward(self, z, temperature=0.5):
        """
        Assign latent rules to clusters.
        
        Args:
            z: [B, n_latent_rules] latent rules
            temperature: softness of assignment
            
        Returns:
            assignments: [B, n_clusters] soft cluster assignments
            distances: [B, n_clusters] distances to each cluster
        """
        # Compute distances to prototypes
        z_expanded = z.unsqueeze(1)  # [B, 1, n_latent_rules]
        prototypes_expanded = self.prototypes.unsqueeze(0)  # [1, n_clusters, n_latent_rules]
        
        distances = torch.norm(z_expanded - prototypes_expanded, dim=-1)  # [B, n_clusters]
        
        # Soft assignment via softmax
        assignments = F.softmax(-distances / temperature, dim=-1)
        
        return assignments, distances


def rule_discovery_loss(discovered_violations, targets, mu, logvar, beta=0.01):
    """
    Combined loss for rule discovery VAE.
    
    Args:
        discovered_violations: [B, n_rules] predicted violations
        targets: dict with keys 'adj', 'flow' containing [B] ground truth
        mu: [B, n_latent_rules]
        logvar: [B, n_latent_rules]
        beta: weight for KL divergence term
        
    Returns:
        loss: scalar
        loss_dict: dictionary of loss components
    """
    # Reconstruction loss - can the latent rules predict violations?
    y = torch.stack([targets["adj"], targets["flow"]], dim=1).float()  # [B, 2]
    recon_loss = F.binary_cross_entropy_with_logits(discovered_violations, y)
    
    # KL divergence - force meaningful, structured latent space
    # KL(q(z|x) || p(z)) where p(z) = N(0, I)
    kld_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=-1).mean()
    
    # Total loss
    loss = recon_loss + beta * kld_loss
    
    loss_dict = {
        "rule_discovery_total": loss.item(),
        "rule_recon": recon_loss.item(),
        "rule_kld": kld_loss.item()
    }
    
    return loss, loss_dict


def cross_domain_transfer_loss(source_rules, target_rules, alpha=0.1):
    """
    Encourages similar scenes across domains to have similar latent rules.
    
    Args:
        source_rules: [B, n_latent_rules] from source domain (e.g., roads)
        target_rules: [B, n_latent_rules] from target domain (e.g., buildings)
        alpha: weight for transfer regularization
        
    Returns:
        loss: scalar encouraging rule alignment
    """
    # Use cosine similarity to align rule representations
    similarity = F.cosine_similarity(source_rules, target_rules, dim=-1)
    loss = alpha * (1 - similarity).mean()
    return loss


class RuleDiscoveryTrainer:
    """
    Training utilities for rule discovery module.
    """
    def __init__(self, module, optimizer, device="cuda"):
        self.module = module
        self.optimizer = optimizer
        self.device = device
        
        # Track discovered rules
        self.discovered_rule_bank = []
        
    def training_step(self, H_scene, targets, beta=0.01):
        """Single training step."""
        self.module.train()
        
        # Forward
        discovered_violations, mu, logvar = self.module(H_scene)
        
        # Loss
        loss, loss_dict = rule_discovery_loss(
            discovered_violations, targets, mu, logvar, beta=beta
        )
        
        # Backward
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return loss_dict
    
    @torch.no_grad()
    def analyze_rules(self, dataloader, n_samples=100):
        """
        Analyze discovered rules to understand what they represent.
        
        Returns:
            rule_statistics: statistics about discovered rules
            representative_samples: examples of each rule type
        """
        self.module.eval()
        
        all_rules = []
        all_targets = []
        all_interpretations = []
        
        for i, batch in enumerate(dataloader):
            if i >= n_samples:
                break
                
            # Get scene features (need to extract from your model)
            # This is a placeholder - you'd pass actual features
            H_scene = batch.get("scene_features")
            targets = batch.get("udp_targets")
            
            # Encode to latent rules
            mu, logvar = self.module.encode(H_scene)
            interpretations = self.module.interpret_rules(mu)
            
            all_rules.append(mu.cpu())
            all_targets.append(targets)
            all_interpretations.append({k: v.cpu() for k, v in interpretations.items()})
        
        # Concatenate
        all_rules = torch.cat(all_rules, dim=0)  # [N, n_latent_rules]
        
        # Analyze
        rule_statistics = {
            "mean": all_rules.mean(dim=0),
            "std": all_rules.std(dim=0),
            "min": all_rules.min(dim=0)[0],
            "max": all_rules.max(dim=0)[0]
        }
        
        # Cluster rules
        clustering = RuleClustering(n_latent_rules=all_rules.shape[1])
        assignments, _ = clustering(all_rules)
        
        return rule_statistics, assignments, all_interpretations
    
    @torch.no_grad()
    def visualize_rule_space(self, H_scene_samples):
        """
        Visualize the learned rule space using PCA/t-SNE.
        
        Args:
            H_scene_samples: [N, d_scene] scene features
            
        Returns:
            embeddings_2d: [N, 2] for visualization
            labels: [N] predicted violation types
        """
        self.module.eval()
        
        mu, logvar = self.module.encode(H_scene_samples)
        z = self.module.reparameterize(mu, logvar)
        
        # Reduce to 2D for visualization (using simple PCA here)
        # In practice, use sklearn.manifold.TSNE or UMAP
        U, S, V = torch.pca_lowrank(z, q=2)
        embeddings_2d = torch.matmul(z, V[:, :2])
        
        # Predict violations
        logits = self.module.decode(z)
        predictions = torch.sigmoid(logits)
        
        return embeddings_2d, predictions


# Integration with existing UDP model
class UDPModelWithRuleDiscovery(nn.Module):
    """
    Extended UDP model with rule discovery capabilities.
    """
    def __init__(self, base_udp_model, n_latent_rules=8):
        super().__init__()
        self.base_model = base_udp_model
        
        # Add rule discovery module
        self.rule_discovery = RuleDiscoveryModule(
            d_scene=256,  # matches your H_scene dimension
            n_latent_rules=n_latent_rules,
            n_output_rules=2  # adj, flow
        )
        
        # Rule clustering
        self.rule_clustering = RuleClustering(n_latent_rules=n_latent_rules)
        
    def forward(self, img, H, discover_rules=True):
        """
        Forward with optional rule discovery.
        
        Args:
            img: [B, 3, H, W] input images
            H: [B, 3, 3] homography matrices
            discover_rules: whether to use rule discovery
            
        Returns:
            Original outputs + discovered rules
        """
        # Original UDP forward
        scene_logits, node_scores, edit_mask, coords_bev = self.base_model(img, H)
        
        if not discover_rules:
            return scene_logits, node_scores, edit_mask, coords_bev
        
        # Extract scene features for rule discovery
        tokens, coords = self.base_model.backbone(img)
        X, E, _ = self.base_model.rel(tokens, coords, H)
        H_nodes, H_scene, attn = self.base_model.udp(X)
        
        # Discover rules
        discovered_violations, mu, logvar, interpretations = \
            self.rule_discovery(H_scene, return_interpretations=True)
        
        # Cluster discovered rules
        cluster_assignments, _ = self.rule_clustering(mu)
        
        return {
            "scene_logits": scene_logits,
            "node_scores": node_scores,
            "edit_mask": edit_mask,
            "coords_bev": coords_bev,
            "discovered_violations": discovered_violations,
            "rule_mu": mu,
            "rule_logvar": logvar,
            "rule_interpretations": interpretations,
            "rule_clusters": cluster_assignments
        }


if __name__ == "__main__":
    """Demo usage"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Create module
    rule_discovery = RuleDiscoveryModule(d_scene=256, n_latent_rules=8).to(device)
    
    # Dummy scene features
    B = 4
    H_scene = torch.randn(B, 256).to(device)
    
    # Forward
    discovered_violations, mu, logvar, interpretations = rule_discovery(
        H_scene, return_interpretations=True
    )
    
    print(f"Discovered violations: {discovered_violations.shape}")
    print(f"Latent rules (mu): {mu.shape}")
    print(f"Interpretations: {list(interpretations.keys())}")
    
    # Compute loss
    targets = {"adj": torch.randint(0, 2, (B,)).to(device), 
               "flow": torch.randint(0, 2, (B,)).to(device)}
    loss, loss_dict = rule_discovery_loss(discovered_violations, targets, mu, logvar)
    print(f"Loss: {loss.item():.4f}")
    print(f"Loss components: {loss_dict}")

