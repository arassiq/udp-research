# -*- coding: utf-8 -*-
"""
Direction 3: Generative Design-Aware Synthesis

Generates new engineered scenes that satisfy design constraints.
Uses diffusion models with constraint guidance.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple
import math


class ConstraintGuidedDiffusion(nn.Module):
    """
    Diffusion model that generates scenes satisfying design constraints.
    
    Key innovation: Integrates hard constraints (design rules) as gradient guidance
    during the denoising process.
    """
    def __init__(self, img_size=256, in_channels=3, d_model=256, timesteps=1000):
        super().__init__()
        self.img_size = img_size
        self.in_channels = in_channels
        self.timesteps = timesteps
        
        # UNet for denoising
        self.unet = UNetWithConstraints(
            in_channels=in_channels,
            out_channels=in_channels,
            d_model=d_model
        )
        
        # Noise schedule (cosine schedule for better quality)
        self.register_buffer('betas', self._cosine_beta_schedule(timesteps))
        self.register_buffer('alphas', 1.0 - self.betas)
        self.register_buffer('alphas_cumprod', torch.cumprod(self.alphas, dim=0))
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(self.alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', 
                           torch.sqrt(1.0 - self.alphas_cumprod))
        
    def _cosine_beta_schedule(self, timesteps, s=0.008):
        """Cosine schedule for better generation quality"""
        steps = timesteps + 1
        x = torch.linspace(0, timesteps, steps)
        alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0.0001, 0.9999)
    
    def q_sample(self, x_start, t, noise=None):
        """
        Forward diffusion: add noise to clean images.
        
        Args:
            x_start: [B, C, H, W] clean images
            t: [B] timesteps
            noise: optional pre-sampled noise
            
        Returns:
            noisy_images: [B, C, H, W]
        """
        if noise is None:
            noise = torch.randn_like(x_start)
        
        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
        
        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise
    
    def p_sample(self, x_t, t, constraints=None, constraint_weight=1.0):
        """
        Reverse diffusion: denoise one step.
        
        Args:
            x_t: [B, C, H, W] noisy images at timestep t
            t: [B] timesteps
            constraints: dict of design constraints
            constraint_weight: how strongly to enforce constraints
            
        Returns:
            x_{t-1}: [B, C, H, W] less noisy images
        """
        # Predict noise
        predicted_noise = self.unet(x_t, t)
        
        # Apply constraint guidance if provided
        if constraints is not None and constraint_weight > 0:
            with torch.enable_grad():
                x_t_grad = x_t.detach().requires_grad_(True)
                
                # Compute constraint violation
                violation = self.compute_constraint_violation(x_t_grad, constraints)
                
                # Gradient of violation w.r.t. image
                grad = torch.autograd.grad(violation.sum(), x_t_grad)[0]
                
                # Adjust noise prediction to reduce violations
                predicted_noise = predicted_noise - constraint_weight * grad
        
        # Compute x_{t-1}
        alpha_t = self.alphas[t].view(-1, 1, 1, 1)
        alpha_cumprod_t = self.alphas_cumprod[t].view(-1, 1, 1, 1)
        beta_t = self.betas[t].view(-1, 1, 1, 1)
        
        # Predict x_0
        pred_x0 = (x_t - torch.sqrt(1 - alpha_cumprod_t) * predicted_noise) / torch.sqrt(alpha_cumprod_t)
        pred_x0 = torch.clamp(pred_x0, -1, 1)
        
        # Compute mean of p(x_{t-1} | x_t)
        sqrt_alpha_t = torch.sqrt(alpha_t)
        sqrt_one_minus_alpha_cumprod_prev = torch.sqrt(1 - self.alphas_cumprod[t-1]).view(-1, 1, 1, 1)
        
        mean = (sqrt_alpha_t * (1 - self.alphas_cumprod[t-1]) / (1 - alpha_cumprod_t)) * x_t + \
               (torch.sqrt(self.alphas_cumprod[t-1]) * beta_t / (1 - alpha_cumprod_t)) * pred_x0
        
        # Add noise (except at last step)
        if t[0] > 0:
            noise = torch.randn_like(x_t)
            variance = beta_t * (1 - self.alphas_cumprod[t-1]) / (1 - alpha_cumprod_t)
            variance = torch.clamp(variance, min=1e-20)
            return mean + torch.sqrt(variance) * noise
        else:
            return mean
    
    def compute_constraint_violation(self, x, constraints):
        """
        Compute how much the generated image violates design constraints.
        
        Args:
            x: [B, C, H, W] generated image
            constraints: dict with constraint specifications
            
        Returns:
            violation: scalar, higher = more violation
        """
        total_violation = 0.0
        
        # Spatial constraints (e.g., objects must be certain distance apart)
        if "min_distance" in constraints:
            coords = constraints["coords"]  # [B, N, 2]
            dist_matrix = torch.cdist(coords, coords)  # [B, N, N]
            min_dist = constraints["min_distance"]
            violations = F.relu(min_dist - dist_matrix)
            total_violation += violations.sum()
        
        # Continuity constraints (e.g., lanes must be continuous)
        if "continuity" in constraints:
            # Compute gradient magnitude (high = discontinuous)
            grad_x = x[:, :, :, 1:] - x[:, :, :, :-1]
            grad_y = x[:, :, 1:, :] - x[:, :, :-1, :]
            grad_mag = torch.sqrt(grad_x[:, :, :, :-1]**2 + grad_y[:, :, :-1, :]**2)
            
            # Penalize high gradients
            threshold = constraints["continuity"]["threshold"]
            violations = F.relu(grad_mag - threshold)
            total_violation += violations.mean() * constraints["continuity"]["weight"]
        
        # Symmetry constraints
        if "symmetry" in constraints:
            axis = constraints["symmetry"]["axis"]  # 'vertical' or 'horizontal'
            if axis == "vertical":
                left = x[:, :, :, :x.shape[3]//2]
                right = torch.flip(x[:, :, :, x.shape[3]//2:], dims=[3])
                if left.shape != right.shape:
                    right = right[:, :, :, :left.shape[3]]
                violation = F.mse_loss(left, right)
            else:
                top = x[:, :, :x.shape[2]//2, :]
                bottom = torch.flip(x[:, :, x.shape[2]//2:, :], dims=[2])
                if top.shape != bottom.shape:
                    bottom = bottom[:, :, :top.shape[2], :]
                violation = F.mse_loss(top, bottom)
            total_violation += violation * constraints["symmetry"]["weight"]
        
        # Primitive constraints (from Direction 2)
        if "primitives" in constraints:
            primitive_module = constraints["primitives"]["module"]
            target_scores = constraints["primitives"]["target_scores"]
            
            # Extract features from current generation
            features = self._extract_features(x)
            current_scores, _, _ = primitive_module.encode_to_primitives(
                features, domain=constraints["primitives"]["domain"]
            )
            
            # Match target primitive activations
            violation = F.mse_loss(current_scores, target_scores)
            total_violation += violation * constraints["primitives"]["weight"]
        
        return total_violation
    
    def _extract_features(self, x):
        """Extract scene features from generated image (placeholder)"""
        # In practice, use your trained encoder
        return F.adaptive_avg_pool2d(x, (1, 1)).view(x.shape[0], -1)
    
    @torch.no_grad()
    def sample(self, batch_size=1, constraints=None, constraint_weight=1.0, 
               return_intermediates=False):
        """
        Generate new scenes satisfying constraints.
        
        Args:
            batch_size: number of scenes to generate
            constraints: design constraints to satisfy
            constraint_weight: strength of constraint guidance
            return_intermediates: return generation trajectory
            
        Returns:
            generated: [B, C, H, W] generated scenes
            intermediates: optional list of intermediate generations
        """
        device = next(self.parameters()).device
        
        # Start from pure noise
        x = torch.randn(batch_size, self.in_channels, 
                       self.img_size, self.img_size).to(device)
        
        intermediates = [] if return_intermediates else None
        
        # Reverse diffusion
        for t in reversed(range(self.timesteps)):
            t_batch = torch.full((batch_size,), t, device=device, dtype=torch.long)
            x = self.p_sample(x, t_batch, constraints, constraint_weight)
            
            if return_intermediates and t % 100 == 0:
                intermediates.append(x.cpu())
        
        if return_intermediates:
            return x, intermediates
        return x
    
    def training_loss(self, x_start, constraints=None):
        """
        Training loss for diffusion model.
        
        Args:
            x_start: [B, C, H, W] clean images
            constraints: optional constraints for the scenes
            
        Returns:
            loss: scalar
        """
        B = x_start.shape[0]
        device = x_start.device
        
        # Random timesteps
        t = torch.randint(0, self.timesteps, (B,), device=device).long()
        
        # Sample noise
        noise = torch.randn_like(x_start)
        
        # Forward diffusion
        x_noisy = self.q_sample(x_start, t, noise)
        
        # Predict noise
        predicted_noise = self.unet(x_noisy, t)
        
        # MSE loss
        loss = F.mse_loss(predicted_noise, noise)
        
        # Optional: constraint loss on generated samples
        if constraints is not None and torch.rand(1).item() < 0.1:  # 10% of time
            with torch.no_grad():
                generated = self.p_sample(x_noisy, t, constraints, constraint_weight=0.5)
            
            violation = self.compute_constraint_violation(generated, constraints)
            loss = loss + 0.01 * violation
        
        return loss


class UNetWithConstraints(nn.Module):
    """UNet architecture for diffusion denoising"""
    def __init__(self, in_channels=3, out_channels=3, d_model=256):
        super().__init__()
        
        # Time embedding
        self.time_embed = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.SiLU(),
            nn.Linear(d_model * 4, d_model)
        )
        
        # Encoder
        self.enc1 = self._make_block(in_channels, 64, d_model)
        self.enc2 = self._make_block(64, 128, d_model)
        self.enc3 = self._make_block(128, 256, d_model)
        self.enc4 = self._make_block(256, 512, d_model)
        
        # Bottleneck
        self.bottleneck = self._make_block(512, 512, d_model)
        
        # Decoder
        self.dec4 = self._make_block(512 + 512, 256, d_model)
        self.dec3 = self._make_block(256 + 256, 128, d_model)
        self.dec2 = self._make_block(128 + 128, 64, d_model)
        self.dec1 = self._make_block(64 + 64, out_channels, d_model, final=True)
        
        self.pool = nn.MaxPool2d(2)
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        
    def _make_block(self, in_ch, out_ch, time_dim, final=False):
        if final:
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, padding=1),
            )
        return ResidualBlockWithTime(in_ch, out_ch, time_dim)
    
    def get_time_embedding(self, timesteps, d_model=256):
        """Sinusoidal time embedding"""
        half_dim = d_model // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=timesteps.device) * -embeddings)
        embeddings = timesteps[:, None] * embeddings[None, :]
        embeddings = torch.cat([torch.sin(embeddings), torch.cos(embeddings)], dim=-1)
        return embeddings
    
    def forward(self, x, t):
        """
        Args:
            x: [B, C, H, W] noisy input
            t: [B] timesteps
            
        Returns:
            predicted_noise: [B, C, H, W]
        """
        # Time embedding
        t_emb = self.get_time_embedding(t, 256)
        t_emb = self.time_embed(t_emb)
        
        # Encoder
        e1 = self.enc1(x, t_emb)
        e2 = self.enc2(self.pool(e1), t_emb)
        e3 = self.enc3(self.pool(e2), t_emb)
        e4 = self.enc4(self.pool(e3), t_emb)
        
        # Bottleneck
        b = self.bottleneck(self.pool(e4), t_emb)
        
        # Decoder with skip connections
        d4 = self.dec4(torch.cat([self.upsample(b), e4], dim=1), t_emb)
        d3 = self.dec3(torch.cat([self.upsample(d4), e3], dim=1), t_emb)
        d2 = self.dec2(torch.cat([self.upsample(d3), e2], dim=1), t_emb)
        d1 = self.dec1(torch.cat([self.upsample(d2), e1], dim=1), t_emb)
        
        return d1


class ResidualBlockWithTime(nn.Module):
    """Residual block with time conditioning"""
    def __init__(self, in_channels, out_channels, time_dim):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.time_mlp = nn.Linear(time_dim, out_channels)
        self.norm1 = nn.GroupNorm(8, out_channels)
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.act = nn.SiLU()
        
        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, 1)
        else:
            self.shortcut = nn.Identity()
    
    def forward(self, x, t_emb):
        h = self.conv1(x)
        h = self.norm1(h)
        h = self.act(h)
        
        # Add time conditioning
        h = h + self.time_mlp(t_emb)[:, :, None, None]
        
        h = self.conv2(h)
        h = self.norm2(h)
        h = self.act(h)
        
        return h + self.shortcut(x)


class MultiObjectiveGenerator(nn.Module):
    """
    Generates scenes optimizing multiple design objectives.
    
    Example objectives:
    - Minimize accident risk (safety)
    - Maximize traffic flow (efficiency)
    - Minimize cost (budget)
    - Satisfy accessibility standards (equity)
    """
    def __init__(self, diffusion_model, objectives):
        super().__init__()
        self.diffusion = diffusion_model
        self.objectives = objectives
        
        # Learned weights for multi-objective optimization
        self.objective_weights = nn.Parameter(torch.ones(len(objectives)))
        
    def evaluate_objectives(self, x, constraints):
        """
        Evaluate all objectives for a generated scene.
        
        Returns:
            scores: [n_objectives] scores for each objective
        """
        scores = []
        for obj in self.objectives:
            score = obj.evaluate(x, constraints)
            scores.append(score)
        return torch.stack(scores)
    
    def generate_pareto_optimal(self, constraints, n_samples=10):
        """
        Generate multiple scenes exploring the Pareto frontier.
        
        Returns:
            scenes: [n_samples, C, H, W]
            objective_scores: [n_samples, n_objectives]
        """
        scenes = []
        scores = []
        
        for i in range(n_samples):
            # Vary constraint weights to explore trade-offs
            weight_sample = F.softmax(torch.randn(len(self.objectives)), dim=0)
            
            # Generate with these weights
            scene = self.diffusion.sample(
                batch_size=1,
                constraints=constraints,
                constraint_weight=weight_sample.mean().item()
            )
            
            # Evaluate
            obj_scores = self.evaluate_objectives(scene, constraints)
            
            scenes.append(scene)
            scores.append(obj_scores)
        
        scenes = torch.cat(scenes, dim=0)
        scores = torch.stack(scores)
        
        return scenes, scores


if __name__ == "__main__":
    """Demo usage"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Create diffusion model
    diffusion = ConstraintGuidedDiffusion(
        img_size=256,
        in_channels=3,
        d_model=256,
        timesteps=1000
    ).to(device)
    
    print("=" * 50)
    print("Direction 3: Generative Design-Aware Synthesis")
    print("=" * 50)
    
    # Define constraints
    constraints = {
        "min_distance": 20.0,
        "coords": torch.rand(1, 10, 2).to(device) * 256,  # 10 objects
        "continuity": {
            "threshold": 0.3,
            "weight": 1.0
        },
        "symmetry": {
            "axis": "vertical",
            "weight": 0.5
        }
    }
    
    print("\nGenerating constrained scene...")
    generated = diffusion.sample(
        batch_size=1,
        constraints=constraints,
        constraint_weight=1.0
    )
    print(f"Generated scene: {generated.shape}")
    print(f"Value range: [{generated.min():.3f}, {generated.max():.3f}]")
    
    # Training example
    print("\nTraining loss example...")
    x_train = torch.randn(4, 3, 256, 256).to(device)
    loss = diffusion.training_loss(x_train, constraints)
    print(f"Training loss: {loss.item():.4f}")
    
    print("\nConstraint violation check...")
    violation = diffusion.compute_constraint_violation(generated, constraints)
    print(f"Constraint violation: {violation.item():.4f}")

