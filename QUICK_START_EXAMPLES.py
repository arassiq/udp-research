# -*- coding: utf-8 -*-
"""
Quick Start Examples for Design-Aware CV System

Copy-paste these examples to get started quickly!
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# ============================================================================
# EXAMPLE 1: Test Your Fixed Base Model
# ============================================================================

def example1_test_base_model():
    """Test that encodertest.py works after fixes"""
    from encodertest import UDPModel, SynthDataset, collate, to_device_batch
    
    print("="*60)
    print("EXAMPLE 1: Testing Fixed Base UDP Model")
    print("="*60)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Create model
    model = UDPModel(K=48, rules=("adj","flow"), Hb=256, Wb=256).to(device)
    
    # Create dataset
    ds = SynthDataset(n=100, H=256, W=256)
    dl = DataLoader(ds, batch_size=4, collate_fn=collate)
    
    # Test forward pass
    batch = next(iter(dl))
    batch = to_device_batch(batch)
    
    with torch.no_grad():
        scene_logits, node_scores, edit_mask, coords_bev = model(
            batch["image"], 
            batch["H_cam2bev"]
        )
    
    print(f"✓ Scene logits: {scene_logits.shape}")
    print(f"✓ Node scores (adj): {node_scores['adj'].shape}")
    print(f"✓ Edit mask: {edit_mask.shape}")
    print(f"✓ Coords BEV: {coords_bev.shape}")
    print("\nBase model working! ✓")


# ============================================================================
# EXAMPLE 2: Rule Discovery - Find Hidden Patterns
# ============================================================================

def example2_discover_rules():
    """Discover latent rules from synthetic data"""
    from direction1_rule_discovery import RuleDiscoveryModule, rule_discovery_loss
    from encodertest import SynthDataset, UDPModel, collate, to_device_batch
    
    print("\n" + "="*60)
    print("EXAMPLE 2: Rule Discovery")
    print("="*60)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Models
    base_model = UDPModel(K=48, rules=("adj","flow")).to(device)
    rule_discovery = RuleDiscoveryModule(
        d_scene=256, 
        n_latent_rules=8,
        n_output_rules=2
    ).to(device)
    
    # Data
    ds = SynthDataset(n=100)
    dl = DataLoader(ds, batch_size=8, collate_fn=collate)
    batch = to_device_batch(next(iter(dl)))
    
    # Extract scene features
    with torch.no_grad():
        tokens, coords = base_model.backbone(batch["image"])
        X, E, _ = base_model.rel(tokens, coords, batch["H_cam2bev"])
        H_nodes, H_scene, attn = base_model.udp(X)
    
    # Discover rules
    discovered_violations, mu, logvar, interpretations = rule_discovery(
        H_scene, return_interpretations=True
    )
    
    print("\n✓ Discovered latent rules:")
    print(f"  Latent rule dimensions: {mu.shape}")
    print(f"  Sample rule: {mu[0, :4].detach().cpu().numpy()}")
    
    print("\n✓ Interpretable dimensions:")
    for name, score in interpretations.items():
        print(f"  {name}: {score[0].item():.3f}")
    
    # Compute loss
    loss, loss_dict = rule_discovery_loss(
        discovered_violations, 
        batch["udp_targets"], 
        mu, 
        logvar
    )
    
    print(f"\n✓ Training loss: {loss.item():.4f}")
    print(f"  Reconstruction: {loss_dict['rule_recon']:.4f}")
    print(f"  KL divergence: {loss_dict['rule_kld']:.4f}")


# ============================================================================
# EXAMPLE 3: Cross-Domain Transfer - Roads to Cells
# ============================================================================

def example3_cross_domain_transfer():
    """Transfer knowledge from roads to biological cells"""
    from direction2_universal_primitives import UniversalDesignPrimitives
    from encodertest import UDPModel
    
    print("\n" + "="*60)
    print("EXAMPLE 3: Cross-Domain Transfer")
    print("="*60)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Create primitive module
    primitives = UniversalDesignPrimitives(d_model=256, n_primitives=8).to(device)
    
    # Simulate features from different domains
    road_features = torch.randn(4, 256).to(device)
    
    print("\n✓ Encoding road scene to universal primitives...")
    road_prims, road_feats, road_attn = primitives.encode_to_primitives(
        road_features, domain="roads"
    )
    
    print(f"  Primitive scores: {road_prims[0].detach().cpu().numpy()}")
    print(f"  Active primitives: {primitives.primitive_names}")
    
    print("\n✓ Transferring to cell domain...")
    cell_features, cell_prims = primitives.transfer(
        road_features, 
        source_domain="roads",
        target_domain="cells"
    )
    
    print(f"  Transferred features: {cell_features.shape}")
    print(f"  Cell primitive scores: {cell_prims[0].detach().cpu().numpy()}")
    
    # Measure consistency
    consistency = torch.nn.functional.cosine_similarity(
        road_prims, cell_prims, dim=-1
    ).mean()
    print(f"\n✓ Primitive consistency: {consistency.item():.3f}")
    print("  (Higher = more consistent transfer)")
    
    # Decode back to roads
    reconstructed = primitives.decode_from_primitives(road_prims, "roads")
    recon_error = torch.nn.functional.mse_loss(road_features, reconstructed)
    print(f"\n✓ Reconstruction error: {recon_error.item():.4f}")
    print("  (Lower = better information preservation)")


# ============================================================================
# EXAMPLE 4: Generate Constrained Scenes
# ============================================================================

def example4_generate_scenes():
    """Generate new scenes satisfying design constraints"""
    from direction3_generative_synthesis import ConstraintGuidedDiffusion
    
    print("\n" + "="*60)
    print("EXAMPLE 4: Constrained Scene Generation")
    print("="*60)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Create diffusion model
    diffusion = ConstraintGuidedDiffusion(
        img_size=256,
        in_channels=3,
        d_model=128,  # Smaller for faster demo
        timesteps=100  # Fewer steps for demo
    ).to(device)
    
    print("\n✓ Defining design constraints...")
    constraints = {
        "min_distance": 20.0,
        "coords": torch.rand(1, 10, 2).to(device) * 256,
        "continuity": {
            "threshold": 0.3,
            "weight": 1.0
        },
        "symmetry": {
            "axis": "vertical",
            "weight": 0.5
        }
    }
    
    print("  - Minimum distance between objects: 20px")
    print("  - Flow continuity threshold: 0.3")
    print("  - Vertical symmetry weight: 0.5")
    
    print("\n✓ Generating constrained scene...")
    print("  (This may take 30-60 seconds...)")
    
    generated = diffusion.sample(
        batch_size=1,
        constraints=constraints,
        constraint_weight=1.0
    )
    
    print(f"\n✓ Generated scene: {generated.shape}")
    print(f"  Value range: [{generated.min():.2f}, {generated.max():.2f}]")
    
    # Check constraint satisfaction
    violation = diffusion.compute_constraint_violation(generated, constraints)
    print(f"\n✓ Constraint violation: {violation.item():.4f}")
    print("  (Lower = better constraint satisfaction)")
    
    # Note: To actually view the image, you'd do:
    # import matplotlib.pyplot as plt
    # plt.imshow(generated[0].permute(1,2,0).cpu().numpy())
    # plt.show()


# ============================================================================
# EXAMPLE 5: Explainable Violation Detection
# ============================================================================

def example5_explainable_detection():
    """Get human-readable explanations for violations"""
    from direction4_neurosymbolic_hybrid import (
        NeuralSymbolicBridge, 
        ExplainableViolationDetector,
        DifferentiableLogicEngine
    )
    from encodertest import UDPModel, SynthDataset, collate, to_device_batch
    
    print("\n" + "="*60)
    print("EXAMPLE 5: Explainable Violation Detection")
    print("="*60)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Models
    base_model = UDPModel(K=48, rules=("adj","flow")).to(device)
    bridge = NeuralSymbolicBridge(d_features=256, n_predicates=20).to(device)
    explainer = ExplainableViolationDetector(bridge).to(device)
    
    # Data with known violation
    ds = SynthDataset(n=10)
    dl = DataLoader(ds, batch_size=2, collate_fn=collate)
    batch = to_device_batch(next(iter(dl)))
    
    # Extract features
    with torch.no_grad():
        tokens, coords = base_model.backbone(batch["image"])
        X, E, _ = base_model.rel(tokens, coords, batch["H_cam2bev"])
        H_nodes, H_scene, attn = base_model.udp(X)
    
    print("\n✓ Analyzing scene with symbolic reasoning...")
    
    # Get symbolic analysis
    symbolic_output = bridge(H_scene)
    
    print(f"\n✓ Grounded predicates: {symbolic_output['predicates'].shape}")
    print(f"  Sample predicate values:")
    pred_sample = symbolic_output['predicates'][0, :5].detach().cpu().numpy()
    for i, val in enumerate(pred_sample):
        print(f"    {bridge.predicate_names[i]}: {val:.3f}")
    
    # Get explanation
    violation_score, explanation = explainer(H_scene)
    
    print(f"\n✓ Violation probability: {violation_score[0].item():.3f}")
    
    # Generate human-readable explanation
    text_explanation = explainer.generate_text_explanation(explanation)
    print(f"\n✓ Explanation:")
    print(text_explanation)
    
    # Show fuzzy logic operations
    print("\n✓ Differentiable logic operations:")
    logic = DifferentiableLogicEngine()
    a = torch.tensor([0.8])
    b = torch.tensor([0.6])
    print(f"  P(lane_continuous) = {a[0]:.2f}")
    print(f"  P(lane_adjacent) = {b[0]:.2f}")
    print(f"  P(lane_continuous AND lane_adjacent) = {logic.fuzzy_and(a, b)[0]:.2f}")
    print(f"  P(lane_continuous OR lane_adjacent) = {logic.fuzzy_or(a, b)[0]:.2f}")


# ============================================================================
# EXAMPLE 6: Full Integrated System
# ============================================================================

def example6_integrated_system():
    """Use all 4 directions together"""
    from integrated_design_aware_cv import UnifiedDesignAwareCV
    from encodertest import UDPModel, SynthDataset, collate
    
    print("\n" + "="*60)
    print("EXAMPLE 6: Full Integrated System")
    print("="*60)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Create base model
    base_model = UDPModel(K=48, rules=("adj","flow")).to(device)
    
    # Wrap in integrated system
    integrated = UnifiedDesignAwareCV(
        base_udp_model=base_model,
        config={
            'n_latent_rules': 8,
            'n_primitives': 8,
            'n_predicates': 20,
            'enable_generation': False,  # Can enable if you have time
            'use_rule_discovery': True,
            'use_primitives': True,
            'use_symbolic': True,
        }
    ).to(device)
    
    total_params = sum(p.numel() for p in integrated.parameters())
    print(f"\n✓ Created integrated model")
    print(f"  Total parameters: {total_params:,}")
    
    # Test data
    ds = SynthDataset(n=10)
    dl = DataLoader(ds, batch_size=2, collate_fn=collate)
    batch = next(iter(dl))
    
    # Move to device
    img = batch["image"].to(device)
    H = batch["H_cam2bev"].to(device)
    
    print("\n✓ Running full forward pass...")
    outputs = integrated(img, H, domain="roads", mode="explain")
    
    print(f"\n✓ Output components:")
    for key in sorted(outputs.keys()):
        if torch.is_tensor(outputs[key]):
            print(f"  {key}: {outputs[key].shape}")
        elif isinstance(outputs[key], dict):
            print(f"  {key}: dict with {len(outputs[key])} keys")
        elif isinstance(outputs[key], str):
            print(f"  {key}: [text explanation]")
    
    if "text_explanation" in outputs:
        print(f"\n✓ Symbolic Explanation:")
        print(outputs["text_explanation"])
    
    if "rule_interpretations" in outputs:
        print(f"\n✓ Discovered Rule Interpretations:")
        for name, score in outputs["rule_interpretations"].items():
            print(f"  {name}: {score[0].item():.3f}")
    
    if "primitive_scores" in outputs:
        print(f"\n✓ Universal Primitive Activations:")
        prim_names = integrated.primitives.primitive_names
        prim_scores = outputs["primitive_scores"][0].detach().cpu().numpy()
        for name, score in zip(prim_names, prim_scores):
            print(f"  {name}: {score:.3f}")
    
    print("\n✓ Cross-domain transfer test...")
    transfer_results = integrated.transfer_to_domain(
        img, H, 
        source_domain="roads",
        target_domain="cells"
    )
    print(f"  Transfer successful!")
    print(f"  Primitive consistency: {torch.nn.functional.cosine_similarity(transfer_results['transfer_primitives'], transfer_results['target_primitive_scores'], dim=-1).mean():.3f}")


# ============================================================================
# EXAMPLE 7: Training Loop
# ============================================================================

def example7_training_loop():
    """Complete training example"""
    from integrated_design_aware_cv import UnifiedDesignAwareCV, IntegratedTrainer
    from encodertest import UDPModel, SynthDataset, collate, to_device_batch
    
    print("\n" + "="*60)
    print("EXAMPLE 7: Training Loop")
    print("="*60)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Setup
    base_model = UDPModel(K=48, rules=("adj","flow")).to(device)
    model = UnifiedDesignAwareCV(base_model).to(device)
    
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=3e-4,
        weight_decay=1e-2
    )
    
    trainer = IntegratedTrainer(model, optimizer, device)
    
    # Data
    ds = SynthDataset(n=100)
    dl = DataLoader(ds, batch_size=4, shuffle=True, collate_fn=collate)
    
    print(f"\n✓ Training for 3 iterations (demo)...")
    
    for i, batch in enumerate(dl):
        if i >= 3:  # Just 3 iterations for demo
            break
        
        batch = to_device_batch(batch)
        
        # Training step
        loss_dict = trainer.training_step(batch, domain="roads")
        
        print(f"\n  Iteration {i+1}:")
        print(f"    Total loss: {loss_dict['total']:.4f}")
        print(f"    Base scene: {loss_dict.get('base_scene', 0):.4f}")
        print(f"    Rule discovery: {loss_dict.get('rule_discovery', 0):.4f}")
        print(f"    Primitives: {loss_dict.get('primitives', 0):.4f}")
        print(f"    Unified: {loss_dict.get('unified', 0):.4f}")
    
    print("\n✓ Training loop working!")


# ============================================================================
# MAIN: Run All Examples
# ============================================================================

if __name__ == "__main__":
    import sys
    
    examples = {
        "1": ("Base Model", example1_test_base_model),
        "2": ("Rule Discovery", example2_discover_rules),
        "3": ("Cross-Domain Transfer", example3_cross_domain_transfer),
        "4": ("Scene Generation", example4_generate_scenes),
        "5": ("Explainable Detection", example5_explainable_detection),
        "6": ("Integrated System", example6_integrated_system),
        "7": ("Training Loop", example7_training_loop),
    }
    
    print("\n" + "="*60)
    print("DESIGN-AWARE CV: QUICK START EXAMPLES")
    print("="*60)
    print("\nAvailable examples:")
    for key, (name, _) in examples.items():
        print(f"  {key}. {name}")
    print("  all. Run all examples")
    print("="*60)
    
    if len(sys.argv) > 1:
        choice = sys.argv[1]
    else:
        choice = input("\nEnter example number (or 'all'): ").strip()
    
    if choice.lower() == "all":
        for key in sorted(examples.keys()):
            name, func = examples[key]
            try:
                func()
            except Exception as e:
                print(f"\n✗ Example {key} failed: {e}")
    elif choice in examples:
        name, func = examples[choice]
        try:
            func()
        except Exception as e:
            print(f"\n✗ Example failed: {e}")
            import traceback
            traceback.print_exc()
    else:
        print(f"\nInvalid choice: {choice}")
        print("Usage: python QUICK_START_EXAMPLES.py [1-7|all]")
    
    print("\n" + "="*60)
    print("Done! See RESEARCH_ROADMAP.md for more details.")
    print("="*60)

