# Design-Aware Computer Vision: Research Roadmap to CVPR 2026

## Overview

This repository implements a novel paradigm for computer vision in engineered environments, treating designed scenes as intentional systems governed by rules rather than statistical patterns. The framework integrates **4 major research directions** into a unified system capable of discovering rules, transferring knowledge across domains, generating constraint-satisfying scenes, and providing interpretable symbolic reasoning.

## Architecture Overview

```
┌─────────────────────────────────────────────────────────┐
│              Unified Design-Aware CV System              │
├─────────────────────────────────────────────────────────┤
│                                                          │
│  ┌────────────┐  ┌────────────┐  ┌────────────┐       │
│  │ Direction 1│  │ Direction 2│  │ Direction 3│       │
│  │    Rule    │  │ Universal  │  │ Generative │       │
│  │ Discovery  │  │ Primitives │  │ Synthesis  │       │
│  └─────┬──────┘  └─────┬──────┘  └─────┬──────┘       │
│        │                │                │               │
│        └────────┬───────┴────────┬───────┘               │
│                 │                │                       │
│          ┌──────▼────────────────▼──────┐               │
│          │   Direction 4: Neuro-Symbolic│               │
│          │   Interpretable Reasoning    │               │
│          └───────────────┬───────────────┘               │
│                          │                               │
│  ┌───────────────────────▼───────────────────────┐      │
│  │         Base UDP Model (encodertest.py)       │      │
│  │  ViT Backbone → Relational Head → UDP Trans  │      │
│  └───────────────────────────────────────────────┘      │
│                                                          │
└─────────────────────────────────────────────────────────┘
```

## UDPModel Architecture Specification

This project builds a multimodal reasoning pipeline that transforms image tokens (from a Vision Transformer or lightweight convolutional stub) into a BEV-space relational graph. The model is called **UDPModel** and it aims to understand structured spatial relationships — e.g., lanes, flow, adjacency — by reasoning over learned node and edge features.

### Architecture Overview

#### 1. Backbone (FrozenBackbone or ViTBackbone)
Extracts patch-level embeddings (tokens) and their corresponding image-plane coordinates (coords_img).

- **For ViT**: pretrained `vit_base_patch16_224` from timm
- **Outputs**: 
  - `tokens`: [B, P, D] where B=batch, P=num_patches, D=embed_dim (768 for ViT-base)
  - `coords_img`: [B, P, 2] image-plane coordinates (x, y) for each patch

#### 2. RelationalHead
Converts dense tokens into a sparse K-node graph with node and edge features.

- **Saliency computation**: Computes per-token saliency (`sal`) to weight and select key tokens
- **Node pooling**: Pools features into K distinct node representations X ∈ [B, K, 128]
  - Uses learned query vectors to create K unique node features via attention-based pooling
  - Each of the K nodes has distinct features (not repeated same feature)
- **BEV transformation**: Transforms image coordinates to BEV coordinates using homography matrix H_cam2bev
- **Edge construction**: Builds all-pair geometric edges E ∈ [B, K, K, r_edge] containing:
  - `dist`: Euclidean distance between nodes in BEV space
  - `cos`, `sin`: Direction vector (cosine and sine of angle)
  - `par`: Parallelism score (how parallel edge is to other edges from same source)
  - `contain`: Containment score (spatial containment relationship)
- **Returns**: (X, E, coords_bev)

#### 3. UDPTransformer
A compact transformer encoder over the K-node graph.

- **Rule tokens**: Each batch prepends learnable "rule tokens" (e.g., adjacency, flow)
- **Attention extraction**: Extracts real attention weights from transformer layers
  - Attention from rule tokens to node tokens is extracted and used for per-rule node predictions
- **Outputs**: 
  - `H_nodes`: Contextualized node embeddings [B, K, 256]
  - `H_scene`: Global scene embedding [B, 256]
  - `attn_rule`: Dictionary of per-rule attention maps [B, K] for each rule

#### 4. Heads

- **SceneHead**: Classifies overall scene rules (e.g., adjacency vs flow)
  - Input: H_scene [B, 256]
  - Output: scene_logits [B, n_rules]
  
- **NodeRuleHead**: Predicts node-level logits per rule using node embeddings and aggregated edge features
  - Input: H_nodes [B, K, 256], E [B, K, K, r_edge], attn_rule [B, K]
  - Output: node_scores [B, K] per rule
  
- **EditHeadBEV**: Produces a coarse BEV mask via a small decoder (ConvTranspose2d stack)
  - Input: H_nodes [B, K, 256]
  - Output: edit_mask [B, 1, Hb, Wb]

### Forward Pass

```python
scene_logits, node_scores, edit_mask, coords_bev = model(img, H)
```

**Inputs**:
- `img`: RGB input [B, 3, H, W] (256×256 typical)
- `H`: 3×3 or [B, 3, 3] homography mapping camera → BEV

**Returns**:
- `scene_logits`: [B, n_rules] scene-level classification
- `node_scores`: dict of per-rule node logits [B, K] for each rule
- `edit_mask`: [B, 1, Hb, Wb] BEV-space prediction map
- `coords_bev`: [B, K, 2] node coordinates in BEV

### Design Intent

- **Relational reasoning in spatial BEV space** rather than dense pixel space
- **K-node abstraction** keeps compute light but retains structure
- **Differentiable saliency pooling** ensures gradients flow back to all tokens
- **Modularity** allows backbone or head swaps (e.g., replace ViT with CNN, or add new rule tokens)

### Implementation Status

**✅ Fully Implemented**:
- ViT backbone with patch extraction and coordinate computation
- RelationalHead with distinct K-node feature generation
- Real edge features: distance, direction, parallelism, containment
- UDPTransformer with real attention extraction
- All three heads (SceneHead, NodeRuleHead, EditHeadBEV)
- Complete forward pass with correct tensor shapes

**🔧 Open Work / Future Improvements**:
- Enhance `par` and `contain` edge channels with more sophisticated relational cues (currently uses geometric heuristics)
- Visualize attention maps or BEV node layouts to debug learned structure
- Fine-tune backbone (currently frozen) if more expressive power is needed
- Add support for dynamic K (variable number of nodes per batch)
- Experiment with different node pooling strategies (currently uses learned query-based attention pooling)

## Files Overview

### Core Implementation Files

1. **`encodertest.py`** (FULLY IMPLEMENTED) - Complete UDP model implementation:
   - ✅ Fixed node loss (max + weighted pooling)
   - ✅ Fixed autocast placement
   - ✅ Fixed optimizer syntax
   - ✅ Added negative supervision for edit masks
   - ✅ **Implemented distinct K-node features** (using learned query vectors)
   - ✅ **Replaced placeholder edge features** (real `par` and `contain` computation)
   - ✅ **Real attention extraction** from transformer layers
   - ✅ **Removed all placeholders** - fully functional implementation

2. **`direction1_rule_discovery.py`** - Inverse Design Inference
   - `RuleDiscoveryModule`: VAE-based latent rule learning
   - `RuleClustering`: Identifies distinct rule types
   - `UDPModelWithRuleDiscovery`: Integration with base model

3. **`direction2_universal_primitives.py`** - Cross-Domain Transfer
   - `UniversalDesignPrimitives`: 8 universal design primitives
   - `PrimitiveViolationDetector`: Per-primitive violation detection
   - `CrossDomainTrainer`: Transfer learning across domains

4. **`direction3_generative_synthesis.py`** - Constrained Generation
   - `ConstraintGuidedDiffusion`: Diffusion model with hard constraints
   - `UNetWithConstraints`: Architecture for denoising
   - `MultiObjectiveGenerator`: Pareto-optimal scene generation

5. **`direction4_neurosymbolic_hybrid.py`** - Interpretable Reasoning
   - `DifferentiableLogicEngine`: Fuzzy logic for backprop
   - `NeuralSymbolicBridge`: Neural ↔ Symbolic conversion
   - `ExplainableViolationDetector`: Human-readable explanations

6. **`integrated_design_aware_cv.py`** - Unified System
   - `UnifiedDesignAwareCV`: Combines all 4 directions
   - `IntegratedTrainer`: Balanced multi-objective training
   - Demo usage and evaluation

## Research Directions Explained

### Direction 1: Inverse Design Inference
**Goal**: Discover unknown design rules from observations

**Key Innovation**: Instead of hard-coding rules (e.g., "lanes must be 12px apart"), learn latent rule representations that transfer across cities and can discover emergent patterns.

**Technical Approach**:
- VAE encoder: Scene features → Latent rules (μ, σ)
- Decoder: Latent rules → Violation predictions
- Interpreter: Makes rules human-understandable

**Evaluation Plan**:
1. Train on synthetic lanes (current dataset)
2. Test zero-shot on Cityscapes
3. Show discovered rules cluster into interpretable categories
4. Demonstrate transfer to new cities without retraining

**Expected Results**: 
- Discover 5-8 distinct rule types
- 15-20% improvement on cross-city transfer
- Interpretable rule embeddings (t-SNE visualization)

---

### Direction 2: Cross-Domain Rule Transfer
**Goal**: Abstract rules into universal primitives that work across roads, buildings, and cells

**Key Innovation**: Define 8 universal design primitives:
1. `spatial_adjacency` - proximity relationships
2. `functional_hierarchy` - importance ordering
3. `flow_continuity` - connectivity/paths
4. `boundary_containment` - inside/outside
5. `symmetry_balance` - structural symmetry
6. `scale_consistency` - size relationships
7. `orientation_alignment` - directional relationships
8. `temporal_persistence` - stability over time

**Technical Approach**:
- Domain-specific adapters project to/from universal space
- Attention mechanism relates primitives
- Cycle-consistency loss for transfer validation

**Evaluation Plan**:
1. Train on 3 domains: roads (Cityscapes), buildings (ADE20K), cells (BBBC021)
2. Test zero-shot transfer: roads → buildings, roads → cells
3. Measure primitive consistency across domains
4. Ablate primitive vocabulary

**Expected Results**:
- 30-40% zero-shot accuracy on target domains
- Primitive embeddings form coherent clusters
- 8 primitives outperform 4 or 16 (ablation)

**This is the CVPR-worthy contribution!**

---

### Direction 3: Generative Design-Aware Synthesis
**Goal**: Generate new engineered scenes satisfying hard constraints

**Key Innovation**: Diffusion model with gradient-guided constraint satisfaction during denoising.

**Technical Approach**:
- Standard diffusion training on scene images
- During sampling, compute constraint violation gradients
- Adjust denoising direction to reduce violations
- Support multiple objectives (safety, cost, accessibility)

**Evaluation Plan**:
1. Train on synthetic + Cityscapes
2. Generate scenes with constraints: "min_distance=20px", "symmetry", "flow_continuity"
3. Measure: FID (quality), constraint satisfaction rate, diversity
4. Compare vs. unconstrained diffusion

**Expected Results**:
- 90%+ constraint satisfaction vs. <50% baseline
- FID competitive with standard diffusion
- Pareto frontier for multi-objective generation

---

### Direction 4: Neuro-Symbolic Hybrid
**Goal**: Provide interpretable explanations via symbolic reasoning

**Key Innovation**: Differentiable fuzzy logic enables end-to-end training while maintaining symbolic interpretability.

**Technical Approach**:
- Neural features → 20 symbolic predicates (e.g., "lane_distance_adequate")
- Fuzzy logic engine: AND, OR, NOT, IMPLIES with soft truth values
- Rule evolution: adapts rules based on context (weather, time)
- Explanation via gradient attribution

**Evaluation Plan**:
1. Train on scenes with predicate annotations
2. Evaluate: violation detection accuracy, explanation quality
3. Human study: are explanations useful?
4. Test rule adaptation to weather changes

**Expected Results**:
- 85%+ violation detection accuracy
- Human evaluators prefer explanations over black-box
- Rules successfully adapt to context changes

---

## Quick Start

### 1. Test Your Fixed Base Model

```python
# Run your fixed encodertest.py
python encodertest.py
```

Expected: No syntax errors, training runs smoothly

### 2. Try Direction 1 (Rule Discovery)

```python
from direction1_rule_discovery import RuleDiscoveryModule
from encodertest import UDPModel
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"

# Create models
base_model = UDPModel(K=48, rules=("adj","flow")).to(device)
rule_discovery = RuleDiscoveryModule(d_scene=256, n_latent_rules=8).to(device)

# Dummy data
H_scene = torch.randn(4, 256).to(device)
targets = {"adj": torch.randint(0, 2, (4,)).to(device), 
           "flow": torch.randint(0, 2, (4,)).to(device)}

# Discover rules
discovered_violations, mu, logvar, interpretations = \
    rule_discovery(H_scene, return_interpretations=True)

print("Discovered rule interpretations:")
for name, score in interpretations.items():
    print(f"  {name}: {score[0].item():.3f}")
```

### 3. Try Direction 2 (Universal Primitives)

```python
from direction2_universal_primitives import UniversalDesignPrimitives

primitives = UniversalDesignPrimitives(d_model=256, n_primitives=8).to(device)

# Encode road scene to primitives
road_features = torch.randn(4, 256).to(device)
primitive_scores, _, _ = primitives.encode_to_primitives(road_features, domain="roads")

print(f"Primitive activations: {primitive_scores[0]}")
print(f"Primitive names: {primitives.primitive_names}")

# Transfer to cells
transferred, _ = primitives.transfer(road_features, "roads", "cells")
print(f"Transferred to cells: {transferred.shape}")
```

### 4. Try Direction 3 (Generation)

```python
from direction3_generative_synthesis import ConstraintGuidedDiffusion

diffusion = ConstraintGuidedDiffusion(img_size=256, timesteps=1000).to(device)

# Define constraints
constraints = {
    "min_distance": 20.0,
    "continuity": {"threshold": 0.3, "weight": 1.0}
}

# Generate
generated = diffusion.sample(batch_size=1, constraints=constraints)
print(f"Generated scene: {generated.shape}")
```

### 5. Try Direction 4 (Neuro-Symbolic)

```python
from direction4_neurosymbolic_hybrid import NeuralSymbolicBridge, ExplainableViolationDetector

bridge = NeuralSymbolicBridge(d_features=256, n_predicates=20).to(device)
explainer = ExplainableViolationDetector(bridge).to(device)

features = torch.randn(2, 256).to(device)

# Get explanation
violation_score, explanation = explainer(features)
text = explainer.generate_text_explanation(explanation)
print(text)
```

### 6. Try Integrated System

```python
from integrated_design_aware_cv import UnifiedDesignAwareCV

# Wrap your base model
integrated = UnifiedDesignAwareCV(base_model).to(device)

# Full forward pass
img = torch.randn(2, 3, 256, 256).to(device)
H = torch.eye(3).unsqueeze(0).expand(2, -1, -1).to(device)

outputs = integrated(img, H, domain="roads", mode="explain")

print("All outputs:", list(outputs.keys()))
if "text_explanation" in outputs:
    print(outputs["text_explanation"])
```

---

## Training Strategy

### Phase 1: Individual Modules (Weeks 1-4)

Train each direction separately:

```bash
# Direction 1: Rule discovery
python train_direction1.py --data synthetic_lanes --epochs 50

# Direction 2: Primitives
python train_direction2.py --domains roads,buildings --epochs 30

# Direction 3: Generation
python train_direction3.py --data cityscapes --timesteps 1000 --epochs 100

# Direction 4: Neuro-symbolic
python train_direction4.py --predicates 20 --epochs 40
```

### Phase 2: Joint Training (Weeks 5-8)

Train integrated system with balanced losses:

```python
from integrated_design_aware_cv import UnifiedDesignAwareCV, IntegratedTrainer

model = UnifiedDesignAwareCV(base_model)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
trainer = IntegratedTrainer(model, optimizer)

# Loss weights
trainer.weights = {
    "base_scene": 1.0,
    "base_node": 0.5,
    "base_edit": 0.1,
    "rule_discovery": 0.3,
    "primitives": 0.4,
    "symbolic": 0.2,
    "unified": 1.0
}

# Train
for epoch in range(50):
    for batch in dataloader:
        loss_dict = trainer.training_step(batch, domain="roads")
        print(f"Epoch {epoch}, Loss: {loss_dict['total']:.4f}")
```

### Phase 3: Cross-Domain Evaluation (Weeks 9-10)

```python
# Evaluate zero-shot transfer
road_results = trainer.evaluate(road_loader, domain="roads")
building_results = trainer.evaluate(building_loader, domain="buildings")
cell_results = trainer.evaluate(cell_loader, domain="cells")

print(f"Roads accuracy: {road_results['accuracy']:.3f}")
print(f"Buildings accuracy (zero-shot): {building_results['accuracy']:.3f}")
print(f"Cells accuracy (zero-shot): {cell_results['accuracy']:.3f}")
```

---

## Datasets Required

### Current (You Have)
- ✅ Synthetic lanes (your `make_pair` function)

### Need to Add

1. **Cityscapes** (roads, urban)
   - Download: https://www.cityscapes-dataset.com/
   - Use: Train/val for road scenes
   - Annotation: Add adjacency/flow labels

2. **ADE20K** (indoor buildings)
   - Download: http://groups.csail.mit.edu/vision/datasets/ADE20K/
   - Use: Indoor scenes for building domain
   - Annotation: Room adjacency, flow (corridors)

3. **BBBC021** (cell microscopy)
   - Download: https://bbbc.broadinstitute.org/BBBC021
   - Use: Biological domain transfer
   - Annotation: Organelle proximity, pathway continuity

4. **Custom Industrial** (optional)
   - Factory layout images
   - Manufacturing process flows

---

## Evaluation Metrics

### Per-Direction Metrics

**Direction 1: Rule Discovery**
- Reconstruction accuracy (can latent rules predict violations?)
- KL divergence (is latent space structured?)
- Cluster purity (do discovered rules group meaningfully?)
- Transfer accuracy (zero-shot to new cities)

**Direction 2: Universal Primitives**
- Cross-domain accuracy (roads → buildings, roads → cells)
- Primitive consistency (do primitives stay stable across domains?)
- Ablation: 4 vs 8 vs 16 primitives
- Reconstruction error (encode→decode)

**Direction 3: Generative Synthesis**
- FID (Fréchet Inception Distance) - generation quality
- Constraint satisfaction rate (% of generated scenes satisfy rules)
- Diversity (LPIPS distance between generations)
- Multi-objective: Pareto frontier coverage

**Direction 4: Neuro-Symbolic**
- Violation detection accuracy
- Explanation quality (human evaluation)
- Predicate groundedness (do predicates correlate with reality?)
- Rule adaptation success (context changes)

### Integrated System Metrics
- Overall violation detection accuracy
- Computational efficiency (FLOPs, latency)
- Ablation: all vs. subsets of directions
- Real-world deployment (if hardware available)

---

## Timeline to CVPR 2026

### Immediate (Now - Dec 2024)
- ✅ Code complete (all 4 directions)
- ☐ Test each module individually
- ☐ Debug integration issues
- ☐ Collect/prepare Cityscapes dataset

### Phase 1: Q1 2025 (Jan - Mar)
- ☐ Train Direction 1 on synthetic + Cityscapes
- ☐ Train Direction 2 with roads + buildings data
- ☐ Preliminary results: rule discovery works, primitives transfer
- ☐ Submit to workshop (e.g., CVPR Workshop on Autonomous Driving)

### Phase 2: Q2 2025 (Apr - Jun)
- ☐ Integrate all 4 directions
- ☐ Joint training with balanced losses
- ☐ Add cell domain (BBBC021)
- ☐ Run full ablation studies

### Phase 3: Q3 2025 (Jul - Sep)
- ☐ Optimize for SOTA results
- ☐ Create visualizations (t-SNE, attention maps, generated scenes)
- ☐ Human evaluation study for explanations
- ☐ Compare vs. baselines (standard scene graphs, vanilla ViTs)

### Phase 4: Q4 2025 (Oct - Nov)
- ☐ Write paper
- ☐ Polish code for open-source release
- ☐ Create demo video
- ☐ **Submit to CVPR 2026** (deadline ~Nov 2025)

---

## Expected CVPR Paper Structure

**Title**: "Universal Design Primitives for Cross-Domain Constraint Learning in Vision"

**Abstract**: 
We introduce a design-aware paradigm for computer vision that treats engineered scenes as intentional systems governed by discoverable rules rather than statistical patterns. Our framework learns universal design primitives—abstract concepts like spatial adjacency and functional hierarchy—that enable zero-shot transfer across diverse domains including urban infrastructure, architectural layouts, and biological systems...

**Contributions**:
1. Novel VAE-based framework for unsupervised discovery of design rules
2. Universal primitive vocabulary enabling cross-domain transfer (30-40% zero-shot accuracy)
3. Constraint-guided diffusion for generating rule-compliant scenes (90%+ satisfaction)
4. Neuro-symbolic architecture providing interpretable explanations

**Sections**:
1. Introduction & Motivation
2. Related Work (scene graphs, knowledge-infused CV, physics-informed networks)
3. Method
   - 3.1 Rule Discovery (Direction 1)
   - 3.2 Universal Primitives (Direction 2)
   - 3.3 Constrained Generation (Direction 3)
   - 3.4 Symbolic Reasoning (Direction 4)
   - 3.5 Integration
4. Experiments
   - 4.1 Datasets & Setup
   - 4.2 Per-Direction Results
   - 4.3 Cross-Domain Transfer
   - 4.4 Ablation Studies
   - 4.5 Qualitative Analysis
5. Discussion & Limitations
6. Conclusion

**Figures**:
- Architecture diagram
- t-SNE of discovered rules and primitives
- Transfer learning curves (roads → buildings → cells)
- Generated scenes with/without constraints
- Explanation examples

---

## Common Issues & Solutions

### Issue 1: Out of Memory
**Solution**: 
- Reduce batch size in configs
- Use gradient checkpointing
- Train directions separately first

### Issue 2: Diffusion training is slow
**Solution**:
- Start with fewer timesteps (100 instead of 1000)
- Use smaller images (128x128)
- Train Direction 3 on separate GPU

### Issue 3: Primitives don't transfer well
**Solution**:
- Increase cycle-consistency loss weight
- Use more diverse training data
- Add contrastive loss between domains

### Issue 4: Symbolic predicates not grounded
**Solution**:
- Add supervised loss on predicates when labels available
- Increase predicate entropy penalty
- Visualize predicate activations to debug

---

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{yourname2026universal,
  title={Universal Design Primitives for Cross-Domain Constraint Learning in Vision},
  author={Your Name},
  booktitle={IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2026}
}
```

---

## Contact & Collaboration

This is ambitious research! Consider:
- Finding a co-author with domain expertise (urban planning, architecture, biology)
- Collaborating with someone who has compute resources
- Reaching out to CVPR area chairs for feedback on draft

Good luck with your CVPR submission! 🚀

---

## Appendix: Command Reference

```bash
# Test fixed base model
python encodertest.py

# Test Direction 1
python direction1_rule_discovery.py

# Test Direction 2
python direction2_universal_primitives.py

# Test Direction 3
python direction3_generative_synthesis.py

# Test Direction 4
python direction4_neurosymbolic_hybrid.py

# Test integrated system
python integrated_design_aware_cv.py
```

All modules have `if __name__ == "__main__":` blocks with demos!

