# Backbone Architecture Overview

## Direction 1: Road Domain Model

**Purpose**: Learn spatial rules (adjacency, flow) from road/lane images.

### Available Backbones

Direction 1 supports multiple backbone options:

1. **Grounding DINO** (Default) ✅
   - Model: `IDEA-Research/grounding-dino-base`
   - Use case: Text-prompted object detection for lane markings
   - Prompts: `["road lane", "lane marking", "white lane marking", "linear asset"]`
   - Output: Detection boxes → Nodes (with `nodes_per_detection` samples per box)
   - Advantages: 
     - Semantic understanding via text prompts
     - Detects linear assets (lanes) explicitly
     - Can be fine-tuned with prompts

2. **YOLOv8** (Alternative)
   - Model: Custom trained YOLOv8 instance segmentation model
   - Use case: Direct lane segmentation
   - Output: Instance masks → Nodes (sampled along detections)
   - Advantages:
     - Trained specifically for lanes
     - Fast inference
     - Instance-level segmentation

3. **ViT (Vision Transformer)** (Fallback)
   - Model: `timm` Vision Transformer (e.g., `vit_base_patch16_224`)
   - Use case: Patch-based feature extraction
   - Output: Patch tokens → Aggregated to nodes via learned queries
   - Advantages:
     - Generic, works on any image
     - No domain-specific training needed

### Current Configuration

In `direction2.py`, Direction 1 is configured to use **Grounding DINO**:

```python
Direction1RoadEncoder(
    backbone_type="grounding",
    backbone_kwargs={
        "model_id": "IDEA-Research/grounding-dino-base",
        "prompts": ["road lane", "lane marking"],
        "nodes_per_detection": 3,
        "max_detections": 96,
    },
)
```

---

## Direction 2: Cross-Domain Transfer Model

**Purpose**: Transfer universal design primitives across domains (road, building, cell).

### Domain-Specific Encoders

Direction 2 uses **different encoders for each domain**:

#### 1. Road Domain Encoder

**Option A: Direction1RoadEncoder** (Recommended) ✅
- Wraps the full Direction 1 model
- Uses Direction 1's backbone (Grounding DINO, YOLO, or ViT)
- Extracts node embeddings from Direction 1's UDPTransformer
- **Backbone**: Same as Direction 1 (currently Grounding DINO)
- Output: Node embeddings `[B, K, d_model]` from Direction 1's `UDPTransformer`

**Option B: RoadTokenEncoder** (Fallback)
- Simple CNN encoder (no Direction 1)
- `Conv2d(3, 128) → Conv2d(128, 256)`
- Output: Patch tokens `[B, P, 256]`
- **Backbone**: Custom CNN (not pretrained)

#### 2. Building Domain Encoder

**BuildingTokenEncoder** (SegFormer)
- Model: `nvidia/segformer-b2-finetuned-ade-512-512`
- **Backbone**: SegFormer (transformer-based segmentation model)
- Pretrained on: ADE20K dataset
- Output: Hidden states from SegFormer → Token embeddings `[B, N, hidden]`
- **Backbone**: SegFormer (pretrained on ADE20K)

#### 3. Cell Domain Encoder

**CellTokenEncoder** (ConvNeXt)
- Model: `convnext_small.in12k` (from `timm`)
- **Backbone**: ConvNeXt (convolutional neural network)
- Pretrained on: ImageNet-12k
- Output: Feature maps → Token embeddings `[B, P, C]`
- **Backbone**: ConvNeXt (pretrained on ImageNet-12k)

---

## Architecture Flow

```
┌─────────────────────────────────────────────────────────────┐
│                     Direction 1                              │
├─────────────────────────────────────────────────────────────┤
│  Input Image (Road)                                          │
│       ↓                                                      │
│  ┌──────────────────┐                                        │
│  │ Grounding DINO   │  ← Backbone (Detection)               │
│  │ (or YOLO/ViT)    │                                        │
│  └──────────────────┘                                        │
│       ↓                                                      │
│  Detections → Nodes → RelationalHead → UDPTransformer       │
│       ↓                                                      │
│  Node Embeddings [B, K, 256]                                │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│                     Direction 2                              │
├─────────────────────────────────────────────────────────────┤
│  ┌──────────────────┐  ┌──────────────────┐  ┌─────────────┐│
│  │ Road Domain      │  │ Building Domain  │  │ Cell Domain ││
│  │                  │  │                  │  │             ││
│  │ Direction1Road   │  │ BuildingToken    │  │ CellToken   ││
│  │ Encoder          │  │ Encoder          │  │ Encoder     ││
│  │                  │  │                  │  │             ││
│  │ Backbone:        │  │ Backbone:        │  │ Backbone:   ││
│  │ Grounding DINO   │  │ SegFormer        │  │ ConvNeXt    ││
│  │ (via Direction1) │  │ (ADE20K)         │  │ (ImageNet)  ││
│  └──────────────────┘  └──────────────────┘  └─────────────┘│
│       ↓                        ↓                   ↓        │
│  Domain Adapters → Primitive Aggregator → Universal Primitives│
│       ↓                        ↓                   ↓        │
│  Cross-Domain Transfer (road ↔ building ↔ cell)             │
└─────────────────────────────────────────────────────────────┘
```

---

## Summary

### Direction 1
- **Primary Backbone**: **Grounding DINO** (text-prompted detection)
- **Alternative Backbones**: YOLOv8 (lane segmentation), ViT (patch-based)
- **Purpose**: Extract nodes from road images for rule learning

### Direction 2
- **Road Domain**: 
  - **Primary**: Direction1RoadEncoder (uses Direction 1's Grounding DINO backbone)
  - **Fallback**: RoadTokenEncoder (simple CNN)
- **Building Domain**: **SegFormer** (pretrained on ADE20K)
- **Cell Domain**: **ConvNeXt** (pretrained on ImageNet-12k)
- **Purpose**: Transfer universal primitives across domains

---

## Key Points

1. **Grounding DINO is the backbone for Direction 1** (road domain)
2. **Direction 2 uses different backbones per domain**:
   - Road: Grounding DINO (via Direction 1) or simple CNN
   - Building: SegFormer
   - Cell: ConvNeXt
3. **Each domain encoder is pretrained** on domain-specific datasets
4. **Direction 2's road encoder can optionally use Direction 1's full model** (recommended), which includes the Grounding DINO backbone

---

## Configuration

To change the backbone in Direction 1, modify `direction1.py`:

```python
model = UDPModel(
    backbone_type="grounding",  # or "yolo", "vit"
    backbone_kwargs={
        "model_id": "IDEA-Research/grounding-dino-base",
        "prompts": ["road lane", "lane marking"],
        ...
    },
)
```

To change Direction 2's road encoder, modify `direction2.py`:

```python
# Use Direction 1 encoder (recommended)
road_encoder = Direction1RoadEncoder(
    checkpoint_path="/path/to/direction1_checkpoint.pt",
    ...
)

# OR use simple CNN encoder
road_encoder = RoadTokenEncoder()
```

