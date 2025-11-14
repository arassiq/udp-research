# UDP Research: Universal Design Primitives for Cross-Domain Reasoning

This repository contains the implementation of a multimodal reasoning pipeline that transforms image tokens into a BEV-space relational graph, enabling cross-domain rule transfer across roads, buildings, and cells.

## Overview

The project implements two main directions:

### Direction 1: BEV-Space Relational Graph Learning
- Transforms image tokens into a sparse K-node graph with node and edge features
- Uses detection-based backbones (YOLOv8, Grounding DINO) for node generation
- Learns spatial relationships (distance, direction, parallelism, containment)
- Includes scene classification, node-level rule prediction, and BEV mask generation

### Direction 2: Cross-Domain Rule Transfer
- Abstracts rules into universal primitives across domains
- Implements domain adapters for road, building, and cell domains
- Uses primitive aggregation and attention mechanisms
- Enables cross-domain transfer learning with cycle consistency

## Project Structure

- `direction1.py` - Main implementation for BEV-space relational graph learning
- `direction2.py` - Cross-domain rule transfer implementation
- `direction2_eval.py` - Comprehensive evaluation framework
- `direction2_comprehensive_eval.py` - Full evaluation suite
- `direction2run.py` - Inference script for trained models
- `requirements.txt` - Python dependencies

## Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Training Direction 1
```python
from direction1 import run_training, TrainingConfig

config = TrainingConfig(
    epochs=15,
    batch_size=8,
    # ... other config options
)
model, history = run_training(config)
```

### Training Direction 2
```python
from direction2 import run_training, TrainingConfig

config = TrainingConfig(
    epochs=25,
    lambda_cycle=1.5,
    lambda_prim=0.5,
    # ... other config options
)
model, history = run_training(config)
```

### Evaluation
```python
from direction2_comprehensive_eval import run_full_evaluation_suite

run_full_evaluation_suite(
    checkpoint_path="weights/direction2_checkpoint_epoch_010.pt",
    output_dir="./evaluation_results"
)
```

## Features

- **Gradient norm collapse detection** - Monitors and logs gradient health
- **Comprehensive metrics** - mAP, precision, recall, F1 scores
- **Checkpointing** - Automatic saving and resume functionality
- **Visualization** - Loss plots, primitive evolution, retrieval metrics
- **Early stopping** - Configurable patience and metric monitoring
- **Mixed precision training** - Automatic mixed precision support

## Documentation

- `RESEARCH_ROADMAP.md` - Detailed architecture and roadmap
- `BACKBONE_ARCHITECTURE.md` - Backbone architecture details
- `EVALUATION_GUIDE.md` - Evaluation framework usage
- `TRAINING_IMPROVEMENTS_SUMMARY.md` - Training optimizations

## License

[Add your license here]

## Authors

Aaron Rassiq

