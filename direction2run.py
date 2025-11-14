"""
Direction 2 Inference Script
Load trained Direction 2 weights and run inference on images.
"""

import sys
import importlib.util
from pathlib import Path
from typing import Optional, Union, List, Dict, Tuple
from dataclasses import dataclass

import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from torchvision import transforms

# Import direction2 module
def load_direction2_module(module_path: Optional[Union[str, Path]] = None):
    """Load direction2.py as a module."""
    candidates = []
    if module_path is not None:
        candidates.append(Path(module_path))
    else:
        try:
            candidates.append(Path(__file__).resolve().parent / "direction2.py")
        except NameError:
            pass
        candidates.append(Path.cwd() / "direction2.py")
    
    for candidate in candidates:
        candidate = candidate.expanduser().resolve()
        if candidate.exists():
            spec = importlib.util.spec_from_file_location("direction2_module", candidate)
            if spec is None or spec.loader is None:
                continue
            module = importlib.util.module_from_spec(spec)
            sys.modules["direction2_module"] = module
            spec.loader.exec_module(module)
            return module
    raise ModuleNotFoundError(f"direction2.py not found. Checked: {', '.join(str(p) for p in candidates)}")

# Load direction2 module
direction2 = load_direction2_module()

# Extract necessary classes and constants
CrossDomainTransferModel = direction2.CrossDomainTransferModel
DomainAdapterConfig = direction2.DomainAdapterConfig
RoadTokenEncoder = direction2.RoadTokenEncoder
BuildingTokenEncoder = direction2.BuildingTokenEncoder
CellTokenEncoder = direction2.CellTokenEncoder
Direction1RoadEncoder = direction2.Direction1RoadEncoder
PRIMITIVE_LIST = direction2.PRIMITIVE_LIST
PRIMITIVE_LABEL = direction2.PRIMITIVE_LABEL
device = direction2.device
load_direction2_checkpoint = direction2.load_direction2_checkpoint

# ------------------------------------------------------------------
# Inference wrapper
# ------------------------------------------------------------------

@dataclass
class InferenceConfig:
    """Configuration for Direction 2 inference."""
    checkpoint_path: str
    direction1_checkpoint: Optional[str] = None
    direction1_module_path: Optional[Path] = None
    device: torch.device = device
    use_direction1_encoder: bool = True  # Use Direction1 encoder for road domain


class Direction2Inference:
    """Wrapper for running Direction 2 inference on images."""
    
    def __init__(self, config: InferenceConfig):
        self.config = config
        self.device = config.device
        
        # Load checkpoint
        checkpoint = torch.load(config.checkpoint_path, map_location="cpu")
        checkpoint_config = checkpoint.get("config", {})
        
        # Initialize domain encoders
        if config.use_direction1_encoder and config.direction1_checkpoint:
            print(f"Loading Direction 1 encoder from {config.direction1_checkpoint}")
            self.road_encoder = Direction1RoadEncoder(
                checkpoint_path=config.direction1_checkpoint,
                module_path=config.direction1_module_path,
                device=self.device,
            )
            # Get feature dimension from a sample
            sample_img = torch.randn(1, 3, 256, 256).to(self.device)
            sample_h = torch.eye(3, dtype=torch.float32, device=self.device).unsqueeze(0)
            sample_feats, sample_mask = self.road_encoder(sample_img, sample_h)
            d_road = sample_feats.size(-1)
        else:
            self.road_encoder = RoadTokenEncoder().to(self.device)
            # Get feature dimension
            sample_img = torch.randn(1, 3, 256, 256).to(self.device)
            sample_feats, sample_mask = self.road_encoder(sample_img)
            d_road = sample_feats.size(-1)
        
        self.building_encoder = BuildingTokenEncoder().to(self.device)
        self.cell_encoder = CellTokenEncoder().to(self.device)
        
        # Get feature dimensions
        sample_build = [Image.fromarray((np.random.rand(512, 512, 3) * 255).astype(np.uint8))]
        sample_build_feats, _ = self.building_encoder(sample_build)
        d_build = sample_build_feats.size(-1)
        
        sample_cell = [Image.fromarray((np.random.rand(256, 256, 3) * 255).astype(np.uint8))]
        sample_cell_feats, _ = self.cell_encoder(sample_cell)
        d_cell = sample_cell_feats.size(-1)
        
        # Initialize model with domain configs
        domain_configs = {
            "road": DomainAdapterConfig(d_in=d_road, name="road"),
            "building": DomainAdapterConfig(d_in=d_build, name="building"),
            "cell": DomainAdapterConfig(d_in=d_cell, name="cell"),
        }
        
        self.model = CrossDomainTransferModel(domain_configs).to(self.device)
        
        # Load model weights
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        
        print(f"✓ Loaded Direction 2 checkpoint from {config.checkpoint_path}")
        print(f"  Model has {sum(p.numel() for p in self.model.parameters()):,} parameters")
        
        # Store checkpoint info
        self.epoch = checkpoint.get("epoch", 0)
        self.history = checkpoint.get("history", [])
        
    def encode_road_image(self, img: Union[torch.Tensor, Image.Image, np.ndarray]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode a road image to tokens."""
        if isinstance(img, Image.Image):
            transform = transforms.Compose([
                transforms.Resize((256, 256)),
                transforms.ToTensor(),
            ])
            img_tensor = transform(img).unsqueeze(0).to(self.device)
        elif isinstance(img, np.ndarray):
            if img.max() > 1.0:
                img = img.astype(np.float32) / 255.0
            if img.ndim == 3 and img.shape[2] == 3:
                img = img.transpose(2, 0, 1)
            img_tensor = torch.from_numpy(img).float().unsqueeze(0).to(self.device)
        else:
            img_tensor = img.to(self.device) if img.device != self.device else img
            if img_tensor.dim() == 3:
                img_tensor = img_tensor.unsqueeze(0)
        
        # Resize if needed
        if img_tensor.shape[-1] != 256 or img_tensor.shape[-2] != 256:
            img_tensor = torch.nn.functional.interpolate(
                img_tensor, size=(256, 256), mode="bilinear", align_corners=False
            )
        
        H = torch.eye(3, dtype=torch.float32, device=self.device).unsqueeze(0)
        
        if isinstance(self.road_encoder, Direction1RoadEncoder):
            feats, mask = self.road_encoder(img_tensor, H)
        else:
            feats, mask = self.road_encoder(img_tensor)
        
        return feats, mask
    
    def encode_building_image(self, img: Union[Image.Image, np.ndarray, str, Path]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode a building image to tokens."""
        if isinstance(img, (str, Path)):
            img = Image.open(img).convert("RGB")
        elif isinstance(img, np.ndarray):
            if img.max() > 1.0:
                img = (img.astype(np.uint8))
            img = Image.fromarray(img)
        elif not isinstance(img, Image.Image):
            raise TypeError(f"Unsupported image type: {type(img)}")
        
        feats, mask = self.building_encoder([img])
        return feats, mask
    
    def encode_cell_image(self, img: Union[Image.Image, np.ndarray, str, Path]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode a cell image to tokens."""
        if isinstance(img, (str, Path)):
            img = Image.open(img).convert("RGB")
        elif isinstance(img, np.ndarray):
            if img.max() > 1.0:
                img = (img.astype(np.uint8))
            img = Image.fromarray(img)
        elif not isinstance(img, Image.Image):
            raise TypeError(f"Unsupported image type: {type(img)}")
        
        feats, mask = self.cell_encoder([img])
        return feats, mask
    
    @torch.no_grad()
    def predict(
        self,
        img: Union[torch.Tensor, Image.Image, np.ndarray, str, Path],
        domain: str = "road",
        return_probs: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        Run inference on an image.
        
        Args:
            img: Input image (tensor, PIL Image, numpy array, or file path)
            domain: Domain name ("road", "building", or "cell")
            return_probs: If True, return probability distributions
        
        Returns:
            Dictionary with:
                - primitive_tokens: [1, num_primitives, d_primitive]
                - primitive_logits: [1, num_primitives]
                - primitive_probs: [1, num_primitives] (if return_probs=True)
        """
        # Encode image
        if domain == "road":
            feats, mask = self.encode_road_image(img)
        elif domain == "building":
            feats, mask = self.encode_building_image(img)
        elif domain == "cell":
            feats, mask = self.encode_cell_image(img)
        else:
            raise ValueError(f"Unknown domain: {domain}. Must be 'road', 'building', or 'cell'")
        
        # Run model
        outputs = self.model.forward_domain(domain, feats, mask=mask)
        
        # Convert logits to probabilities if requested
        if return_probs:
            probs = torch.softmax(outputs["primitive_logits"], dim=-1)
            outputs["primitive_probs"] = probs
        
        return outputs
    
    @torch.no_grad()
    def transfer(
        self,
        img: Union[torch.Tensor, Image.Image, np.ndarray, str, Path],
        source_domain: str,
        target_domain: str,
    ) -> Dict[str, torch.Tensor]:
        """
        Transfer an image from source domain to target domain.
        
        Args:
            img: Input image
            source_domain: Source domain ("road", "building", or "cell")
            target_domain: Target domain ("road", "building", or "cell")
        
        Returns:
            Dictionary with transfer results
        """
        # Encode image
        if source_domain == "road":
            feats, mask = self.encode_road_image(img)
        elif source_domain == "building":
            feats, mask = self.encode_building_image(img)
        elif source_domain == "cell":
            feats, mask = self.encode_cell_image(img)
        else:
            raise ValueError(f"Unknown source domain: {source_domain}")
        
        # Transfer
        transfer_outputs = self.model.transfer(source_domain, target_domain, feats, mask=mask)
        
        return transfer_outputs
    
    def print_primitive_predictions(
        self,
        outputs: Dict[str, torch.Tensor],
        top_k: int = 3,
    ) -> None:
        """Print primitive predictions in a readable format."""
        if "primitive_probs" in outputs:
            probs = outputs["primitive_probs"][0].cpu().numpy()  # [num_primitives]
        elif "primitive_logits" in outputs:
            logits = outputs["primitive_logits"][0].cpu().numpy()
            probs = torch.softmax(torch.from_numpy(logits), dim=0).numpy()
        else:
            print("No primitive predictions found in outputs")
            return
        
        # Get top-k primitives
        top_indices = np.argsort(probs)[::-1][:top_k]
        
        print(f"\n{'='*60}")
        print("Primitive Predictions:")
        print(f"{'='*60}")
        for i, idx in enumerate(top_indices):
            primitive_name = PRIMITIVE_LIST[idx].value
            primitive_label = PRIMITIVE_LABEL.get(primitive_name, primitive_name)
            prob = probs[idx]
            print(f"  {i+1}. {primitive_label:30s} : {prob:.4f} ({prob*100:.2f}%)")
        
        # Print all primitives
        print(f"\nAll Primitives:")
        for i, prob in enumerate(probs):
            primitive_name = PRIMITIVE_LIST[i].value
            primitive_label = PRIMITIVE_LABEL.get(primitive_name, primitive_name)
            print(f"  {primitive_label:30s} : {prob:.4f} ({prob*100:.2f}%)")
        print(f"{'='*60}\n")


# ------------------------------------------------------------------
# Example usage
# ------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run Direction 2 inference on images")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to Direction 2 checkpoint file"
    )
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to input image"
    )
    parser.add_argument(
        "--domain",
        type=str,
        choices=["road", "building", "cell"],
        default="road",
        help="Domain of the input image"
    )
    parser.add_argument(
        "--direction1-checkpoint",
        type=str,
        default=None,
        help="Path to Direction 1 checkpoint (if using Direction1 encoder for road)"
    )
    parser.add_argument(
        "--direction1-module",
        type=str,
        default=None,
        help="Path to direction1.py module"
    )
    parser.add_argument(
        "--transfer-to",
        type=str,
        choices=["road", "building", "cell"],
        default=None,
        help="Optional: Transfer to another domain"
    )
    
    args = parser.parse_args()
    
    # Create inference config
    config = InferenceConfig(
        checkpoint_path=args.checkpoint,
        direction1_checkpoint=args.direction1_checkpoint,
        direction1_module_path=Path(args.direction1_module) if args.direction1_module else None,
        use_direction1_encoder=(args.direction1_checkpoint is not None),
    )
    
    # Initialize inference
    inference = Direction2Inference(config)
    
    # Load image
    img_path = Path(args.image)
    if not img_path.exists():
        raise FileNotFoundError(f"Image not found: {img_path}")
    
    print(f"\nProcessing image: {img_path}")
    print(f"Domain: {args.domain}")
    
    # Run prediction
    outputs = inference.predict(img_path, domain=args.domain)
    
    # Print predictions
    inference.print_primitive_predictions(outputs)
    
    # Cross-domain transfer if requested
    if args.transfer_to and args.transfer_to != args.domain:
        print(f"\nTransferring {args.domain} → {args.transfer_to}...")
        transfer_outputs = inference.transfer(img_path, args.domain, args.transfer_to)
        print("✓ Transfer completed")
        print(f"  Source primitive tokens: {transfer_outputs['source']['primitive_tokens'].shape}")
        print(f"  Target reconstruction: {transfer_outputs['target_reconstruction'].shape}")
    
    print("\n✓ Inference complete!")


# ------------------------------------------------------------------
# Simple notebook-friendly interface
# ------------------------------------------------------------------

def quick_inference(
    checkpoint_path: str,
    image_path: str,
    domain: str = "road",
    direction1_checkpoint: Optional[str] = None,
    direction1_module_path: Optional[str] = None,
    show_top_k: int = 3,
) -> Dict[str, torch.Tensor]:
    """
    Quick inference function for notebooks.
    
    Args:
        checkpoint_path: Path to Direction 2 checkpoint
        image_path: Path to input image
        domain: Domain of the image ("road", "building", or "cell")
        direction1_checkpoint: Optional path to Direction 1 checkpoint
        direction1_module_path: Optional path to direction1.py module
        show_top_k: Number of top primitives to display
    
    Returns:
        Dictionary with model outputs
    """
    config = InferenceConfig(
        checkpoint_path=checkpoint_path,
        direction1_checkpoint=direction1_checkpoint,
        direction1_module_path=Path(direction1_module_path) if direction1_module_path else None,
        use_direction1_encoder=(direction1_checkpoint is not None),
    )
    
    inference = Direction2Inference(config)
    outputs = inference.predict(image_path, domain=domain)
    inference.print_primitive_predictions(outputs, top_k=show_top_k)
    
    return outputs


def quick_transfer(
    checkpoint_path: str,
    image_path: str,
    source_domain: str,
    target_domain: str,
    direction1_checkpoint: Optional[str] = None,
    direction1_module_path: Optional[str] = None,
) -> Dict[str, torch.Tensor]:
    """
    Quick cross-domain transfer function for notebooks.
    
    Args:
        checkpoint_path: Path to Direction 2 checkpoint
        image_path: Path to input image
        source_domain: Source domain ("road", "building", or "cell")
        target_domain: Target domain ("road", "building", or "cell")
        direction1_checkpoint: Optional path to Direction 1 checkpoint
        direction1_module_path: Optional path to direction1.py module
    
    Returns:
        Dictionary with transfer results
    """
    config = InferenceConfig(
        checkpoint_path=checkpoint_path,
        direction1_checkpoint=direction1_checkpoint,
        direction1_module_path=Path(direction1_module_path) if direction1_module_path else None,
        use_direction1_encoder=(direction1_checkpoint is not None),
    )
    
    inference = Direction2Inference(config)
    transfer_outputs = inference.transfer(image_path, source_domain, target_domain)
    
    print(f"\n✓ Transfer completed: {source_domain} → {target_domain}")
    print(f"  Source primitive tokens: {transfer_outputs['source']['primitive_tokens'].shape}")
    print(f"  Target reconstruction: {transfer_outputs['target_reconstruction'].shape}")
    
    return transfer_outputs


# ------------------------------------------------------------------
# Usage Examples
# ------------------------------------------------------------------
# 
# Example 1: Command-line usage
# ------------------------------
# python direction2run.py \
#     --checkpoint /path/to/direction2_checkpoint_epoch_010.pt \
#     --image /path/to/image.jpg \
#     --domain road \
#     --direction1-checkpoint /path/to/direction1_checkpoint.pt
# 
# 
# Example 2: Python/Notebook usage
# ---------------------------------
# from direction2run import quick_inference, quick_transfer
# 
# # Simple inference
# outputs = quick_inference(
#     checkpoint_path="/path/to/direction2_checkpoint_latest.pt",
#     image_path="/path/to/image.jpg",
#     domain="road",
#     direction1_checkpoint="/path/to/direction1_checkpoint.pt",
#     show_top_k=5,
# )
# 
# # Cross-domain transfer
# transfer_outputs = quick_transfer(
#     checkpoint_path="/path/to/direction2_checkpoint_latest.pt",
#     image_path="/path/to/road_image.jpg",
#     source_domain="road",
#     target_domain="building",
#     direction1_checkpoint="/path/to/direction1_checkpoint.pt",
# )
# 
# 
# Example 3: Advanced usage
# --------------------------
# from direction2run import Direction2Inference, InferenceConfig
# 
# config = InferenceConfig(
#     checkpoint_path="/path/to/direction2_checkpoint_latest.pt",
#     direction1_checkpoint="/path/to/direction1_checkpoint.pt",
#     use_direction1_encoder=True,
# )
# 
# inference = Direction2Inference(config)
# 
# # Predict on an image
# outputs = inference.predict("/path/to/image.jpg", domain="road")
# inference.print_primitive_predictions(outputs)
# 
# # Transfer to another domain
# transfer_outputs = inference.transfer(
#     "/path/to/image.jpg",
#     source_domain="road",
#     target_domain="building",
# )
# 
# # Access outputs
# primitive_probs = outputs["primitive_probs"]  # [1, 8]
# primitive_tokens = outputs["primitive_tokens"]  # [1, 8, 256]

