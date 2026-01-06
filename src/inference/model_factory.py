# save as: src/inference/model_factory.py

import torch
import torch.nn as nn
from torchvision import models
from typing import Tuple, Optional
import time

class ForgeryDetectionModel(nn.Module):
    """
    Wrapper for forgery detection models.
    Supports MobileNetV3 and EfficientNet variants.
    """
    
    def __init__(
        self,
        architecture: str = "mobilenetv3_small",
        num_classes: int = 2,
        pretrained: bool = True
    ):
        super().__init__()
        self.architecture = architecture
        self.num_classes = num_classes
        
        # Build backbone
        self.backbone, self.feature_dim = self._build_backbone(
            architecture, pretrained
        )
        
        # Build classifier head
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(self.feature_dim, num_classes)
        )
        
        # Model info
        self.input_size = 224
        
    def _build_backbone(
        self, 
        architecture: str, 
        pretrained: bool
    ) -> Tuple[nn.Module, int]:
        """Build the backbone network."""
        
        weights = "IMAGENET1K_V1" if pretrained else None
        
        if architecture == "mobilenetv3_small":
            model = models.mobilenet_v3_small(weights=weights)
            feature_dim = model.classifier[0].in_features
            # Remove original classifier
            model.classifier = nn.Identity()
            return model, feature_dim
            
        elif architecture == "mobilenetv3_large":
            model = models.mobilenet_v3_large(weights=weights)
            feature_dim = model.classifier[0].in_features
            model.classifier = nn.Identity()
            return model, feature_dim
            
        elif architecture == "efficientnet_lite0":
            # EfficientNet-B0 is similar to Lite0
            model = models.efficientnet_b0(weights=weights)
            feature_dim = model.classifier[1].in_features
            model.classifier = nn.Identity()
            return model, feature_dim
            
        elif architecture == "efficientnet_b0":
            model = models.efficientnet_b0(weights=weights)
            feature_dim = model.classifier[1].in_features
            model.classifier = nn.Identity()
            return model, feature_dim
            
        else:
            raise ValueError(f"Unknown architecture: {architecture}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        features = self.backbone(x)
        # Handle different output shapes
        if features.dim() > 2:
            features = features.mean(dim=[2, 3])  # Global average pooling
        logits = self.classifier(features)
        return logits
    
    def get_model_info(self) -> dict:
        """Get model information."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(
            p.numel() for p in self.parameters() if p.requires_grad
        )
        
        return {
            "architecture": self.architecture,
            "num_classes": self.num_classes,
            "input_size": self.input_size,
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "model_size_mb": total_params * 4 / (1024 ** 2),  # FP32
            "feature_dim": self.feature_dim
        }


def create_model(
    architecture: str = "mobilenetv3_small",
    num_classes: int = 2,
    pretrained: bool = True
) -> ForgeryDetectionModel:
    """Factory function to create models."""
    
    model = ForgeryDetectionModel(
        architecture=architecture,
        num_classes=num_classes,
        pretrained=pretrained
    )
    
    # Set to evaluation mode by default
    model.eval()
    
    return model


def list_available_models() -> list:
    """List all available model architectures."""
    return [
        "mobilenetv3_small",
        "mobilenetv3_large",
        "efficientnet_lite0",
        "efficientnet_b0"
    ]


if __name__ == "__main__":
    print("Testing Model Factory...")
    print("=" * 50)
    
    for arch in list_available_models():
        print(f"\nTesting: {arch}")
        try:
            model = create_model(architecture=arch)
            info = model.get_model_info()
            
            print(f"  Parameters: {info['total_parameters']:,}")
            print(f"  Size (FP32): {info['model_size_mb']:.2f} MB")
            
            # Test forward pass
            dummy_input = torch.randn(1, 3, 224, 224)
            with torch.no_grad():
                output = model(dummy_input)
            print(f"  Output shape: {output.shape}")
            print(f"  ✓ Model works correctly")
            
        except Exception as e:
            print(f"  ✗ Error: {e}")