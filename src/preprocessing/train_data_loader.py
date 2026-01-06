# save as: src/preprocessing/train_data_loader.py

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from PIL import Image
import os
from pathlib import Path
from typing import Tuple, List, Optional, Dict
import numpy as np
import random

class ForgeryTrainingDataset(Dataset):
    """
    Enhanced dataset for forgery detection training.
    Includes augmentation and balanced sampling support.
    """
    
    def __init__(
        self,
        data_dir: str,
        transform: Optional[transforms.Compose] = None,
        image_size: int = 224,
        augment: bool = True,
        balance_classes: bool = True
    ):
        self.data_dir = Path(data_dir)
        self.image_size = image_size
        self.augment = augment
        
        # Load samples
        self.samples = self._load_samples()
        
        # Setup transforms
        if transform is not None:
            self.transform = transform
        elif augment:
            self.transform = self._get_train_transforms()
        else:
            self.transform = self._get_val_transforms()
        
        # Calculate class weights for balanced sampling
        if balance_classes:
            self.class_weights = self._calculate_class_weights()
        else:
            self.class_weights = None
    
    def _load_samples(self) -> List[Tuple[str, int]]:
        """Load all sample paths and labels."""
        samples = []
        
        real_dir = self.data_dir / "real"
        forged_dir = self.data_dir / "forged"
        
        # Load real images (label 0)
        if real_dir.exists():
            for img_path in sorted(real_dir.glob("*")):
                if img_path.suffix.lower() in ['.png', '.jpg', '.jpeg']:
                    samples.append((str(img_path), 0))
        
        # Load forged images (label 1)
        if forged_dir.exists():
            for img_path in sorted(forged_dir.glob("*")):
                if img_path.suffix.lower() in ['.png', '.jpg', '.jpeg']:
                    samples.append((str(img_path), 1))
        
        return samples
    
    def _get_train_transforms(self) -> transforms.Compose:
        """Get training augmentation transforms."""
        return transforms.Compose([
            transforms.Resize((self.image_size + 32, self.image_size + 32)),
            transforms.RandomCrop(self.image_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.1,
                hue=0.05
            ),
            transforms.RandomGrayscale(p=0.05),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            # Random erasing for regularization
            transforms.RandomErasing(p=0.1, scale=(0.02, 0.1))
        ])
    
    def _get_val_transforms(self) -> transforms.Compose:
        """Get validation/test transforms (no augmentation)."""
        return transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    
    def _calculate_class_weights(self) -> torch.Tensor:
        """Calculate weights for balanced sampling."""
        labels = [label for _, label in self.samples]
        class_counts = np.bincount(labels)
        
        # Inverse frequency weighting
        weights = 1.0 / class_counts
        sample_weights = [weights[label] for label in labels]
        
        return torch.tensor(sample_weights, dtype=torch.float)
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        
        # Load image
        image = Image.open(img_path).convert('RGB')
        
        # Apply transforms
        image = self.transform(image)
        
        return image, label
    
    def get_class_distribution(self) -> Dict[str, int]:
        """Get class distribution."""
        labels = [label for _, label in self.samples]
        return {
            'real': labels.count(0),
            'forged': labels.count(1),
            'total': len(labels)
        }
    
    def get_sampler(self) -> Optional[WeightedRandomSampler]:
        """Get weighted sampler for balanced training."""
        if self.class_weights is None:
            return None
        
        return WeightedRandomSampler(
            weights=self.class_weights,
            num_samples=len(self.samples),
            replacement=True
        )


def create_data_loaders(
    train_dir: str,
    val_dir: str,
    batch_size: int = 32,
    num_workers: int = 4,
    image_size: int = 224,
    balance_classes: bool = True
) -> Tuple[DataLoader, DataLoader]:
    """
    Create training and validation data loaders.
    
    Returns:
        Tuple of (train_loader, val_loader)
    """
    
    # Training dataset with augmentation
    train_dataset = ForgeryTrainingDataset(
        data_dir=train_dir,
        image_size=image_size,
        augment=True,
        balance_classes=balance_classes
    )
    
    # Validation dataset without augmentation
    val_dataset = ForgeryTrainingDataset(
        data_dir=val_dir,
        image_size=image_size,
        augment=False,
        balance_classes=False
    )
    
    # Get sampler for balanced training
    train_sampler = train_dataset.get_sampler() if balance_classes else None
    
    # Create loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False
    )
    
    return train_loader, val_loader


if __name__ == "__main__":
    # Test data loading
    print("Testing training data loader...")
    
    # Create dataset first if needed
    from src.data.dataset_downloader import create_dataset
    
    data_path = Path("data/forgery_dataset")
    if not data_path.exists():
        print("Creating dataset...")
        create_dataset()
    
    train_loader, val_loader = create_data_loaders(
        train_dir="data/forgery_dataset/train",
        val_dir="data/forgery_dataset/val",
        batch_size=16,
        num_workers=0  # Use 0 for testing
    )
    
    print(f"\nTrain batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    
    # Test a batch
    batch_img, batch_labels = next(iter(train_loader))
    print(f"\nBatch image shape: {batch_img.shape}")
    print(f"Batch labels: {batch_labels.tolist()}")
    print(f"Label distribution in batch: real={sum(batch_labels==0).item()}, forged={sum(batch_labels==1).item()}")