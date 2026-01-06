# save as: src/preprocessing/data_loader.py

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os
from pathlib import Path
from typing import Tuple, List, Optional
import numpy as np

class ForgeryDataset(Dataset):
    """Dataset for forgery detection."""
    
    def __init__(
        self,
        data_dir: str,
        transform: Optional[transforms.Compose] = None,
        image_size: int = 224
    ):
        self.data_dir = Path(data_dir)
        self.image_size = image_size
        
        # Default transform
        if transform is None:
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])
        else:
            self.transform = transform
        
        # Load file paths and labels
        self.samples = self._load_samples()
        
    def _load_samples(self) -> List[Tuple[str, int]]:
        """Load sample paths and labels."""
        samples = []
        
        # Look for 'real' and 'forged' subdirectories
        real_dir = self.data_dir / "real"
        forged_dir = self.data_dir / "forged"
        
        if real_dir.exists():
            for img_path in real_dir.glob("*"):
                if img_path.suffix.lower() in ['.png', '.jpg', '.jpeg']:
                    samples.append((str(img_path), 0))  # 0 = real
        
        if forged_dir.exists():
            for img_path in forged_dir.glob("*"):
                if img_path.suffix.lower() in ['.png', '.jpg', '.jpeg']:
                    samples.append((str(img_path), 1))  # 1 = forged
        
        return samples
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        
        # Load image
        image = Image.open(img_path).convert('RGB')
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        return image, label
    
    def get_class_distribution(self) -> dict:
        """Get distribution of classes."""
        labels = [label for _, label in self.samples]
        return {
            'real': labels.count(0),
            'forged': labels.count(1),
            'total': len(labels)
        }


def create_data_loader(
    data_dir: str,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 4,
    image_size: int = 224
) -> DataLoader:
    """Create a DataLoader for forgery detection."""
    
    dataset = ForgeryDataset(
        data_dir=data_dir,
        image_size=image_size
    )
    
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=False  # CPU only, no pinned memory needed
    )
    
    return loader


if __name__ == "__main__":
    # Test data loading
    from src.utils.create_sample_data import create_sample_images
    
    # Create sample data if it doesn't exist
    if not os.path.exists("data/sample/real"):
        create_sample_images()
    
    # Test dataset
    dataset = ForgeryDataset("data/sample")
    print(f"Dataset size: {len(dataset)}")
    print(f"Class distribution: {dataset.get_class_distribution()}")
    
    # Test single sample
    img, label = dataset[0]
    print(f"Image shape: {img.shape}")
    print(f"Label: {label} ({'real' if label == 0 else 'forged'})")
    
    # Test data loader
    loader = create_data_loader("data/sample", batch_size=4, num_workers=0)
    batch_img, batch_labels = next(iter(loader))
    print(f"Batch image shape: {batch_img.shape}")
    print(f"Batch labels: {batch_labels}")