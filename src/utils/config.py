# save as: src/utils/config.py

import yaml
import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, Dict, Any

@dataclass
class ModelConfig:
    architecture: str = "mobilenetv3_small"
    num_classes: int = 2
    pretrained: bool = True
    input_size: int = 224

@dataclass
class DataConfig:
    train_dir: str = "data/train"
    val_dir: str = "data/val"
    test_dir: str = "data/test"
    batch_size: int = 32
    num_workers: int = 4

@dataclass
class InferenceConfig:
    device: str = "cpu"
    num_threads: int = 4
    warmup_runs: int = 10
    benchmark_runs: int = 100

@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    
    @classmethod
    def from_yaml(cls, yaml_path: str) -> 'Config':
        """Load configuration from YAML file."""
        with open(yaml_path, 'r') as f:
            data = yaml.safe_load(f)
        
        config = cls()
        
        if 'model' in data:
            config.model = ModelConfig(**data['model'])
        if 'data' in data:
            config.data = DataConfig(**data['data'])
        if 'inference' in data:
            config.inference = InferenceConfig(**data['inference'])
        
        return config
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return {
            'model': self.model.__dict__,
            'data': self.data.__dict__,
            'inference': self.inference.__dict__
        }

def load_config(config_path: str = "configs/config.yaml") -> Config:
    """Load configuration from file or return defaults."""
    if os.path.exists(config_path):
        return Config.from_yaml(config_path)
    else:
        print(f"Warning: {config_path} not found. Using defaults.")
        return Config()

if __name__ == "__main__":
    # Test configuration loading
    config = load_config()
    print("Configuration loaded successfully:")
    print(f"  Model: {config.model.architecture}")
    print(f"  Input size: {config.model.input_size}")
    print(f"  Device: {config.inference.device}")