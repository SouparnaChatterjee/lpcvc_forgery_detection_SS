# save as: src/training/trainer.py

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Dict, Optional, Tuple, List
import time
import os
from pathlib import Path
from dataclasses import dataclass, field
import json
from tqdm import tqdm
import numpy as np

@dataclass
class TrainingMetrics:
    """Container for training metrics."""
    epoch: int
    train_loss: float
    train_accuracy: float
    val_loss: float
    val_accuracy: float
    learning_rate: float
    epoch_time: float
    
    def to_dict(self) -> dict:
        return self.__dict__


@dataclass
class TrainingHistory:
    """Training history tracker."""
    metrics: List[TrainingMetrics] = field(default_factory=list)
    best_val_accuracy: float = 0.0
    best_epoch: int = 0
    
    def add(self, metrics: TrainingMetrics):
        self.metrics.append(metrics)
        if metrics.val_accuracy > self.best_val_accuracy:
            self.best_val_accuracy = metrics.val_accuracy
            self.best_epoch = metrics.epoch
    
    def to_dict(self) -> dict:
        return {
            'metrics': [m.to_dict() for m in self.metrics],
            'best_val_accuracy': self.best_val_accuracy,
            'best_epoch': self.best_epoch
        }


class ForgeryDetectionTrainer:
    """
    CPU-optimized trainer for forgery detection.
    Designed for LPCVC efficiency requirements.
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        learning_rate: float = 0.001,
        weight_decay: float = 0.0001,
        num_threads: int = 4,
        checkpoint_dir: str = "models/checkpoints",
        log_dir: str = "results/logs"
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.checkpoint_dir = Path(checkpoint_dir)
        self.log_dir = Path(log_dir)
        
        # Create directories
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # CPU optimization
        torch.set_num_threads(num_threads)
        self.device = torch.device('cpu')
        self.model = self.model.to(self.device)
        
        # Loss function with class weights
        self.criterion = nn.CrossEntropyLoss()
        
        # Optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        # Training state
        self.current_epoch = 0
        self.history = TrainingHistory()
        self.best_val_accuracy = 0.0
    
    def train_epoch(self) -> Tuple[float, float]:
        """Train for one epoch."""
        self.model.train()
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(
            self.train_loader,
            desc=f"Epoch {self.current_epoch} [Train]",
            leave=False
        )
        
        for batch_idx, (images, labels) in enumerate(pbar):
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            # Track metrics
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
        
        avg_loss = total_loss / len(self.train_loader)
        accuracy = correct / total
        
        return avg_loss, accuracy
    
    @torch.no_grad()
    def validate(self) -> Tuple[float, float]:
        """Validate the model."""
        self.model.eval()
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(
            self.val_loader,
            desc=f"Epoch {self.current_epoch} [Val]",
            leave=False
        )
        
        for images, labels in pbar:
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        
        avg_loss = total_loss / len(self.val_loader)
        accuracy = correct / total
        
        return avg_loss, accuracy
    
    def train(
        self,
        num_epochs: int = 30,
        warmup_epochs: int = 3,
        early_stopping_patience: int = 7,
        save_best_only: bool = True
    ) -> TrainingHistory:
        """
        Complete training loop.
        
        Args:
            num_epochs: Total epochs to train
            warmup_epochs: Epochs for learning rate warmup
            early_stopping_patience: Epochs without improvement before stopping
            save_best_only: Only save best model
            
        Returns:
            Training history
        """
        print("\n" + "=" * 60)
        print("STARTING TRAINING")
        print("=" * 60)
        print(f"Model: {self.model.architecture}")
        print(f"Device: {self.device}")
        print(f"Epochs: {num_epochs}")
        print(f"Train batches: {len(self.train_loader)}")
        print(f"Val batches: {len(self.val_loader)}")
        print("=" * 60 + "\n")
        
        # Learning rate scheduler with warmup
        scheduler = self._create_scheduler(num_epochs, warmup_epochs)
        
        # Early stopping tracker
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(num_epochs):
            self.current_epoch = epoch + 1
            epoch_start = time.time()
            
            # Training phase
            train_loss, train_acc = self.train_epoch()
            
            # Validation phase
            val_loss, val_acc = self.validate()
            
            # Update scheduler
            if scheduler is not None:
                scheduler.step()
            
            epoch_time = time.time() - epoch_start
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Record metrics
            metrics = TrainingMetrics(
                epoch=self.current_epoch,
                train_loss=train_loss,
                train_accuracy=train_acc,
                val_loss=val_loss,
                val_accuracy=val_acc,
                learning_rate=current_lr,
                epoch_time=epoch_time
            )
            self.history.add(metrics)
            
            # Print epoch summary
            self._print_epoch_summary(metrics)
            
            # Save best model
            if val_acc > self.best_val_accuracy:
                self.best_val_accuracy = val_acc
                if save_best_only:
                    self._save_checkpoint("best_model.pth", is_best=True)
                patience_counter = 0
            else:
                patience_counter += 1
            
            # Save periodic checkpoint
            if not save_best_only and epoch % 5 == 0:
                self._save_checkpoint(f"checkpoint_epoch_{epoch+1}.pth")
            
            # Early stopping check
            if patience_counter >= early_stopping_patience:
                print(f"\n⚠ Early stopping triggered after {epoch+1} epochs")
                break
        
        # Save final model
        self._save_checkpoint("final_model.pth", is_final=True)
        
        # Save training history
        self._save_history()
        
        print("\n" + "=" * 60)
        print("TRAINING COMPLETE")
        print("=" * 60)
        print(f"Best validation accuracy: {self.best_val_accuracy:.4f}")
        print(f"Best epoch: {self.history.best_epoch}")
        print(f"Models saved to: {self.checkpoint_dir}")
        print("=" * 60)
        
        return self.history
    
    def _create_scheduler(
        self,
        num_epochs: int,
        warmup_epochs: int
    ) -> Optional[optim.lr_scheduler._LRScheduler]:
        """Create learning rate scheduler with warmup."""
        
        # Cosine annealing scheduler
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=num_epochs - warmup_epochs,
            eta_min=1e-6
        )
        
        # Wrap with warmup
        if warmup_epochs > 0:
            warmup_scheduler = optim.lr_scheduler.LinearLR(
                self.optimizer,
                start_factor=0.1,
                total_iters=warmup_epochs
            )
            scheduler = optim.lr_scheduler.SequentialLR(
                self.optimizer,
                schedulers=[warmup_scheduler, scheduler],
                milestones=[warmup_epochs]
            )
        
        return scheduler
    
    def _print_epoch_summary(self, metrics: TrainingMetrics):
        """Print epoch summary."""
        print(f"\nEpoch {metrics.epoch:3d} | "
              f"Train Loss: {metrics.train_loss:.4f} | "
              f"Train Acc: {metrics.train_accuracy*100:.2f}% | "
              f"Val Loss: {metrics.val_loss:.4f} | "
              f"Val Acc: {metrics.val_accuracy*100:.2f}% | "
              f"LR: {metrics.learning_rate:.6f} | "
              f"Time: {metrics.epoch_time:.1f}s")
        
        if metrics.val_accuracy == self.history.best_val_accuracy:
            print("        ↑ New best model!")
    
    def _save_checkpoint(
        self,
        filename: str,
        is_best: bool = False,
        is_final: bool = False
    ):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_accuracy': self.best_val_accuracy,
            'model_architecture': self.model.architecture,
            'model_config': {
                'num_classes': self.model.num_classes,
                'input_size': self.model.input_size
            }
        }
        
        path = self.checkpoint_dir / filename
        torch.save(checkpoint, path)
        
        if is_best:
            print(f"        💾 Saved best model to {path}")
    
    def _save_history(self):
        """Save training history to JSON."""
        history_path = self.log_dir / "training_history.json"
        with open(history_path, 'w') as f:
            json.dump(self.history.to_dict(), f, indent=2)
        print(f"\n📊 Training history saved to {history_path}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model from checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.best_val_accuracy = checkpoint['best_val_accuracy']
        print(f"Loaded checkpoint from epoch {self.current_epoch}")


def train_model(
    model: nn.Module,
    train_dir: str,
    val_dir: str,
    num_epochs: int = 30,
    batch_size: int = 32,
    learning_rate: float = 0.001,
    num_workers: int = 4,
    num_threads: int = 4
) -> Tuple[nn.Module, TrainingHistory]:
    """
    Convenience function to train a model.
    
    Returns:
        Tuple of (trained_model, training_history)
    """
    from src.preprocessing.train_data_loader import create_data_loaders
    
    # Create data loaders
    train_loader, val_loader = create_data_loaders(
        train_dir=train_dir,
        val_dir=val_dir,
        batch_size=batch_size,
        num_workers=num_workers
    )
    
    # Create trainer
    trainer = ForgeryDetectionTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        learning_rate=learning_rate,
        num_threads=num_threads
    )
    
    # Train
    history = trainer.train(num_epochs=num_epochs)
    
    return model, history