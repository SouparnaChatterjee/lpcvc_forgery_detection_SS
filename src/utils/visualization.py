# save as: src/utils/visualization.py

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional
import json

def plot_training_history(
    history_path: str = "results/logs/training_history.json",
    save_path: str = "results/training_plots.png"
):
    """Plot training history curves."""
    
    # Load history
    with open(history_path, 'r') as f:
        history = json.load(f)
    
    metrics = history['metrics']
    epochs = [m['epoch'] for m in metrics]
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Plot 1: Loss
    ax1 = axes[0, 0]
    ax1.plot(epochs, [m['train_loss'] for m in metrics], 'b-', label='Train Loss')
    ax1.plot(epochs, [m['val_loss'] for m in metrics], 'r-', label='Val Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Accuracy
    ax2 = axes[0, 1]
    ax2.plot(epochs, [m['train_accuracy']*100 for m in metrics], 'b-', label='Train Acc')
    ax2.plot(epochs, [m['val_accuracy']*100 for m in metrics], 'r-', label='Val Acc')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Training and Validation Accuracy')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Learning Rate
    ax3 = axes[1, 0]
    ax3.plot(epochs, [m['learning_rate'] for m in metrics], 'g-')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Learning Rate')
    ax3.set_title('Learning Rate Schedule')
    ax3.set_yscale('log')
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Epoch Time
    ax4 = axes[1, 1]
    ax4.bar(epochs, [m['epoch_time'] for m in metrics], color='purple', alpha=0.7)
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('Time (seconds)')
    ax4.set_title('Epoch Training Time')
    ax4.grid(True, alpha=0.3)
    
    # Add best epoch marker
    best_epoch = history['best_epoch']
    best_acc = history['best_val_accuracy']
    axes[0, 1].axvline(x=best_epoch, color='g', linestyle='--', alpha=0.7)
    axes[0, 1].annotate(f'Best: {best_acc*100:.1f}%', 
                        xy=(best_epoch, best_acc*100),
                        xytext=(best_epoch+2, best_acc*100-5),
                        arrowprops=dict(arrowstyle='->', color='green'))
    
    plt.tight_layout()
    
    # Save
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"📈 Training plots saved to {save_path}")
    
    plt.show()


def plot_confusion_matrix(
    confusion_matrix: np.ndarray,
    class_names: List[str] = ['Real', 'Forged'],
    save_path: str = "results/confusion_matrix.png"
):
    """Plot confusion matrix."""
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Create heatmap
    im = ax.imshow(confusion_matrix, cmap='Blues')
    
    # Add colorbar
    cbar = ax.figure.colorbar(im, ax=ax)
    cbar.ax.set_ylabel('Count', rotation=-90, va='bottom')
    
    # Set ticks
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    
    # Labels
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title('Confusion Matrix')
    
    # Add text annotations
    thresh = confusion_matrix.max() / 2.
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            text = ax.text(j, i, confusion_matrix[i, j],
                          ha='center', va='center',
                          color='white' if confusion_matrix[i, j] > thresh else 'black',
                          fontsize=14)
    
    plt.tight_layout()
    
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"📊 Confusion matrix saved to {save_path}")
    
    plt.show()


def plot_model_comparison(
    results: Dict[str, Dict],
    save_path: str = "results/model_comparison.png"
):
    """Plot comparison of different models."""
    
    models = list(results.keys())
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    
    x = np.arange(len(models))
    width = 0.2
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    for i, metric in enumerate(metrics):
        values = [results[m][metric] * 100 for m in models]
        ax.bar(x + i*width, values, width, label=metric.capitalize())
    
    ax.set_xlabel('Model')
    ax.set_ylabel('Score (%)')
    ax.set_title('Model Comparison')
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(models, rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    ax.set_ylim(0, 110)
    
    plt.tight_layout()
    
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"📊 Model comparison saved to {save_path}")
    
    plt.show()


if __name__ == "__main__":
    # Test visualization with dummy data
    print("Testing visualization utilities...")
    
    # Create dummy history for testing
    dummy_history = {
        'metrics': [
            {
                'epoch': i+1,
                'train_loss': 0.7 - i*0.02,
                'train_accuracy': 0.5 + i*0.015,
                'val_loss': 0.75 - i*0.018,
                'val_accuracy': 0.48 + i*0.016,
                'learning_rate': 0.001 * (0.95 ** i),
                'epoch_time': 30 + np.random.randn() * 2
            }
            for i in range(20)
        ],
        'best_val_accuracy': 0.8,
        'best_epoch': 18
    }
    
    # Save dummy history
    Path("results/logs").mkdir(parents=True, exist_ok=True)
    with open("results/logs/training_history.json", 'w') as f:
        json.dump(dummy_history, f)
    
    # Test plotting
    plot_training_history()