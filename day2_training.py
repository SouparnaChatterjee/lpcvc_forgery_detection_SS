# save as: day2_training.py

#!/usr/bin/env python3
"""
LPCVC Day 2: Dataset Preparation and Baseline Training
=======================================================

This script:
1. Creates/downloads the forgery detection dataset
2. Trains the baseline MobileNetV3-Small model
3. Evaluates and saves the trained model
4. Generates training visualizations

Run: python day2_training.py
"""

import os
import sys
import json
import time
import argparse
from datetime import datetime
from pathlib import Path

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import numpy as np


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='LPCVC Day 2: Training')
    
    parser.add_argument('--epochs', type=int, default=30,
                        help='Number of training epochs (default: 30)')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Batch size (default: 32)')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Learning rate (default: 0.001)')
    parser.add_argument('--num-workers', type=int, default=4,
                        help='Data loader workers (default: 4)')
    parser.add_argument('--num-threads', type=int, default=4,
                        help='CPU threads (default: 4)')
    parser.add_argument('--model', type=str, default='mobilenetv3_small',
                        choices=['mobilenetv3_small', 'mobilenetv3_large', 
                                 'efficientnet_lite0', 'efficientnet_b0'],
                        help='Model architecture (default: mobilenetv3_small)')
    parser.add_argument('--dataset-size', type=int, default=2000,
                        help='Training dataset size (default: 2000)')
    parser.add_argument('--skip-dataset', action='store_true',
                        help='Skip dataset creation if exists')
    parser.add_argument('--quick-test', action='store_true',
                        help='Quick test with reduced dataset and epochs')
    
    return parser.parse_args()


def setup_environment(num_threads: int):
    """Setup CPU-optimized environment."""
    # Set CPU threads
    torch.set_num_threads(num_threads)
    torch.set_num_interop_threads(1)
    
    # Set environment variables
    os.environ['OMP_NUM_THREADS'] = str(num_threads)
    os.environ['MKL_NUM_THREADS'] = str(num_threads)
    
    # Disable GPU
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    
    print(f"Environment configured:")
    print(f"  CPU threads: {torch.get_num_threads()}")
    print(f"  Device: CPU")


def create_dataset(train_size: int, skip_if_exists: bool = False):
    """Create or verify dataset exists."""
    from src.data.dataset_downloader import DatasetManager
    
    data_path = Path("data/forgery_dataset")
    
    if skip_if_exists and data_path.exists():
        # Verify dataset
        train_real = len(list((data_path / "train" / "real").glob("*")))
        train_forged = len(list((data_path / "train" / "forged").glob("*")))
        
        if train_real > 0 and train_forged > 0:
            print(f"Dataset already exists:")
            print(f"  Train: {train_real} real, {train_forged} forged")
            return (
                data_path / "train",
                data_path / "val",
                data_path / "test"
            )
    
    print("\nCreating dataset...")
    manager = DatasetManager()
    
    # Calculate split sizes
    val_size = max(200, train_size // 5)
    test_size = max(200, train_size // 5)
    
    return manager.prepare_dataset(
        dataset_name="synthetic",
        train_size=train_size,
        val_size=val_size,
        test_size=test_size
    )


def train_baseline(
    model_arch: str,
    train_dir: Path,
    val_dir: Path,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    num_workers: int,
    num_threads: int
):
    """Train the baseline model."""
    from src.inference.model_factory import create_model
    from src.preprocessing.train_data_loader import create_data_loaders
    from src.training.trainer import ForgeryDetectionTrainer
    
    print("\n" + "=" * 60)
    print("STEP 3: Model Training")
    print("=" * 60)
    
    # Create model
    print(f"\nCreating model: {model_arch}")
    model = create_model(
        architecture=model_arch,
        num_classes=2,
        pretrained=True
    )
    
    info = model.get_model_info()
    print(f"  Parameters: {info['total_parameters']:,}")
    print(f"  Size (FP32): {info['model_size_mb']:.2f} MB")
    
    # Create data loaders
    print("\nCreating data loaders...")
    train_loader, val_loader = create_data_loaders(
        train_dir=str(train_dir),
        val_dir=str(val_dir),
        batch_size=batch_size,
        num_workers=num_workers,
        balance_classes=True
    )
    
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches: {len(val_loader)}")
    
    # Create trainer
    trainer = ForgeryDetectionTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        learning_rate=learning_rate,
        num_threads=num_threads,
        checkpoint_dir="models/checkpoints",
        log_dir="results/logs"
    )
    
    # Train
    print("\nStarting training...")
    history = trainer.train(
        num_epochs=epochs,
        warmup_epochs=min(3, epochs // 10),
        early_stopping_patience=max(5, epochs // 5),
        save_best_only=True
    )
    
    return model, history


def evaluate_trained_model(model, test_dir: Path, batch_size: int, num_workers: int):
    """Evaluate the trained model."""
    from src.evaluation.evaluator import ModelEvaluator
    from src.preprocessing.train_data_loader import ForgeryTrainingDataset
    from torch.utils.data import DataLoader
    
    print("\n" + "=" * 60)
    print("STEP 4: Model Evaluation")
    print("=" * 60)
    
    # Create test dataset
    test_dataset = ForgeryTrainingDataset(
        data_dir=str(test_dir),
        augment=False
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )
    
    print(f"\nTest samples: {len(test_dataset)}")
    print(f"Test batches: {len(test_loader)}")
    
    # Evaluate
    evaluator = ModelEvaluator(model)
    results = evaluator.evaluate(test_loader, verbose=True)
    
    # Print results
    print(results)
    
    # Get detailed report
    print("\nDetailed Classification Report:")
    print("-" * 40)
    report = evaluator.get_classification_report(test_loader)
    print(report)
    
    return results


def generate_visualizations(results):
    """Generate training visualizations."""
    from src.utils.visualization import plot_training_history, plot_confusion_matrix
    
    print("\n" + "=" * 60)
    print("STEP 5: Generating Visualizations")
    print("=" * 60)
    
    # Check if history exists
    history_path = Path("results/logs/training_history.json")
    if history_path.exists():
        try:
            plot_training_history(
                history_path=str(history_path),
                save_path="results/training_plots.png"
            )
        except Exception as e:
            print(f"Warning: Could not generate training plots: {e}")
    
    # Plot confusion matrix
    if results is not None:
        try:
            plot_confusion_matrix(
                confusion_matrix=results.confusion_matrix,
                save_path="results/confusion_matrix.png"
            )
        except Exception as e:
            print(f"Warning: Could not generate confusion matrix: {e}")


def save_day2_summary(
    model_arch: str,
    results,
    history,
    training_time: float
):
    """Save Day 2 summary."""
    
    summary = {
        "date": datetime.now().isoformat(),
        "day": 2,
        "task": "Baseline Training",
        "model": {
            "architecture": model_arch,
            "pretrained": True,
            "num_classes": 2
        },
        "training": {
            "epochs_completed": len(history.metrics) if history else 0,
            "best_epoch": history.best_epoch if history else 0,
            "best_val_accuracy": history.best_val_accuracy if history else 0,
            "training_time_minutes": training_time / 60
        },
        "evaluation": results.to_dict() if results else None,
        "files": {
            "best_model": "models/checkpoints/best_model.pth",
            "final_model": "models/checkpoints/final_model.pth",
            "training_history": "results/logs/training_history.json",
            "training_plots": "results/training_plots.png",
            "confusion_matrix": "results/confusion_matrix.png"
        },
        "next_steps": [
            "Day 3: INT8 quantization",
            "Day 3: Benchmark quantized vs FP32",
            "Day 3: Measure accuracy degradation"
        ]
    }
    
    # Save summary
    summary_path = Path("results/day2_summary.json")
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n📋 Summary saved to {summary_path}")
    
    return summary


def print_final_summary(summary):
    """Print final Day 2 summary."""
    
    print("\n" + "=" * 60)
    print("DAY 2 COMPLETE: BASELINE TRAINING")
    print("=" * 60)
    
    print(f"""
✓ Dataset Created
  - Synthetic forgery detection dataset
  - Train/Val/Test splits ready

✓ Model Trained
  - Architecture: {summary['model']['architecture']}
  - Epochs: {summary['training']['epochs_completed']}
  - Best Validation Accuracy: {summary['training']['best_val_accuracy']*100:.2f}%
  - Training Time: {summary['training']['training_time_minutes']:.1f} minutes

✓ Model Evaluated
  - Test Accuracy: {summary['evaluation']['accuracy']*100:.2f}%
  - Test F1 Score: {summary['evaluation']['f1']:.4f}
  - Avg Inference Time: {summary['evaluation']['avg_inference_time_ms']:.2f} ms

✓ Artifacts Saved
  - Best model: {summary['files']['best_model']}
  - Training plots: {summary['files']['training_plots']}

NEXT STEPS (Day 3):
  1. Apply INT8 quantization to the trained model
  2. Compare FP32 vs INT8 performance
  3. Measure accuracy vs speed tradeoffs
  4. Begin implementing adaptive inference
""")
    print("=" * 60)


def main():
    """Main Day 2 execution."""
    args = parse_args()
    
    print("=" * 60)
    print("LPCVC FORGERY DETECTION - DAY 2")
    print("DATASET PREPARATION & BASELINE TRAINING")
    print("=" * 60)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Quick test mode
    if args.quick_test:
        print("\n⚡ QUICK TEST MODE - Reduced settings")
        args.epochs = 5
        args.dataset_size = 200
        args.batch_size = 16
    
    print(f"\nConfiguration:")
    print(f"  Model: {args.model}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Learning rate: {args.lr}")
    print(f"  Dataset size: {args.dataset_size}")
    print(f"  CPU threads: {args.num_threads}")
    
    # Step 1: Setup environment
    print("\n" + "=" * 60)
    print("STEP 1: Environment Setup")
    print("=" * 60)
    setup_environment(args.num_threads)
    
    # Step 2: Create dataset
    print("\n" + "=" * 60)
    print("STEP 2: Dataset Preparation")
    print("=" * 60)
    
    train_dir, val_dir, test_dir = create_dataset(
        train_size=args.dataset_size,
        skip_if_exists=args.skip_dataset
    )
    
    # Step 3: Train model
    training_start = time.time()
    
    model, history = train_baseline(
        model_arch=args.model,
        train_dir=train_dir,
        val_dir=val_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        num_workers=args.num_workers,
        num_threads=args.num_threads
    )
    
    training_time = time.time() - training_start
    
    # Step 4: Evaluate model
    # Load best model for evaluation
    best_model_path = Path("models/checkpoints/best_model.pth")
    if best_model_path.exists():
        print(f"\nLoading best model from {best_model_path}")
        checkpoint = torch.load(best_model_path, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
    
    results = evaluate_trained_model(
        model=model,
        test_dir=test_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    
    # Step 5: Generate visualizations
    generate_visualizations(results)
    
    # Step 6: Save summary
    summary = save_day2_summary(
        model_arch=args.model,
        results=results,
        history=history,
        training_time=training_time
    )
    
    # Print final summary
    print_final_summary(summary)
    
    print(f"\nCompleted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    return summary


if __name__ == "__main__":
    main()