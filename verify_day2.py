# save as: verify_day2.py

#!/usr/bin/env python3
"""
Verify Day 2 completion and artifacts.
"""

import os
from pathlib import Path
import json

def check_file(path: str, description: str) -> bool:
    """Check if a file exists."""
    exists = Path(path).exists()
    status = "✓" if exists else "✗"
    print(f"  {status} {description}: {path}")
    return exists

def main():
    print("=" * 60)
    print("LPCVC Day 2 Verification")
    print("=" * 60)
    
    all_ok = True
    
    # Check dataset
    print("\n📁 Dataset:")
    all_ok &= check_file("data/forgery_dataset/train/real", "Training real images")
    all_ok &= check_file("data/forgery_dataset/train/forged", "Training forged images")
    all_ok &= check_file("data/forgery_dataset/val/real", "Validation real images")
    all_ok &= check_file("data/forgery_dataset/test/real", "Test real images")
    
    # Check models
    print("\n🤖 Models:")
    all_ok &= check_file("models/checkpoints/best_model.pth", "Best model checkpoint")
    all_ok &= check_file("models/checkpoints/final_model.pth", "Final model checkpoint")
    
    # Check logs
    print("\n📊 Logs and Results:")
    all_ok &= check_file("results/logs/training_history.json", "Training history")
    all_ok &= check_file("results/day2_summary.json", "Day 2 summary")
    
    # Check visualizations
    print("\n📈 Visualizations:")
    check_file("results/training_plots.png", "Training plots")
    check_file("results/confusion_matrix.png", "Confusion matrix")
    
    # Load and display summary if exists
    summary_path = Path("results/day2_summary.json")
    if summary_path.exists():
        print("\n📋 Training Summary:")
        with open(summary_path) as f:
            summary = json.load(f)
        
        print(f"  Model: {summary['model']['architecture']}")
        print(f"  Epochs: {summary['training']['epochs_completed']}")
        print(f"  Best Val Accuracy: {summary['training']['best_val_accuracy']*100:.2f}%")
        
        if summary['evaluation']:
            print(f"  Test Accuracy: {summary['evaluation']['accuracy']*100:.2f}%")
            print(f"  Test F1: {summary['evaluation']['f1']:.4f}")
            print(f"  Inference Time: {summary['evaluation']['avg_inference_time_ms']:.2f} ms")
    
    # Final status
    print("\n" + "=" * 60)
    if all_ok:
        print("✓ Day 2 completed successfully!")
        print("\nReady for Day 3: INT8 Quantization")
        print("Run: python day3_quantization.py")
    else:
        print("✗ Some Day 2 artifacts missing")
        print("\nRun training first: python day2_training.py")
    print("=" * 60)

if __name__ == "__main__":
    main()