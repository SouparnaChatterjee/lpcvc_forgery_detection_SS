# save as: day1_baseline.py

#!/usr/bin/env python3
"""
LPCVC Day 1: Baseline Setup and Benchmarking
=============================================

This script:
1. Verifies the environment setup
2. Creates sample data for testing
3. Loads and benchmarks baseline models
4. Saves results for future comparison

Run: python day1_baseline.py
"""

import os
import sys
import json
import time
from datetime import datetime
from pathlib import Path

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    print("=" * 60)
    print("LPCVC FORGERY DETECTION - DAY 1 BASELINE")
    print("=" * 60)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    # Step 1: Verify Environment
    print("\n" + "─" * 60)
    print("STEP 1: Environment Verification")
    print("─" * 60)
    
    from src.utils.verify_setup import verify_installation
    if not verify_installation():
        print("\n⚠ Please install missing packages before continuing.")
        return
    
    # Step 2: Create Sample Data
    print("\n" + "─" * 60)
    print("STEP 2: Creating Sample Data")
    print("─" * 60)
    
    from src.utils.create_sample_data import create_sample_images
    create_sample_images(
        output_dir="data/sample",
        num_real=20,
        num_forged=20
    )
    
    # Step 3: Test Data Loading
    print("\n" + "─" * 60)
    print("STEP 3: Testing Data Loading")
    print("─" * 60)
    
    from src.preprocessing.data_loader import ForgeryDataset, create_data_loader
    
    dataset = ForgeryDataset("data/sample")
    print(f"Dataset loaded: {len(dataset)} samples")
    print(f"Distribution: {dataset.get_class_distribution()}")
    
    loader = create_data_loader("data/sample", batch_size=4, num_workers=0)
    batch_img, batch_labels = next(iter(loader))
    print(f"Batch shape: {batch_img.shape}")
    print(f"Batch labels: {batch_labels.tolist()}")
    
    # Step 4: Model Comparison
    print("\n" + "─" * 60)
    print("STEP 4: Model Architecture Comparison")
    print("─" * 60)
    
    from src.inference.model_factory import create_model, list_available_models
    
    model_info = {}
    for arch in list_available_models():
        print(f"\n  {arch}:")
        model = create_model(architecture=arch)
        info = model.get_model_info()
        model_info[arch] = info
        
        print(f"    Parameters: {info['total_parameters']:,}")
        print(f"    Size (FP32): {info['model_size_mb']:.2f} MB")
        print(f"    Feature dim: {info['feature_dim']}")
    
    # Step 5: Benchmark Models
    print("\n" + "─" * 60)
    print("STEP 5: Baseline Benchmarks")
    print("─" * 60)
    
    from src.utils.benchmark import CPUBenchmark
    
    benchmark = CPUBenchmark(
        num_threads=4,
        warmup_runs=5,
        benchmark_runs=30  # Reduced for Day 1
    )
    
    benchmark_results = {}
    
    for arch in list_available_models():
        print(f"\nBenchmarking: {arch}")
        model = create_model(architecture=arch)
        
        result = benchmark.benchmark_model(
            model,
            input_size=(1, 3, 224, 224),
            model_name=arch
        )
        
        benchmark_results[arch] = result.to_dict()
        
        print(f"  Mean latency: {result.mean_latency_ms:.2f} ms")
        print(f"  FPS: {result.fps:.2f}")
        print(f"  Memory: {result.memory_mb:.2f} MB")
    
    # Step 6: Test Inference on Sample Data
    print("\n" + "─" * 60)
    print("STEP 6: Sample Inference Test")
    print("─" * 60)
    
    import torch
    
    # Use the smallest model for quick testing
    model = create_model(architecture="mobilenetv3_small")
    model.eval()
    
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch_img, batch_labels in loader:
            outputs = model(batch_img)
            predictions = torch.argmax(outputs, dim=1)
            
            correct += (predictions == batch_labels).sum().item()
            total += batch_labels.size(0)
    
    # Note: Random accuracy expected since model isn't trained
    print(f"  Test samples: {total}")
    print(f"  Predictions made: {total}")
    print(f"  (Note: ~50% accuracy expected - model not yet trained)")
    
    # Step 7: Save Results
    print("\n" + "─" * 60)
    print("STEP 7: Saving Results")
    print("─" * 60)
    
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    
    day1_results = {
        "date": datetime.now().isoformat(),
        "models": model_info,
        "benchmarks": benchmark_results,
        "recommendation": select_baseline_model(benchmark_results)
    }
    
    results_path = results_dir / "day1_baseline.json"
    with open(results_path, 'w') as f:
        json.dump(day1_results, f, indent=2, default=str)
    
    print(f"  Results saved to: {results_path}")
    
    # Summary
    print("\n" + "=" * 60)
    print("DAY 1 SUMMARY")
    print("=" * 60)
    
    rec = day1_results["recommendation"]
    print(f"""
✓ Environment verified
✓ Sample data created (40 images)
✓ Data loading tested
✓ {len(list_available_models())} models benchmarked

BASELINE RECOMMENDATION:
  Model: {rec['model']}
  Latency: {rec['latency_ms']:.2f} ms
  FPS: {rec['fps']:.2f}
  Size: {rec['size_mb']:.2f} MB
  
  Reason: {rec['reason']}

NEXT STEPS (Day 2):
  1. Download real forgery detection dataset
  2. Train baseline model
  3. Establish accuracy baseline
  4. Begin INT8 quantization experiments
""")
    
    print(f"\nCompleted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)


def select_baseline_model(benchmark_results: dict) -> dict:
    """Select the recommended baseline model based on benchmarks."""
    
    # For LPCVC, we want:
    # 1. Low latency (most important for edge)
    # 2. Small size
    # 3. Reasonable accuracy potential
    
    recommendations = []
    
    for model_name, results in benchmark_results.items():
        score = 0
        
        # Latency score (lower is better)
        latency = results['mean_latency_ms']
        if latency < 10:
            score += 30
        elif latency < 20:
            score += 20
        elif latency < 50:
            score += 10
        
        # Size score
        if 'mobilenetv3_small' in model_name:
            score += 25  # Smallest
        elif 'mobilenetv3_large' in model_name:
            score += 15
        elif 'efficientnet' in model_name:
            score += 10
        
        # Known accuracy potential
        if 'efficientnet' in model_name:
            score += 20  # Generally higher accuracy
        elif 'mobilenetv3_large' in model_name:
            score += 15
        else:
            score += 10
        
        recommendations.append({
            'model': model_name,
            'score': score,
            'latency_ms': latency,
            'fps': results['fps'],
            'size_mb': results['memory_mb']
        })
    
    # Sort by score
    recommendations.sort(key=lambda x: x['score'], reverse=True)
    
    best = recommendations[0]
    
    # Determine reason
    if 'small' in best['model']:
        reason = "Best balance of speed and size for edge deployment"
    elif 'efficientnet' in best['model']:
        reason = "Higher accuracy potential with acceptable latency"
    else:
        reason = "Good overall performance characteristics"
    
    return {
        'model': best['model'],
        'latency_ms': best['latency_ms'],
        'fps': best['fps'],
        'size_mb': best['size_mb'],
        'reason': reason
    }


if __name__ == "__main__":
    main()