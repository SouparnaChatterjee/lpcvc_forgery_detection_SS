# save as: src/utils/benchmark.py
# REPLACE the entire contents of this file

import torch
import time
import numpy as np
import psutil
import os
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from tqdm import tqdm


@dataclass
class BenchmarkResult:
    """Container for benchmark results."""
    model_name: str
    input_size: Tuple[int, int, int, int]
    num_runs: int
    
    # Timing metrics (in milliseconds)
    mean_latency_ms: float
    std_latency_ms: float
    min_latency_ms: float
    max_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    
    # Throughput
    fps: float
    
    # System info
    cpu_threads: int
    cpu_percent: float
    memory_mb: float
    
    def to_dict(self) -> dict:
        return {
            'model_name': self.model_name,
            'input_size': self.input_size,
            'num_runs': self.num_runs,
            'mean_latency_ms': self.mean_latency_ms,
            'std_latency_ms': self.std_latency_ms,
            'min_latency_ms': self.min_latency_ms,
            'max_latency_ms': self.max_latency_ms,
            'p50_latency_ms': self.p50_latency_ms,
            'p95_latency_ms': self.p95_latency_ms,
            'p99_latency_ms': self.p99_latency_ms,
            'fps': self.fps,
            'cpu_threads': self.cpu_threads,
            'cpu_percent': self.cpu_percent,
            'memory_mb': self.memory_mb
        }
    
    def __str__(self) -> str:
        return f"""
Benchmark Results: {self.model_name}
{'=' * 50}
Input Shape: {self.input_size}
Number of Runs: {self.num_runs}

Latency (ms):
  Mean:   {self.mean_latency_ms:.2f} ± {self.std_latency_ms:.2f}
  Min:    {self.min_latency_ms:.2f}
  Max:    {self.max_latency_ms:.2f}
  P50:    {self.p50_latency_ms:.2f}
  P95:    {self.p95_latency_ms:.2f}
  P99:    {self.p99_latency_ms:.2f}

Throughput: {self.fps:.2f} FPS

System:
  CPU Threads: {self.cpu_threads}
  CPU Usage: {self.cpu_percent:.1f}%
  Memory: {self.memory_mb:.2f} MB
{'=' * 50}
"""


class CPUBenchmark:
    """CPU-focused benchmarking utility for LPCVC."""
    
    def __init__(
        self,
        num_threads: int = 4,
        warmup_runs: int = 10,
        benchmark_runs: int = 100
    ):
        self.num_threads = num_threads
        self.warmup_runs = warmup_runs
        self.benchmark_runs = benchmark_runs
        
        # Configure PyTorch for CPU
        self._configure_cpu()
    
    def _configure_cpu(self):
        """Configure PyTorch CPU settings."""
        torch.set_num_threads(self.num_threads)
        torch.set_num_interop_threads(1)  # Reduce overhead
        
        # Set environment variables for optimal CPU performance
        os.environ['OMP_NUM_THREADS'] = str(self.num_threads)
        os.environ['MKL_NUM_THREADS'] = str(self.num_threads)
    
    def benchmark_model(
        self,
        model: torch.nn.Module,
        input_size: Tuple[int, int, int, int] = (1, 3, 224, 224),
        model_name: str = "model"
    ) -> BenchmarkResult:
        """
        Benchmark a PyTorch model on CPU.
        
        Args:
            model: PyTorch model to benchmark
            input_size: (batch, channels, height, width)
            model_name: Name for identification
            
        Returns:
            BenchmarkResult with timing statistics
        """
        model.eval()
        model.cpu()
        
        # Create random input
        dummy_input = torch.randn(input_size)
        
        # Warmup runs
        print(f"  Warming up ({self.warmup_runs} runs)...")
        with torch.no_grad():
            for _ in range(self.warmup_runs):
                _ = model(dummy_input)
        
        # Benchmark runs
        print(f"  Benchmarking ({self.benchmark_runs} runs)...")
        latencies = []
        
        # Monitor CPU usage
        process = psutil.Process(os.getpid())
        cpu_percentages = []
        
        with torch.no_grad():
            for _ in tqdm(range(self.benchmark_runs), desc="  Benchmarking", leave=False):
                # Measure CPU percentage
                cpu_percentages.append(process.cpu_percent())
                
                # Time inference
                start_time = time.perf_counter()
                _ = model(dummy_input)
                end_time = time.perf_counter()
                
                latencies.append((end_time - start_time) * 1000)  # Convert to ms
        
        # Calculate statistics
        latencies = np.array(latencies)
        memory_info = process.memory_info()
        
        result = BenchmarkResult(
            model_name=model_name,
            input_size=input_size,
            num_runs=self.benchmark_runs,
            mean_latency_ms=float(np.mean(latencies)),
            std_latency_ms=float(np.std(latencies)),
            min_latency_ms=float(np.min(latencies)),
            max_latency_ms=float(np.max(latencies)),
            p50_latency_ms=float(np.percentile(latencies, 50)),
            p95_latency_ms=float(np.percentile(latencies, 95)),
            p99_latency_ms=float(np.percentile(latencies, 99)),
            fps=1000.0 / float(np.mean(latencies)),
            cpu_threads=self.num_threads,
            cpu_percent=float(np.mean(cpu_percentages)) if cpu_percentages else 0.0,
            memory_mb=memory_info.rss / (1024 ** 2)
        )
        
        return result
    
    def compare_thread_counts(
        self,
        model: torch.nn.Module,
        thread_counts: List[int] = [1, 2, 4, 8],
        input_size: Tuple[int, int, int, int] = (1, 3, 224, 224)
    ) -> Dict[int, BenchmarkResult]:
        """Compare performance across different thread counts."""
        
        results = {}
        
        for threads in thread_counts:
            print(f"\n{'=' * 50}")
            print(f"Testing with {threads} threads")
            print('=' * 50)
            
            self.num_threads = threads
            self._configure_cpu()
            
            result = self.benchmark_model(
                model, 
                input_size,
                f"model_{threads}threads"
            )
            results[threads] = result
            
            print(f"  Latency: {result.mean_latency_ms:.2f} ms")
            print(f"  FPS: {result.fps:.2f}")
        
        return results


def run_baseline_benchmark():
    """Run baseline benchmark on all available models."""
    from src.inference.model_factory import create_model, list_available_models
    
    benchmark = CPUBenchmark(
        num_threads=4,
        warmup_runs=5,
        benchmark_runs=50
    )
    
    results = {}
    
    print("\n" + "=" * 60)
    print("LPCVC Day 1: Baseline Model Benchmarks")
    print("=" * 60)
    
    for arch in list_available_models():
        print(f"\n{'─' * 60}")
        print(f"Model: {arch}")
        print('─' * 60)
        
        try:
            model = create_model(architecture=arch)
            result = benchmark.benchmark_model(
                model,
                input_size=(1, 3, 224, 224),
                model_name=arch
            )
            results[arch] = result
            print(result)
            
        except Exception as e:
            print(f"Error benchmarking {arch}: {e}")
    
    return results


if __name__ == "__main__":
    run_baseline_benchmark()