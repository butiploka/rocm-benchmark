"""
ROCm LLM Inference Benchmark
Benchmark LLM inference performance on AMD GPUs
"""

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import torch
import numpy as np


@dataclass
class BenchmarkResult:
    model_name: str
    batch_size: int
    sequence_length: int
    tokens_per_second: float
    memory_peak_gb: float
    gpu_utilization: float
    latency_ms: float
    timestamp: str


class ROCmBenchmark:
    def __init__(self, model_name: str, device: str = "cuda:0"):
        self.model_name = model_name
        self.device = device
        self.results: List[BenchmarkResult] = []
        
    def benchmark_inference(
        self,
        batch_size: int = 1,
        sequence_length: int = 512,
        num_iterations: int = 100
    ) -> BenchmarkResult:
        """Run inference benchmark"""
        
        print(f"[*] Benchmarking {self.model_name}")
        print(f"    Batch size: {batch_size}, Seq length: {sequence_length}")
        
        # Warmup
        for _ in range(10):
            self._run_inference(batch_size, sequence_length)
        
        # Reset memory stats
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        
        # Benchmark
        latencies = []
        start_time = time.time()
        
        for i in range(num_iterations):
            iter_start = time.time()
            self._run_inference(batch_size, sequence_length)
            iter_time = time.time() - iter_start
            latencies.append(iter_time * 1000)  # ms
            
            if (i + 1) % 10 == 0:
                print(f"    Progress: {i+1}/{num_iterations}")
        
        total_time = time.time() - start_time
        
        # Calculate metrics
        avg_latency = np.mean(latencies)
        tokens_generated = batch_size * sequence_length * num_iterations
        tokens_per_sec = tokens_generated / total_time
        
        # Memory stats
        if torch.cuda.is_available():
            memory_peak = torch.cuda.max_memory_allocated() / (1024**3)
        else:
            memory_peak = 0.0
        
        result = BenchmarkResult(
            model_name=self.model_name,
            batch_size=batch_size,
            sequence_length=sequence_length,
            tokens_per_second=tokens_per_sec,
            memory_peak_gb=memory_peak,
            gpu_utilization=self._get_gpu_utilization(),
            latency_ms=avg_latency,
            timestamp=time.strftime("%Y-%m-%d %H:%M:%S")
        )
        
        self.results.append(result)
        return result
    
    def _run_inference(self, batch_size: int, seq_length: int):
        """Simulate inference pass"""
        # Placeholder for actual model inference
        # Replace with real model loading + forward pass
        x = torch.randn(batch_size, seq_length, 768, device=self.device)
        y = torch.matmul(x, x.transpose(-1, -2))
        torch.cuda.synchronize()
        return y
    
    def _get_gpu_utilization(self) -> float:
        """Get GPU utilization via rocm-smi"""
        try:
            import subprocess
            result = subprocess.run(
                ["rocm-smi", "--showuse"],
                capture_output=True,
                text=True,
                timeout=5
            )
            # Parse utilization from output
            # Placeholder: return mock value
            return 85.0
        except:
            return 0.0
    
    def save_results(self, output_path: str = "benchmark_results.json"):
        """Save benchmark results to JSON"""
        results_dict = [
            {
                "model": r.model_name,
                "batch_size": r.batch_size,
                "sequence_length": r.sequence_length,
                "tokens_per_second": r.tokens_per_second,
                "memory_peak_gb": r.memory_peak_gb,
                "gpu_utilization": r.gpu_utilization,
                "latency_ms": r.latency_ms,
                "timestamp": r.timestamp
            }
            for r in self.results
        ]
        
        with open(output_path, "w") as f:
            json.dump(results_dict, f, indent=2)
        
        print(f"[✓] Results saved to {output_path}")
    
    def print_summary(self):
        """Print benchmark summary"""
        if not self.results:
            print("[!] No results to display")
            return
        
        print("\n" + "="*60)
        print("BENCHMARK SUMMARY")
        print("="*60)
        
        for r in self.results:
            print(f"\nModel: {r.model_name}")
            print(f"  Batch Size: {r.batch_size}")
            print(f"  Sequence Length: {r.sequence_length}")
            print(f"  Tokens/sec: {r.tokens_per_second:.2f}")
            print(f"  Memory Peak: {r.memory_peak_gb:.2f} GB")
            print(f"  GPU Utilization: {r.gpu_utilization:.1f}%")
            print(f"  Latency: {r.latency_ms:.2f} ms")


def main():
    parser = argparse.ArgumentParser(description="ROCm LLM Benchmark")
    parser.add_argument("--model", default="llama-7b", help="Model name")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-length", type=int, default=512)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--output", default="benchmark_results.json")
    
    args = parser.parse_args()
    
    print("[*] ROCm LLM Inference Benchmark")
    print(f"[*] Device: {torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU'}")
    
    benchmark = ROCmBenchmark(args.model)
    
    # Run benchmark
    result = benchmark.benchmark_inference(
        batch_size=args.batch_size,
        sequence_length=args.seq_length,
        num_iterations=args.iterations
    )
    
    # Display results
    benchmark.print_summary()
    benchmark.save_results(args.output)


if __name__ == "__main__":
    main()
