"""
GPU Kernel Profiler for ROCm
Profile GEMM, matmul, and attention kernels
"""

import argparse
import time
import subprocess
from typing import Dict, List
import json

import torch


class KernelProfiler:
    def __init__(self, device: str = "cuda:0"):
        self.device = device
        self.profiles: List[Dict] = []
        
    def profile_matmul(self, size: int = 4096, iterations: int = 50):
        """Profile matrix multiplication kernel"""
        print(f"[*] Profiling MatMul kernel (size={size}x{size})")
        
        # Warmup
        A = torch.randn(size, size, device=self.device)
        B = torch.randn(size, size, device=self.device)
        
        for _ in range(5):
            _ = torch.matmul(A, B)
            torch.cuda.synchronize()
        
        # Profile
        torch.cuda.reset_peak_memory_stats()
        start = time.time()
        
        for i in range(iterations):
            C = torch.matmul(A, B)
            torch.cuda.synchronize()
            
            if (i + 1) % 10 == 0:
                print(f"    Iteration {i+1}/{iterations}")
        
        elapsed = time.time() - start
        memory_peak = torch.cuda.max_memory_allocated() / (1024**3)
        
        # Calculate TFLOPS
        flops_per_matmul = 2 * size * size * size  # 2*N^3 for NxN matmul
        total_flops = flops_per_matmul * iterations
        tflops = (total_flops / elapsed) / 1e12
        
        result = {
            "kernel": "matmul",
            "size": size,
            "iterations": iterations,
            "elapsed_sec": elapsed,
            "tflops": tflops,
            "memory_peak_gb": memory_peak,
            "avg_time_ms": (elapsed / iterations) * 1000
        }
        
        self.profiles.append(result)
        
        print(f"[✓] MatMul: {tflops:.2f} TFLOPS")
        print(f"    Memory: {memory_peak:.2f} GB")
        print(f"    Avg time: {result['avg_time_ms']:.2f} ms")
        
        return result
    
    def profile_attention(self, batch: int = 32, seq_len: int = 512, 
                         dim: int = 768, iterations: int = 50):
        """Profile attention kernel (QKV matmul)"""
        print(f"[*] Profiling Attention kernel")
        print(f"    Batch={batch}, SeqLen={seq_len}, Dim={dim}")
        
        # Setup
        Q = torch.randn(batch, seq_len, dim, device=self.device)
        K = torch.randn(batch, seq_len, dim, device=self.device)
        V = torch.randn(batch, seq_len, dim, device=self.device)
        
        # Warmup
        for _ in range(5):
            scores = torch.matmul(Q, K.transpose(-1, -2)) / (dim ** 0.5)
            attn = torch.softmax(scores, dim=-1)
            out = torch.matmul(attn, V)
            torch.cuda.synchronize()
        
        # Profile
        torch.cuda.reset_peak_memory_stats()
        start = time.time()
        
        for i in range(iterations):
            scores = torch.matmul(Q, K.transpose(-1, -2)) / (dim ** 0.5)
            attn = torch.softmax(scores, dim=-1)
            out = torch.matmul(attn, V)
            torch.cuda.synchronize()
            
            if (i + 1) % 10 == 0:
                print(f"    Iteration {i+1}/{iterations}")
        
        elapsed = time.time() - start
        memory_peak = torch.cuda.max_memory_allocated() / (1024**3)
        
        result = {
            "kernel": "attention",
            "batch": batch,
            "seq_len": seq_len,
            "dim": dim,
            "iterations": iterations,
            "elapsed_sec": elapsed,
            "memory_peak_gb": memory_peak,
            "avg_time_ms": (elapsed / iterations) * 1000
        }
        
        self.profiles.append(result)
        
        print(f"[✓] Attention: {result['avg_time_ms']:.2f} ms/iter")
        print(f"    Memory: {memory_peak:.2f} GB")
        
        return result
    
    def profile_memory_bandwidth(self, size_mb: int = 1024):
        """Profile GPU memory bandwidth"""
        print(f"[*] Profiling Memory Bandwidth ({size_mb} MB)")
        
        # Create large tensor
        elements = (size_mb * 1024 * 1024) // 4  # 4 bytes per float32
        A = torch.randn(elements, device=self.device)
        B = torch.empty_like(A)
        
        # Warmup
        for _ in range(5):
            B.copy_(A)
            torch.cuda.synchronize()
        
        # Profile copy
        iterations = 50
        start = time.time()
        
        for _ in range(iterations):
            B.copy_(A)
            torch.cuda.synchronize()
        
        elapsed = time.time() - start
        
        # Calculate bandwidth (GB/s)
        bytes_transferred = size_mb * iterations
        bandwidth_gb_s = (bytes_transferred / 1024) / elapsed
        
        result = {
            "kernel": "memory_bandwidth",
            "size_mb": size_mb,
            "iterations": iterations,
            "elapsed_sec": elapsed,
            "bandwidth_gb_s": bandwidth_gb_s
        }
        
        self.profiles.append(result)
        
        print(f"[✓] Memory Bandwidth: {bandwidth_gb_s:.2f} GB/s")
        
        return result
    
    def save_profiles(self, output_path: str = "kernel_profiles.json"):
        """Save profiling results"""
        with open(output_path, "w") as f:
            json.dump(self.profiles, f, indent=2)
        
        print(f"[✓] Profiles saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="ROCm Kernel Profiler")
    parser.add_argument("--kernel-type", default="all", 
                       choices=["matmul", "attention", "memory", "all"])
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--output", default="kernel_profiles.json")
    
    args = parser.parse_args()
    
    print("[*] ROCm Kernel Profiler")
    if torch.cuda.is_available():
        print(f"[*] Device: {torch.cuda.get_device_name()}")
        print(f"[*] Memory: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")
    else:
        print("[!] No CUDA device detected")
        return
    
    profiler = KernelProfiler()
    
    if args.kernel_type in ["matmul", "all"]:
        profiler.profile_matmul(iterations=args.iterations)
    
    if args.kernel_type in ["attention", "all"]:
        profiler.profile_attention(iterations=args.iterations)
    
    if args.kernel_type in ["memory", "all"]:
        profiler.profile_memory_bandwidth()
    
    profiler.save_profiles(args.output)
    
    print("\n[✓] Profiling complete!")


if __name__ == "__main__":
    main()
