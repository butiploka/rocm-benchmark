"""
Unit tests for ROCm Benchmark Toolkit
"""

import pytest
import torch
import numpy as np
from benchmark_llm import ROCmBenchmark, BenchmarkResult
from profile_kernels import KernelProfiler


class TestROCmBenchmark:
    """Test LLM benchmark functionality"""
    
    @pytest.fixture
    def benchmark(self):
        """Create benchmark instance"""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        return ROCmBenchmark("test-model", device=device)
    
    def test_initialization(self, benchmark):
        """Test benchmark initialization"""
        assert benchmark.model_name == "test-model"
        assert benchmark.results == []
    
    def test_benchmark_inference(self, benchmark):
        """Test inference benchmark execution"""
        result = benchmark.benchmark_inference(
            batch_size=1,
            sequence_length=128,
            num_iterations=5
        )
        
        assert result is not None
        assert result.tokens_per_second > 0
        assert result.latency_ms > 0
        assert len(benchmark.results) == 1
    
    def test_benchmark_result_fields(self, benchmark):
        """Test BenchmarkResult has all required fields"""
        result = benchmark.benchmark_inference(
            batch_size=2,
            sequence_length=256,
            num_iterations=3
        )
        
        assert hasattr(result, 'model_name')
        assert hasattr(result, 'batch_size')
        assert hasattr(result, 'sequence_length')
        assert hasattr(result, 'tokens_per_second')
        assert hasattr(result, 'memory_peak_gb')
        assert hasattr(result, 'gpu_utilization')
        assert hasattr(result, 'latency_ms')
    
    def test_save_results(self, benchmark, tmp_path):
        """Test saving results to JSON"""
        benchmark.benchmark_inference(num_iterations=2)
        
        output_file = tmp_path / "results.json"
        benchmark.save_results(str(output_file))
        
        assert output_file.exists()
        
        # Verify JSON content
        import json
        with open(output_file) as f:
            data = json.load(f)
        
        assert len(data) == 1
        assert data[0]['model'] == 'test-model'
    
    def test_multiple_benchmarks(self, benchmark):
        """Test running multiple benchmarks"""
        benchmark.benchmark_inference(batch_size=1, num_iterations=2)
        benchmark.benchmark_inference(batch_size=2, num_iterations=2)
        
        assert len(benchmark.results) == 2
        assert benchmark.results[0].batch_size == 1
        assert benchmark.results[1].batch_size == 2


class TestKernelProfiler:
    """Test GPU kernel profiling"""
    
    @pytest.fixture
    def profiler(self):
        """Create profiler instance"""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        return KernelProfiler(device=device)
    
    def test_initialization(self, profiler):
        """Test profiler initialization"""
        assert profiler.profiles == []
    
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_matmul_profiling(self, profiler):
        """Test matrix multiplication profiling"""
        result = profiler.profile_matmul(size=256, iterations=5)
        
        assert result is not None
        assert result['kernel'] == 'matmul'
        assert result['size'] == 256
        assert result['tflops'] > 0
        assert result['memory_peak_gb'] >= 0
    
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_attention_profiling(self, profiler):
        """Test attention kernel profiling"""
        result = profiler.profile_attention(
            batch=8,
            seq_len=128,
            dim=256,
            iterations=5
        )
        
        assert result is not None
        assert result['kernel'] == 'attention'
        assert result['batch'] == 8
        assert result['avg_time_ms'] > 0
    
    def test_save_profiles(self, profiler, tmp_path):
        """Test saving profiles to JSON"""
        if torch.cuda.is_available():
            profiler.profile_memory_bandwidth(size_mb=256)
        
        output_file = tmp_path / "profiles.json"
        profiler.save_profiles(str(output_file))
        
        assert output_file.exists()


class TestTorchFunctionality:
    """Test basic PyTorch functionality"""
    
    def test_tensor_creation(self):
        """Test tensor creation"""
        x = torch.randn(10, 10)
        assert x.shape == (10, 10)
    
    def test_matmul_operation(self):
        """Test matrix multiplication"""
        A = torch.randn(100, 100)
        B = torch.randn(100, 100)
        C = torch.matmul(A, B)
        
        assert C.shape == (100, 100)
    
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cuda_availability(self):
        """Test CUDA device availability"""
        assert torch.cuda.is_available()
        assert torch.cuda.get_device_name() is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
