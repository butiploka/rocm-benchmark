# Getting Started with ROCm Benchmark Toolkit

This tutorial walks you through using the ROCm Benchmark Toolkit to measure LLM inference performance and profile GPU kernels on AMD hardware.

## Prerequisites

- Python 3.10 or higher
- AMD GPU with ROCm 6.0+ installed
- Basic understanding of machine learning concepts

## Installation

```bash
git clone https://github.com/yourusername/rocm-benchmark.git
cd rocm-benchmark
pip install -r requirements.txt
```

## Tutorial 1: Your First Benchmark

Let's benchmark a simple LLM inference workload.

### Step 1: Run Basic Benchmark

```bash
python benchmark_llm.py --model llama-7b --batch-size 1 --iterations 50
```

This command:
- Benchmarks inference with batch size 1
- Runs 50 iterations for statistical accuracy
- Reports tokens/second and memory usage

### Step 2: Understanding Output

```
[*] ROCm LLM Inference Benchmark
[*] Device: AMD Instinct MI300X
[*] Benchmarking llama-7b
    Batch size: 1, Seq length: 512
    Progress: 10/50
    Progress: 20/50
    ...
[✓] Benchmark complete

BENCHMARK SUMMARY
Model: llama-7b
  Batch Size: 1
  Sequence Length: 512
  Tokens/sec: 1250.45
  Memory Peak: 8.32 GB
  GPU Utilization: 87.5%
  Latency: 24.56 ms
```

### Step 3: Export Results

Results are automatically saved to `benchmark_results.json`:

```json
[
  {
    "model": "llama-7b",
    "batch_size": 1,
    "sequence_length": 512,
    "tokens_per_second": 1250.45,
    "memory_peak_gb": 8.32,
    "gpu_utilization": 87.5,
    "latency_ms": 24.56,
    "timestamp": "2026-06-04 10:30:15"
  }
]
```

## Tutorial 2: Kernel Profiling

Profile low-level GPU kernels to understand performance bottlenecks.

### Matrix Multiplication

```bash
python profile_kernels.py --kernel-type matmul --iterations 100
```

Output:
```
[*] Profiling MatMul kernel (size=4096x4096)
    Iteration 10/100
    Iteration 20/100
    ...
[✓] MatMul: 45.32 TFLOPS
    Memory: 0.32 GB
    Avg time: 15.23 ms
```

### Attention Kernel

```bash
python profile_kernels.py --kernel-type attention
```

This profiles the attention mechanism used in transformer models.

### Memory Bandwidth

```bash
python profile_kernels.py --kernel-type memory
```

Measures GPU memory bandwidth (GB/s) for large data transfers.

### Profile All Kernels

```bash
python profile_kernels.py --kernel-type all
```

## Tutorial 3: Comparing Configurations

Benchmark different batch sizes to find optimal throughput:

```bash
# Batch size 1
python benchmark_llm.py --batch-size 1 --output results_bs1.json

# Batch size 4
python benchmark_llm.py --batch-size 4 --output results_bs4.json

# Batch size 8
python benchmark_llm.py --batch-size 8 --output results_bs8.json
```

Compare results to find the sweet spot between latency and throughput.

## Tutorial 4: Custom Models

To benchmark your own model, modify the `_run_inference()` method in `benchmark_llm.py`:

```python
def _run_inference(self, batch_size: int, seq_length: int):
    """Replace this with your model's forward pass"""
    from transformers import AutoModel
    
    # Load your model
    model = AutoModel.from_pretrained(self.model_name).to(self.device)
    
    # Create inputs
    input_ids = torch.randint(0, 50000, (batch_size, seq_length), device=self.device)
    
    # Run inference
    with torch.no_grad():
        outputs = model(input_ids)
    
    torch.cuda.synchronize()
    return outputs
```

## Performance Tips

### 1. Warmup Iterations
Always run warmup iterations (10-20) before benchmarking to:
- Initialize GPU kernels
- Allocate memory pools
- Stabilize frequency clocks

### 2. Multiple Runs
Run benchmarks multiple times and report:
- Mean throughput
- Standard deviation
- Min/max values

### 3. Monitor GPU Temperature
High temperatures can throttle performance:
```bash
rocm-smi --showtemp
```

### 4. Disable Power Management
For consistent results:
```bash
rocm-smi --setperfdeterminism 2100
```

## Common Issues

### Low Utilization
If GPU utilization < 80%:
- Increase batch size
- Check CPU bottlenecks
- Verify memory bandwidth

### Out of Memory
If benchmark crashes:
- Reduce batch size
- Reduce sequence length
- Enable gradient checkpointing

### Inconsistent Results
If results vary >10%:
- Run more iterations (100+)
- Check for background processes
- Monitor GPU temperature

## Next Steps

- Explore advanced profiling with `rocprof`
- Integrate benchmarks into CI/CD
- Compare against baseline results
- Optimize model architecture

## Resources

- [ROCm Documentation](https://rocm.docs.amd.com/)
- [PyTorch ROCm Guide](https://pytorch.org/docs/stable/notes/hip.html)
- [AMD GPU Performance](https://www.amd.com/en/products/accelerators/instinct.html)

## Support

Open an issue on GitHub for:
- Bug reports
- Feature requests
- Performance questions
