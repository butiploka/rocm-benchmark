# ROCm GPU Benchmark & LLM Inference Toolkit

High-performance benchmarking framework untuk AMD GPU (MI300, MI300X) dengan fokus pada LLM inference optimization dan GPU compute performance analysis.

## Features

- **LLM Inference Benchmarks** — vLLM, llama.cpp, GPTQ quantization testing
- **GPU Utilization Profiling** — ROCm profiler integration, kernel analysis
- **Memory Optimization** — Peak memory tracking, allocation patterns
- **Comparison Suite** — Multi-GPU benchmarking (MI300 vs MI300X)
- **Performance Reports** — JSON export, visualization tools

## Quick Start

```bash
git clone https://github.com/yourusername/rocm-benchmark.git
cd rocm-benchmark
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Run LLM benchmark
python benchmark_llm.py --model meta-llama/Llama-2-7b-hf --batch-size 32

# Profile GPU kernels
python profile_kernels.py --kernel-type matmul
```

## Supported Hardware

- AMD Instinct MI300X
- AMD Instinct MI300
- RDNA 3/4 GPU

## Use Cases

1. **ML Engineers** — Optimize LLM inference on AMD GPU
2. **Researchers** — GPU compute performance analysis
3. **Systems** — Hardware capacity planning, cost analysis

## Requirements

- ROCm 6.0+
- Python 3.10+
- AMD GPU with 16GB+ VRAM

## Contributing

Open source research project. Contributions welcome.

## License

MIT
