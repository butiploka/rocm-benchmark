# Contributing to ROCm Benchmark Toolkit

Thank you for your interest in contributing! This project aims to provide production-quality benchmarking tools for AMD GPU users.

## Development Setup

### Prerequisites
- Python 3.10+
- AMD GPU with ROCm 6.0+ (or CUDA-compatible GPU for testing)
- Git

### Installation

```bash
# Clone repo
git clone https://github.com/yourusername/rocm-benchmark.git
cd rocm-benchmark

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install in development mode
pip install -e ".[dev]"

# Install pre-commit hooks (optional)
pip install pre-commit
pre-commit install
```

## Project Structure

```
rocm-benchmark/
├── benchmark_llm.py      # LLM inference benchmarking
├── profile_kernels.py    # GPU kernel profiling
├── tests/                # Unit tests
├── docs/                 # Documentation
└── results/              # Benchmark results (gitignored)
```

## Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=. --cov-report=html

# Run specific test
pytest tests/test_benchmark.py -v
```

## Code Style

We use Black for formatting and Flake8 for linting:

```bash
# Format code
black *.py tests/*.py

# Lint
flake8 *.py tests/*.py
```

## Adding New Benchmarks

1. Create benchmark function in appropriate file
2. Follow existing patterns (warmup, timing, metrics)
3. Add command-line arguments via argparse
4. Export results to JSON
5. Add tests for new functionality

Example benchmark structure:

```python
def benchmark_new_feature(iterations: int = 100):
    """Benchmark description"""
    # Setup
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Warmup
    for _ in range(10):
        # Run operation
        torch.cuda.synchronize()
    
    # Benchmark
    start = time.time()
    for _ in range(iterations):
        # Run operation
        torch.cuda.synchronize()
    elapsed = time.time() - start
    
    # Calculate metrics
    ops_per_sec = iterations / elapsed
    
    # Return results
    return {
        "metric": ops_per_sec,
        "elapsed": elapsed
    }
```

## Testing Guidelines

- Write tests for all new features
- Ensure tests pass on both GPU and CPU
- Mock GPU operations when necessary
- Aim for >80% code coverage

## Documentation

- Update README.md for user-facing changes
- Add docstrings to all functions
- Keep documentation up-to-date

## Submitting Changes

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Make your changes
4. Run tests (`pytest`)
5. Format code (`black *.py`)
6. Commit changes (`git commit -m 'Add amazing feature'`)
7. Push to branch (`git push origin feature/amazing-feature`)
8. Open a Pull Request

## Pull Request Guidelines

- Describe what your PR does
- Reference any related issues
- Ensure all tests pass
- Add tests for new features
- Update documentation as needed

## Reporting Issues

When reporting bugs, include:
- Python version
- PyTorch version
- GPU model and driver version
- ROCm/CUDA version
- Full error traceback
- Minimal reproducible example

## Feature Requests

We welcome feature requests! Please:
- Check existing issues first
- Describe the use case
- Explain why it's useful
- Propose implementation approach (optional)

## Code of Conduct

Be respectful and constructive. We're all here to learn and build better tools together.

## License

By contributing, you agree that your contributions will be licensed under the MIT License.

## Questions?

Open an issue or reach out to the maintainers.
