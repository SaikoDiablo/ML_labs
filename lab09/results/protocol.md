# Benchmark Protocol - Lab 9

## 1. Workload
- Task: single-sample inference for Fashion-MNIST CNN (OversizedCNN from Lab 7/8)
- Input: 1x1x28x28 float32 tensor (Fashion-MNIST normalized)
- Model mode: `eval()`, `torch.no_grad()`

## 2. Metrics
- Latency percentiles: p50, p95, p99 (milliseconds)
- Throughput: samples/second for varying batch sizes
- Speedup: CPU thread scaling vs ideal linear speedup
- Achieved FLOP/s and memory bandwidth for roofline-style classification
- Energy and CO2 estimates for training/inference (CodeCarbon)

## 3. Warm-up and repetitions
- Warm-up: 10 iterations (not counted)
- Measured repetitions: 100 iterations
- Random seed: 42

## 4. Controlled conditions 
- Close unnecessary applications and browser tabs
- Plug in laptop / use stable power mode
- Use same machine and Python environment for compared runs
- Keep CPU frequency/power settings as stable as possible
- Record software versions and hardware info
- Run comparisons back-to-back under same conditions
- Report median/percentiles and run-to-run variation, not only one number

## 5. Environment to record
- OS, CPU model, RAM
- Python, PyTorch, ONNX Runtime, CodeCarbon versions
- Device: CPU (CUDA available: False)
- Thread settings for PyTorch/ONNX Runtime when relevant
