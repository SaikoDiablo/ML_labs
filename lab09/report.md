## 1. Goal
The goal of this lab was to practice controlled benchmarking and acceleration analysis for a Fashion-MNIST CNN. I wrote a benchmark protocol before measuring, reported single-sample latency percentiles, measured throughput and CPU thread scaling, ran a roofline-style experiment to classify workloads as compute-bound or memory-bound, estimated training/inference energy with CodeCarbon, and compared PyTorch against ONNX Runtime under the same protocol.

## 2. Method
I used the OversizedCNN from Lab 7 and 8 for single-sample inference on Fashion-MNIST-shaped input (`1x1x28x28`, float32). All runs used seed 42, warm-up 10 iterations, and 100 measured repetitions unless stated otherwise. Before measuring, I wrote a protocol in `results/protocol.md`

For Task 2, I measured single-sample latency and reported p50/p95/p99 and plotted a histogram. For Task 3, I measured throughput for batch sizes `[1,2,4,8,16,32,64,128]`. For Task 4, I varied PyTorch CPU thread count `[1,2,4,8,max]` (max = 4 on this machine) and plotted measured speedup against ideal linear speedup. For Task 5, I timed matrix multiplications for sizes `[128,256,512,1024,2048]` and computed achieved GFLOP/s as `2*n^3 / time`; I also timed element-wise vector addition and computed achieved bandwidth as `3*4*N / time`. For Task 6, I used CodeCarbon to estimate energy/carbon for a short CPU training run (20 batches, batch size 64) and 500 single-sample inferences. For Task 7, I compared PyTorch and ONNX Runtime over 5 repeated runs of the same protocol and checked whether the p50 difference exceeded run-to-run variation (std across runs).

## 3. Results table or plot

### Task 1 
Protocol saved in `results/protocol.md`. It defines workload, latency/throughput metrics, warm-up 10, repetitions 100, seed 42, controlled conditions, and the Ch. 12.4 checklist items.

### Task 2 

| Metric | Value (ms) |
|---|---:|
| p50 | 5.562 |
| p95 | 10.319 |
| p99 | 11.910 |
| Mean | 5.776 |
| Std | 1.824 |
| Min | 3.406 |
| Max | 13.602 |

Cold-start check: first 5 iterations mean = 7.918 ms, remaining 95 iterations mean = 5.663 ms (ratio 1.398). This run shows a small cold-start/warmup effect in the first few measured samples, even after the explicit warm-up, which is why reporting percentiles and looking at the distribution matters.

![](results/latency_histogram.png)

### Task 3 

| Batch size | Mean batch latency (ms) | Throughput (samples/s) |
|---:|---:|---:|
| 1 | 12.970 | 77.10 |
| 2 | 7.714 | 259.26 |
| 4 | 13.489 | 296.54 |
| 8 | 24.401 | 327.86 |
| 16 | 46.727 | 342.41 |
| 32 | 93.814 | 341.10 |
| 64 | 195.293 | 327.71 |
| 128 | 353.628 | 361.96 |

Throughput increases a lot from batch 1 to 2, then grows more slowly and fluctuates after batch 16. The best value in this run is at batch 128, but the gains after batch 16 are small/unstable. So throughput mostly saturates around batch 16-32, with run-to-run noise at larger batches.

![](results/throughput_vs_batch.png)

### Task 4 
| Requested threads | Actual threads | Mean latency (ms) | Measured speedup | Ideal linear speedup |
|---:|---:|---:|---:|---:|
| 1 | 1 | 4.625 | 1.00x | 1.00x |
| 2 | 2 | 3.751 | 1.23x | 2.00x |
| 4 | 4 | 3.904 | 1.18x | 4.00x |
| 8 | 4 | 3.681 | 1.26x | 4.00x |
| max | 4 | 4.535 | 1.02x | 4.00x |

The measured speedup stays far below ideal linear scaling. The best case was around 1.26x, and the max/4-thread run was inconsistent. This shows that for small single-sample CNN inference, thread overhead, scheduling, and memory effects limit the benefit of adding more CPU threads.

![](results/thread_speedup.png)

### Task 5

**Matrix multiplication (`2*n^3 / time`)**

| n | Mean time (s) | Achieved GFLOP/s |
|---:|---:|---:|
| 128 | 0.0000254 | 164.87 |
| 256 | 0.000254 | 131.89 |
| 512 | 0.001657 | 161.96 |
| 1024 | 0.011865 | 180.99 |
| 2048 | 0.127547 | 134.69 |

**Element-wise add (`3*4*N / time`)**

| N | Mean time (s) | Achieved bandwidth (GB/s) |
|---:|---:|---:|
| 100,000 | 0.0000101 | 118.51 |
| 1,000,000 | 0.001211 | 9.91 |
| 10,000,000 | 0.010830 | 11.08 |
| 50,000,000 | 0.076957 | 7.80 |

![](results/roofline_matmul.png)

![](results/roofline_add.png)

**Classification:** Matrix multiplication reaches high achieved GFLOP/s (131.89 to 180.99 GFLOP/s across tested sizes), so it is mainly **compute-bound** in this experiment. The element-wise add moves a lot of data with very little arithmetic; after small N it drops to ~7.8-11.1 GB/s, which is consistent with a **memory-bound** workload.


### Task 6

| Run | Estimate (kg CO2eq) | Notes |
|---|---:|---|
| Training estimate | 2.359e-05 | 1 epoch limited to 20 batches, batch size 64, CPU |
| Inference estimate | 5.126e-06 | 500 single-sample inferences, CPU |

These values are estimates, not exact measurements. CodeCarbon estimates energy/carbon from runtime, hardware assumptions, utilization/power models, and carbon intensity data. The real value can change with power mode, background load, CPU frequency behavior, cooling state, and the actual grid carbon intensity.

### Task 7 

I ran 5 separate runs for each runtime and compared p50 latency.

| Runtime | Median p50 across runs (ms) | Std of p50 across runs (ms) | Mean p50 across runs (ms) |
|---|---:|---:|---:|
| PyTorch | 4.087 | 0.309 | 4.161 |
| ONNX Runtime | 2.827 | 0.434 | 2.682 |

- p50 difference: **1.260 ms**
- Max run-to-run p50 std: **0.434 ms**
- Difference exceeds run-to-run variation: **Yes**

ONNX Runtime was faster than PyTorch in this run, and the p50 difference was larger than the observed run-to-run variation, so the difference is meaningful under this protocol.

## 4. Three conclusions
1. **Latency percentiles show more than a single average.** Single-sample latency had p50 5.562 ms but p99 11.910 ms, and the first 5 measured iterations were slower than the rest (7.918 ms vs 5.663 ms), which shows why warm-up, histograms, and percentiles are important.
2. **Scaling is limited by overheads and bottlenecks.** Throughput improved quickly at small batch sizes but mostly saturated around batch 16-32 with noisy gains afterward. CPU thread scaling was also far below ideal, with best speedup around 1.26x instead of 4x, so adding threads did not give linear performance.
3. **Workload type and runtime both matter, but comparisons must be honest.** Matmul behaved as compute-bound (up to 180.99 GFLOP/s), while large element-wise adds were memory-bound (down to 7.80 GB/s). ONNX Runtime was faster than PyTorch (2.827 ms vs 4.087 ms median p50), and because the 1.260 ms difference exceeded the 0.434 ms run-to-run variation, that speedup was not just noise in this measurement.