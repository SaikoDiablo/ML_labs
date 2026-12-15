# Lab 7: Compression: pruning and distillation

## 1. Goal
The goal of this lab was to compress an oversized CNN trained on Fashion-MNIST and evaluate the trade-offs introduced by pruning and knowledge distillation. The models were compared on parameter count, model size, batch-1 inference latency, test accuracy, sparsity behavior, and efficiency across the Ch. 9 pillars (data, model, compute, energy).

## 2. Method
Python was used in a local environment with PyTorch, Torchvision, NumPy, and Matplotlib. The random seed was set to 42 for reproducibility, and versions were recorded with `src/print_versions.py`. Fashion-MNIST was normalized with mean 0.2860 and standard deviation 0.3530, split into 55k train / 5k validation / 10k test. I first trained an oversized baseline CNN (3,583,754 parameters) for 5 epochs on CPU. I then applied magnitude pruning globally and per layer at sparsity targets `[0, 0.25, 0.5, 0.75, 0.9, 0.95]`, masking the smallest weights and fine-tuning for 3 epochs with the mask fixed. I also applied structured pruning by removing whole convolutional filters by L2 norm at `[10%, 25%, 50%]` and fine-tuning for 3 epochs. For distillation, the oversized baseline was used as the teacher and a smaller student CNN (105,866 parameters) was trained for 10 epochs with and without the teacher using `T=4`, `alpha=0.5`, and loss `alpha * CE(student, labels) + (1-alpha) * T^2 * KL(softmax(student/T) || softmax(teacher/T))`. Batch-1 latency was measured as the median over repeated runs after warm-up, and dense vs sparse on-disk sizes were compared.

## 3. Results table or plot

### Baseline and distillation comparison

| Model | Parameters | Test accuracy (%) | Size (MB) | Latency batch-1 (ms) |
|---|---:|---:|---:|---:|
| Teacher (oversized baseline) | 3,583,754 | 92.57 | 13.68 | 2.564 |
| Student (no teacher) | 105,866 | 91.04 | 0.41 | 0.175 |
| Student (distilled, T=4, alpha=0.5) | 105,866 | 90.96 | 0.41 | 0.254 |

### Global magnitude pruning

| Target sparsity | Actual sparsity | Test accuracy (%) | Dense size (KB) | Sparse-format size (KB) | Latency batch-1 (ms) |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 0.000 | 93.19 | 14002.8 | 14002.4 | 3.638 |
| 0.25 | 0.250 | 92.67 | 14002.8 | 57766.2 | 3.157 |
| 0.50 | 0.500 | 93.15 | 14002.8 | 39612.7 | 3.702 |
| 0.75 | 0.750 | 93.37 | 14002.8 | 20739.1 | 2.710 |
| 0.90 | 0.900 | 93.40 | 14002.8 | 8572.7 | 2.651 |
| 0.95 | 0.950 | 92.95 | 14002.8 | 4397.8 | 2.735 |

### Per-layer magnitude pruning

| Target sparsity | Actual sparsity | Test accuracy (%) | Dense size (KB) | Sparse-format size (KB) | Latency batch-1 (ms) |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 0.000 | 93.00 | 14002.8 | 14002.4 | 2.710 |
| 0.25 | 0.250 | 93.02 | 14002.8 | 56820.4 | 3.292 |
| 0.50 | 0.500 | 93.24 | 14002.8 | 37882.8 | 2.744 |
| 0.75 | 0.750 | 93.20 | 14002.8 | 18945.2 | 2.973 |
| 0.90 | 0.900 | 92.30 | 14002.8 | 7582.7 | 2.890 |
| 0.95 | 0.950 | 88.60 | 14002.8 | 3795.3 | 4.024 |

### Structured pruning (filter L2 norm)

| Filters pruned (%) | Actual sparsity | Test accuracy (%) | Latency batch-1 (ms) |
|---:|---:|---:|---:|
| 10 | 0.010 | 93.03 | 3.483 |
| 25 | 0.026 | 92.74 | 2.857 |
| 50 | 0.052 | 92.98 | 2.663 |

### Efficiency summary (Ch. 9 pillars)

| Pillar | Baseline (oversized) | Pruned | Distilled student |
|---|---|---|---|
| Data | Fashion-MNIST (55k train), same preprocessing | Same data; fine-tuned 3 epochs with fixed mask after pruning | Same data; student trained with teacher soft targets (T=4, alpha=0.5) |
| Model | 3,583,754 params, 13.68 MB, 92.57% test accuracy | Up to 95% magnitude sparsity; global kept 92.95% at 95%, per-layer dropped to 88.60% at 95%; structured 10–50% filter pruning kept ~92.74–93.03% acc with 1.0–5.2% actual sparsity | 105,866 params, 0.41 MB, 91.04% (plain) vs 90.96% (distilled) |
| Compute | 2.564 ms batch-1 latency, dense ops | Latency stayed similar on CPU (e.g. 2.651–3.702 ms global) because dense kernels still process zeros | 0.175 ms (plain) / 0.254 ms (distilled) batch-1 latency, much fewer ops than teacher |
| Energy | Highest compute footprint (largest model) | Potential savings only with sparse/structured execution support; mostly unchanged on dense CPU | Lower inference compute/energy due to compact model size and lower latency |

### Trade-off Plots

Accuracy vs sparsity (magnitude pruning)
![alt text](results/image.png)

Accuracy vs sparsity (structured pruning)

![alt text](results/image-1.png)

### Latency and storage note (Task 3)
Dense on-disk size remained essentially constant (~14,002.8 KB) across unstructured pruning because tensor shapes/layout did not change. Sparse-format storage was worse at low/medium sparsity due to index overhead (25%: 57,766.2 KB global; 50%: 39,612.7 KB global) but became beneficial at high sparsity (90%: 8,572.7 KB; 95%: 4,397.8 KB). Batch-1 latency did not improve meaningfully on CPU (global 2.651–3.702 ms vs 2.564 ms baseline), confirming that unstructured zeros are still processed by dense kernels without specialized sparse support.

## 4. Three conclusions
Global magnitude pruning proved the most effective compression method in this experiment: after fine-tuning with a fixed mask, it maintained strong accuracy even at high sparsity, reaching 93.40% at 90% sparsity and 92.95% at 95% sparsity. Per-layer pruning was less stable at extreme sparsity, dropping to 88.60% at 95%, while structured filter pruning kept accuracy around 92.74–93.03% but produced only 1.0–5.2% actual weight sparsity because only selected convolutional filters were zeroed.

The latency and storage results show why unstructured sparsity must be interpreted carefully. Dense model size stayed almost unchanged (~14,002.8 KB) and batch-1 latency remained similar on CPU (2.651–3.702 ms vs 2.564 ms baseline), because dense kernels still execute operations over zeroed weights. Sparse storage only became worthwhile at high sparsity (8,572.7 KB at 90%, 4,397.8 KB at 95%), while at 25–50% sparsity index overhead made sparse-format files much larger than dense storage.

Knowledge distillation gave the clearest deployment benefit: the student reduced parameters from 3,583,754 to 105,866, model size from 13.68 MB to 0.41 MB, and batch-1 latency from 2.564 ms to 0.175–0.254 ms, while keeping accuracy close to the teacher (91.04% plain, 90.96% distilled, vs 92.57%). Although the distilled student did not beat the plain student in this run, both compact models showed a strong efficiency-accuracy trade-off suitable for resource-constrained deployment.