# Lab 3: Architectures and their costs

## 1. Goal
The goal of this lab was to build and compare three neural network architectures on Fashion-MNIST: an MLP, a CNN, and a patch-based Attention model. I evaluated them by parameter count, hand-calculated versus profiled FLOPs, inference latency at different batch sizes, and test accuracy after 5 training epochs.

## 2. Method
I ran the experiments in a Python 3.11.8 virtual environment using PyTorch, Torchvision, Torchinfo, and THOP. The random seed was set to 42 for reproducibility. Fashion-MNIST images were transformed with `ToTensor()` and normalized using mean 0.2860 and standard deviation 0.3530. The official 60,000-image training set was split into 55,000 training and 5,000 validation samples, while the official 10,000-image test set was used for final evaluation.

The three models were implemented as follows: a 3-layer MLP (`784 -> 256 -> ReLU -> 128 -> ReLU -> 10`), a 2-layer CNN with max pooling and a linear classifier, and a Patch Attention model that divides each 28×28 image into 16 patches of size 7×7, projects them to dimension 64, processes them with two Transformer encoder layers (`d_model=64`, `nhead=4`, `dim_feedforward=128`), then applies mean pooling and a linear classification head.

I counted parameters with `torchinfo.summary`, hand-calculated representative layer FLOPs using the textbook formulas, and compared them with `thop.profile`. All models were trained on CPU for 5 epochs using Adam (`lr=1e-3`, batch size 128). Inference latency was measured as the median of 100 runs for batch size 1 and 20 runs for batch size 128.

## 3. Results table or plot

### Model Cost and Performance Comparison

| Model | Parameters | THOP FLOPs | Latency Batch 1 | Latency Batch 128 | Test Accuracy |
|---|---:|---:|---:|---:|---:|
| MLP | 235,146 | 469,504 | 0.3169 ms | 1.1590 ms | 0.8771 |
| CNN | 20,490 | 2,063,488 | 0.9064 ms | 22.5390 ms | 0.8974 |
| Attention | 70,794 | 101,632 | 2.4497 ms | 10.7458 ms | 0.8342 |

### Hand-calculated vs. Profiler FLOPs

| Representative Layer | Hand-calculated FLOPs | Layer Formula |
|---|---:|---|
| MLP: Linear (784 to 256) | 401,408 | `2 * 784 * 256` |
| CNN: Conv2d (16 to 32, 14x14) | 1,806,336 | `2 * 3 * 3 * 16 * 32 * 14 * 14` |
| Attention: QKV Projection (seq 16, d 64) | 393,216 | `2 * 16 * 64 * 3 * 64` |

### Trade-off Plots

![alt text](results/image.png)
### Hand Calculations

![alt text](results/image-1.png)

![alt text](results/image-2.png)

## 4. Three conclusions
1. **Hand-calculated and profiled FLOPs differ because of profiler coverage.** The gap between my manual FLOP estimates and THOP’s reported values is mainly explained by how profilers account for operations. In particular, THOP may not fully capture all Transformer-related operations in the same way as the manual attention formulas, so the reported FLOPs can miss parts of the self-attention computation while still counting linear projections.
2. **The CNN gave the best accuracy-cost trade-off.** It achieved the highest test accuracy (0.8974) with only 20,490 parameters, far fewer than the MLP (235,146). Although the CNN was slower than the MLP at both batch sizes due to its convolutional compute pattern and memory access, its much smaller parameter count and better accuracy make it the most cost-effective architecture in this comparison.
3. **The Attention model was least effective for this small vision task.** Despite having a low profiled FLOP count and moderate parameter count (70,794), it produced the lowest test accuracy (0.8342) and the highest batch-1 latency (2.4497 ms). This suggests that, for small 28×28 images, patch-based attention lacks the strong local spatial inductive bias of CNNs and incurs less favorable memory access patterns, making it less efficient in practice.