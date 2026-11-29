# Lab 2: A neural network from scratch

## 1. Goal
The goal of this lab was to implement a two-hidden-layer neural network from scratch using NumPy, verify the correctness of forward propagation and backpropagation, and compare how hidden width and learning rate affect training loss, test accuracy, and forward/backward execution time.

## 2. Method
I used Python with NumPy, scikit-learn, and Matplotlib. The `load_digits` dataset (1797 samples, 64 features, 10 classes) was loaded, input features were scaled by dividing by 16, and labels were one-hot encoded. The data was split 70/30 with stratification using `random_state=42`, resulting in 1257 training and 540 test samples. Random seeds were fixed to 42 for reproducibility.

I designed the network on paper as `64 -> W -> ReLU -> W -> ReLU -> 10 -> Softmax`, with `W = 16` and `W = 64`. Weight shapes were `(64, W)`, `(W, W)`, `(W, 10)`, and bias shapes were `(W,)`, `(W,)`, `(10,)`. Weights were initialized from `N(0, 0.01)` and biases were set to zero. I implemented forward propagation layer by layer and verified that the output shape was `(batch, 10)` and each row summed to 1 within `1e-6`. Cross-entropy loss was implemented, and the untrained network gave a sanity-check loss of approximately `2.302585`, close to `ln(10)`.

I derived the gradients by hand using the chain rule and implemented backpropagation. For numerical gradient checking, I nudged 10 random weights by `±1e-5` and compared analytical and numerical gradients; the requirement was relative error `< 1e-6` for at least 9 out of 10 weights. I then trained the model for 50 epochs with mini-batch size 32, testing learning rates `[0.001, 0.01, 0.1]` and widths `[16, 64]` (6 runs total). Finally, I measured forward and backward pass times separately as the median of 100 runs for width 64 and batch size 32.

## 3. Results table or plot

### Gradient check

| # | Analytical | Numerical | Rel. error | Pass |
|---:|---:|---:|---:|:---:|
| 1 | 0.0000e+00 | 0.0000e+00 | 0.0000e+00 | Yes |
| 2 | -1.8056e-05 | -1.8056e-05 | 4.61e-07 | Yes |
| 3 | -9.8343e-05 | -9.8343e-05 | 1.16e-07 | Yes |
| 4 | 6.5037e-06 | 6.5037e-06 | 1.41e-06 | No |
| 5 | 5.2395e-05 | 5.2395e-05 | 2.88e-08 | Yes |
| 6 | 0.0000e+00 | 0.0000e+00 | 0.0000e+00 | Yes |
| 7 | 0.0000e+00 | 0.0000e+00 | 0.0000e+00 | Yes |
| 8 | 2.8328e-05 | 2.8328e-05 | 2.65e-07 | Yes |
| 9 | 0.0000e+00 | 0.0000e+00 | 0.0000e+00 | Yes |
| 10 | -5.5751e-04 | -5.5751e-04 | 6.90e-09 | Yes |

Gradient check result: **9/10 passed** (requirement met).

### Training runs

| Width | LR | Train acc. | Test acc. | Time (s) | Final loss |
|---:|---:|---:|---:|---:|---:|
| 16 | 0.001 | 0.1018 | 0.1019 | 0.57 | 2.3026 |
| 16 | 0.01 | 0.1018 | 0.1019 | 0.60 | 2.3025 |
| 16 | 0.1 | 0.3222 | 0.3259 | 0.66 | 1.5970 |
| 64 | 0.001 | 0.1018 | 0.1019 | 1.18 | 2.3025 |
| 64 | 0.01 | 0.1018 | 0.1019 | 0.95 | 2.3023 |
| 64 | 0.1 | 0.9467 | 0.9389 | 0.77 | 0.1684 |

### Timing (width 64, batch 32, median of 100 runs)

| Pass | Median time (ms) |
|---|---:|
| Forward | 0.0604 |
| Backward | 0.0785 |

### Loss curves

<img width="1347" height="800" alt="image" src="https://github.com/user-attachments/assets/4a3cf944-837e-4675-ba74-8491747dd0ea" />


## 4. Three conclusions
1. **Backpropagation implementation was correct.** The numerical gradient check passed for 9/10 sampled weights with relative error below `1e-6`. The single failing case had a very small analytical gradient (~`6.5e-6`), where the `±1e-5` perturbation makes finite-difference estimation noisy; the analytical and numerical values still agreed closely, so the gradient implementation is reliable.
2. **Learning rate had the strongest effect on optimization.** Runs with `lr=0.001` and `lr=0.01` stayed near the initial loss `ln(10) ≈ 2.3026` and produced chance-level accuracy (~10.19%), indicating the network barely moved from initialization. With `lr=0.1`, the model learned successfully, reaching 32.59% test accuracy at width 16 and the best result, 93.89% test accuracy, at width 64.
3. **The backward pass was slower than the forward pass, as expected.** The backward pass took 0.0785 ms compared to 0.0604 ms for the forward pass (~1.3× slower). This matches the cost of backpropagation, which computes gradients with respect to both activations and weights and applies operations such as the ReLU mask, making it slightly more expensive than the forward pass on this small network.
