# Lab 5: Frameworks and automatic differentiation

## 1. Goal
The goal of this lab was to implement a scalar automatic-differentiation engine from scratch, verify its gradients against PyTorch autograd, compare training speed on a tiny `make_moons` model, and evaluate eager versus traced/compiled execution in PyTorch, including the effect of tensor contiguity on operation speed.

## 2. Method
I implemented a `Value` class in `src/autograd_engine.py` that stores `data`, `grad`, parent nodes, and a local backward rule. Addition, multiplication, power, and ReLU operations build a computation graph during the forward pass. The `backward()` method performs a topological sort, sets the output gradient to 1.0, traverses nodes in reverse order, and accumulates gradients so branching cases are handled correctly.

For verification, I compared custom gradients against `torch.autograd` on `((a*b + c)**2).relu().sum()` with `a=2.0, b=-3.0, c=10.0`, requiring max absolute difference < 1e-6. For the training comparison, I trained a 2 → 8 → 1 MLP with sigmoid output and BCE/MSE-style training on `make_moons` (100 samples, noise 0.1, seed 42) using both the custom `Value` engine and an equivalent PyTorch model, reporting the median of 5 runs.

For execution-mode comparison, I used a small PyTorch model `Sequential(Linear(100,100), ReLU, Linear(100,10))` with input shape `[64,100]`, 5 warm-up passes, and 50 timed forward passes. `torch.compile` failed on this Windows machine due to missing MSVC C++ build tools (`InductorError`), so I used the lab-approved fallback `torch.jit.trace`. For contiguity, I measured summation over 1000 iterations on a 1000×1000 tensor, its transposed non-contiguous view, and a contiguous copy of that view.

## 3. Results table or plot

### Autograd verification

| Quantity | Custom | PyTorch | Max abs diff |
|---|---:|---:|---:|
| grad(a) | -24.0 | -24.0 | 0.0 |
| grad(b) | 16.0 | 16.0 | 0.0 |
| grad(c) | 8.0 | 8.0 | 0.0 |

Verification passed: max absolute difference = **0.0** (< 1e-6).

### make_moons training (median of 5 runs)

| Engine | Median time (s) | Relative |
|---|---:|---:|
| Custom `Value` engine | 3.1480 | 37.4× slower |
| PyTorch | 0.0842 | 1× |

### Eager vs traced execution (50 forward passes)

| Mode | Time (s) | Speedup vs eager |
|---|---:|---:|
| Eager | 0.0091 | 1.00× |
| `torch.jit.trace` | 0.0074 | 1.24× |
| `torch.compile` | Failed (`InductorError`, MSVC C++ build tools missing) | — |

### Contiguity check (1000×1000 tensor, sum over 1000 iterations)

| Tensor | `is_contiguous()` | Sum time (s) |
|---|---|---:|
| `a` (normal) | True | — |
| `a.t()` (transposed view) | False | 0.2637 |
| `a.t().contiguous()` | True | 0.2718 |

## 4. Three conclusions
1. **The custom autograd engine is correct.** It matched PyTorch gradients exactly on `((a*b + c)**2).relu().sum()` with max absolute difference 0.0, confirming that the topological backward pass and gradient accumulation correctly handle branching in the computation graph.
2. **PyTorch is much faster because of its optimized backend, not different math.** On the same tiny `make_moons` model, PyTorch was ~37.4× faster (0.0842 s vs 3.1480 s median). The custom engine pays Python object/call overhead per scalar operation, while PyTorch executes vectorized C++/BLAS kernels.
3. **Compilation/tracing can help, but overhead and benchmark size matter.** `torch.jit.trace` gave a 1.24× speedup over eager execution, while `torch.compile` was unavailable on this Windows setup. The contiguity micro-benchmark also showed that a contiguous copy was slightly slower (0.2718 s vs 0.2637 s) because the copy cost dominated at this size; contiguous memory benefits are more visible in larger or memory-bound workloads.
