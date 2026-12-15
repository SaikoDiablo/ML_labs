# Lab 8: Quantization and export

## 1. Goal
The goal of this lab was to reduce model deployment cost through numerical precision optimization and export validation. I manually quantized a weight tensor at multiple bit widths, applied dynamic and static post-training quantization, exported the model to ONNX and validated numerical agreement, compared compressed/quantized variants, and selected deployment options for Cloud, Edge, Mobile, and TinyML.

## 2. Method
I ran the experiments on CPU in a Python environment with PyTorch, Torchvision, NumPy, pandas, Matplotlib, ONNX, and ONNX Runtime. The random seed was set to 42 and versions were recorded with `src/print_versions.py`. I reused the Fashion-MNIST preprocessing/split and loaded Lab 7 models (`baseline_cnn.pth`, `student_plain.pth`, `student_distilled.pth`, `pruned_model.pth`).

For Task 1, I selected the `features.0.weight` tensor and applied symmetric quantization with zero-point 0 at 8/4/2 bits. For each bit width `b`, I used `qmax = 2^(b-1)-1`, `scale = max(abs(W))/qmax`, `q = clip(round(W/scale), -qmax-1, qmax)`, and `W_hat = q*scale`, then measured MSE. I compared per-tensor and per-channel scaling. For Task 2, I applied PyTorch dynamic post-training quantization using the available `onednn` backend and recorded accuracy, size, and batch-1 latency. For Task 3, I applied static PTQ with calibration on 500 random training images and evaluated the same metrics. For Task 4, I exported the FP32 baseline to ONNX, validated PyTorch vs ONNX Runtime outputs within `atol=1e-4`, and measured ONNX Runtime latency. For Task 5, I compared baseline, pruned, distilled, dynamic quant, static quant, pruned+dynamic quant, and distilled+dynamic quant variants, plotted accuracy vs latency and accuracy vs size, and made deployment decisions.

## 3. Results table or plot

### Task 1 — Manual quantization error analysis
Selected tensor: `features.0.weight`

| Bits | Per-tensor MSE | Per-tensor scale | Per-channel MSE | Per-channel mean scale | Per-channel scale std |
|---:|---:|---:|---:|---:|---:|
| 8 | 1.214043e-06 | 0.00381277 | 5.230668e-07 | 0.00268330 | 0.00048468 |
| 4 | 3.857146e-04 | 0.06917458 | 1.791777e-04 | 0.04868266 | 0.00879353 |
| 2 | 2.341987e-02 | 0.48422208 | 9.961837e-03 | 0.34077853 | 0.06155472 |

### Task 2/3 — PTQ results

| Model | Backend | Calibration | Test accuracy (%) | Loss | Size (MB) | Latency batch-1 (ms) |
|---|---|---:|---:|---:|---:|---:|
| Dynamic quantized baseline | onednn | N/A | 92.60 | 0.2414 | 4.482 | 3.566 |
| Static quantized baseline | onednn | 500 images | 92.53 | 0.2417 | 3.442 | 1.353 |

### Task 4 — ONNX export and validation

| Check | Result |
|---|---|
| ONNX file | `results/baseline.onnx` |
| Matches within atol=1e-4 | True |
| Max abs diff | 1.907349e-06 |
| Mean abs diff | 8.702278e-07 |
| ONNX Runtime latency batch-1 (ms) | 2.428 |

### Task 5 — Variant comparison

| Variant | Accuracy (%) | Latency batch-1 (ms) | Size (MB) | Notes |
|---|---:|---:|---:|---|
| baseline_fp32 | 92.57 | 3.942 | 13.675 | FP32 baseline |
| pruned_fp32 | 93.15 | 9.497 | 13.675 | Pruned model (Lab 7) |
| distilled_fp32 | 90.96 | 0.698 | 0.408 | Distilled student |
| dynamic_quant_baseline | 92.60 | 3.566 | 4.482 | Dynamic PTQ, backend=onednn |
| static_quant_baseline | 92.53 | 1.353 | 3.442 | Static PTQ, backend=onednn, calib=500 |
| pruned_plus_dynamic_quant | 93.22 | 9.219 | 4.482 | Pruned + dynamic PTQ |
| distilled_plus_dynamic_quant | 90.93 | 1.003 | 0.120 | Distilled + dynamic PTQ |

### Trade-off plots

Accuracy vs latency

![alt text](results/image.png)

Accuracy vs size

![alt text](results/image-1.png)

### Hand Calculations (Task 1)

Upload your paper hand-calculation image to `results/` and reference it here, for example:

![alt text](results/image-2.png)

![alt text](results/image-3.png)

### Deployment decisions
- **Cloud:** `pruned_plus_dynamic_quant` or `baseline_fp32` — best accuracy (93.22% / 92.57%) when compute resources are available; cloud can absorb larger latency/size.
- **Edge:** `static_quant_baseline` — strong balance with 92.53% accuracy, 3.442 MB size, and low 1.353 ms latency.
- **Mobile:** `distilled_plus_dynamic_quant` — very small (0.120 MB) and fast (1.003 ms) with acceptable accuracy (90.93%).
- **TinyML:** `distilled_plus_dynamic_quant` is the closest candidate among tested variants due to smallest size/latency, but TinyML may still require a smaller architecture or more aggressive hardware-aware INT8 deployment.

## 4. Three conclusions
1. **Lower bit-widths sharply increase quantization error, and per-channel scaling helps.** For `features.0.weight`, MSE increased from 1.214e-06 at 8-bit to 3.857e-04 at 4-bit and 2.342e-02 at 2-bit (per-tensor). Per-channel scaling reduced error at every bit width (5.231e-07, 1.792e-04, 9.962e-03), showing that separate scales per output channel better preserve weight information.
2. **PTQ gave useful size/latency gains with minimal accuracy loss, and ONNX export was numerically valid.** Dynamic PTQ kept accuracy at 92.60% while reducing size from 13.675 MB to 4.482 MB; static PTQ reached 92.53% with 3.442 MB and 1.353 ms latency using 500 calibration images. The ONNX export matched PyTorch within `1e-4` (max abs diff 1.907e-06), and ONNX Runtime ran at 2.428 ms batch-1.
3. **The best deployment choice depends on constraints, not just accuracy.** `pruned_plus_dynamic_quant` had the highest accuracy (93.22%) but large latency (9.219 ms) and size (4.482 MB), making it more suitable for Cloud. `static_quant_baseline` was a strong Edge option, while `distilled_plus_dynamic_quant` offered the best Mobile/TinyML-oriented trade-off (90.93%, 0.120 MB, 1.003 ms) by combining model compression with quantization.