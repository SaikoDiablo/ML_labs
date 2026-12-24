# Individual Project Hardening Notes (Lab 11, Task 5)

## Scope

Project model: TrashNet MobileNetV3-Small baseline (`models/baseline_mobilenetv3_small.pth`, 6.23 MB, 380-image fixed test set). The corruption grid was the same as Task 1 (Gaussian noise `sigma` 0, 0.05, 0.1, 0.2; Gaussian blur radius 0, 1, 2; brightness factor 0.5, 0.75, 1.0, 1.25, 1.5), applied to the resized 224x224 RGB `[0,1]` tensor before ImageNet normalization.

## Baseline test results

Clean accuracy: **0.8579** (326/380, 54 errors), macro F1 **0.8426**.

### Corruption test (baseline)

| Corruption | Severity | Accuracy | Drop vs clean (pp) |
|---|---:|---:|---:|
| Clean | - | 0.8579 | 0.00 |
| Gaussian noise | sigma 0.05 | 0.6079 | 25.00 |
| Gaussian noise | sigma 0.10 | 0.3711 | 48.68 |
| Gaussian noise | sigma 0.20 | 0.2421 | 61.58 |
| Gaussian blur | radius 1 | 0.8395 | 1.84 |
| Gaussian blur | radius 2 | 0.7763 | 8.16 |
| Brightness | 0.50 | 0.7974 | 6.05 |
| Brightness | 0.75 | 0.8316 | 2.63 |
| Brightness | 1.00 | 0.8579 | 0.00 |
| Brightness | 1.25 | 0.8368 | 2.11 |
| Brightness | 1.50 | 0.7842 | 7.37 |

### Error-slice analysis (baseline)

| Class | Support | Recall | Precision | F1 |
|---|---:|---:|---:|---:|
| cardboard | 60 | 0.900 | 0.931 | 0.915 |
| glass | 76 | 0.829 | 0.887 | 0.857 |
| metal | 62 | 0.823 | 0.773 | 0.797 |
| paper | 89 | 0.944 | 0.857 | 0.898 |
| plastic | 73 | 0.849 | 0.827 | 0.838 |
| trash | 20 | 0.600 | 1.000 | 0.750 |

- Top confusions: `glass->plastic` (7), `metal->plastic` (5), `plastic->paper` (5), `glass->metal` (5), `cardboard->paper` (5).
- Brightness quartile accuracy: Q1 0.8737, Q2 0.8632, Q3 0.8737, Q4 0.8211. The brightest quartile was the weakest clean slice.
- Aspect ratio: all 380 resized images fall in the landscape slice (the TrashNet resized dataset has uniform landscape dimensions), so aspect ratio could not separate errors.
- High-confidence errors exist, for example `cardboard392.jpg` predicted paper with confidence 0.9999, `cardboard171.jpg` predicted glass with 0.9996, and `metal379.jpg` predicted glass with 0.9994, so confidence filtering alone would not catch them.
- `trash` had the lowest recall (0.60, 8 misses) and the training split contains only 96 trash images versus 282-416 for the other classes.

### Most serious weakness

Gaussian noise sensitivity was by far the largest degradation: accuracy fell by 25.0 pp at `sigma=0.05`, 48.7 pp at `sigma=0.10`, and 61.6 pp at `sigma=0.20`, whereas blur and brightness changed accuracy by at most 8.2 pp and 7.4 pp respectively. The model relies on clean pixel-level texture cues.

## Fix

I fine-tuned the baseline MobileNetV3-Small for 1 epoch (AdamW, lr `3e-4`, weight decay `1e-4`, batch size 32, seed 42) with per-sample Gaussian-noise augmentation on the raw `[0,1]` training images: 60% of samples received noise with `sigma ~ Uniform(0, 0.15)` and values were clipped to `[0,1]`. The checkpoint was selected on the validation split with score `0.4 * clean_acc + 0.3 * acc(noise 0.05) + 0.3 * acc(noise 0.10)`. Validation scores after the epoch: clean 0.8945, noise 0.05 0.8549, noise 0.10 0.7942, noise 0.20 0.6121 (score 0.8525). The test set was not used for training or checkpoint selection. The hardened checkpoint was saved as `results/project_hardened_model.pth` (also deployed as `models/hardened_mobilenetv3_small.pth` in the project) and is the new default model for the FastAPI service.

## Before/after test results

| Metric / corruption | Baseline | Hardened (noise aug) | Change (pp) |
|---|---:|---:|---:|
| Clean accuracy | 0.8579 | **0.8789** | +2.11 |
| Macro F1 | 0.8426 | **0.8705** | +2.79 |
| Test errors (of 380) | 54 | **46** | -8 errors |
| Noise sigma 0.05 | 0.6079 | **0.8684** | +26.05 |
| Noise sigma 0.10 | 0.3711 | **0.8237** | +45.26 |
| Noise sigma 0.20 | 0.2421 | **0.6868** | +44.47 |
| Blur radius 1 | 0.8395 | **0.8816** | +4.21 |
| Blur radius 2 | 0.7763 | **0.8632** | +8.68 |
| Brightness 0.50 | 0.7974 | 0.7947 | -0.26 |
| Brightness 0.75 | 0.8316 | **0.8632** | +3.16 |
| Brightness 1.25 | 0.8368 | 0.8447 | +0.79 |
| Brightness 1.50 | 0.7842 | **0.8079** | +2.37 |

Per-class recall changes: cardboard 0.900 -> 0.917, glass 0.829 -> 0.829, metal 0.823 -> 0.887, paper 0.944 -> 0.966, plastic 0.849 -> 0.822, trash 0.600 -> 0.750. Brightness quartiles: Q1 0.874 -> 0.916, Q2 0.863 -> 0.853, Q3 0.874 -> 0.895, Q4 0.821 -> 0.853.

![Project corruption comparison](project_hardening.png)

## Remaining limitations

- `trash` recall improved from 0.60 to 0.75 but is still the lowest-recall class, and only 20 trash test images exist, so each image changes recall by 5 pp; class imbalance remains.
- Deep brightness reduction (factor 0.5) stayed at 0.795 and was the only corruption where the hardened model was marginally below the baseline (-0.26 pp). Blur and mid/high brightness improved.
- The hardening was a single epoch with one seed and synthetic noise; it was not tested against JPEG compression, compression artifacts, real camera noise, or adversarial attacks. Running the fixed 380-image golden regression test passes (accuracy 0.8789 vs threshold 0.8379).
- Next steps: add brightness/blur augmentation, class-balanced sampling or loss for `trash`, INT8 quantization to meet the 5 MB target, and re-run the full Lab 10 load/drift checks.

## Artifacts

- `results/project_baseline_corruption.csv`, `results/project_hardened_corruption.csv`
- `results/project_baseline_error_slices.json`, `results/project_hardened_error_slices.json`
- `results/project_baseline_predictions.csv`, `results/project_hardened_predictions.csv`
- `results/project_fix_history.csv`, `results/project_fix_summary.json`
- `results/project_hardening_summary.json`, `results/project_hardening.png`
- `results/project_hardened_model.pth`
