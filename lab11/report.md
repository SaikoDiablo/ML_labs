# Lab 11: Robust, secure and responsible AI

## 1. Goal
The goal of this lab was to measure how a Fashion-MNIST CNN degrades under input corruptions and FGSM attacks, apply adversarial training and explain the clean-versus-robust accuracy trade-off, audit group fairness on the Adult dataset and evaluate one mitigation, write a model card, and harden the individual project TrashNet model with corruption tests, error-slice analysis, and a targeted fix.

## 2. Method
All experiments ran on CPU in Python 3.11 with PyTorch 2.14.1+cpu, torchvision 0.29.1+cpu, and scikit-learn 1.9.1. The random seed was 42. For Tasks 1-2 I used the Lab 8 FP32 Fashion-MNIST baseline (`OversizedCNN`, 3,583,754 parameters, 92.57% clean test accuracy).

For Task 1, corruptions were applied to the raw `[0,1]` test images before the usual normalization `(x - 0.2860) / 0.3530`: Gaussian noise (`sigma` 0, 0.05, 0.1, 0.2, generated with a seeded generator), Gaussian blur (`radius` 0, 1, 2 implemented as kernel size `2r+1` and `sigma=r`), and brightness scaling (factors 0.5, 0.75, 1.0, 1.25, 1.5) clipped to `[0,1]`. Accuracy was evaluated on all 10,000 test images and plotted against severity.

For Task 2, the FGSM attack computed the cross-entropy loss gradient with respect to the raw input image and formed `x_adv = clip(x + epsilon * sign(grad_x), 0, 1)` before normalization; I evaluated `epsilon` in `[0, 0.01, 0.02, 0.05, 0.1]` on the first 2,000 Fashion-MNIST test images (fixed subset, to keep the backward-pass cost practical on CPU). The baseline and the adversarially trained model were evaluated on exactly the same subset. The defence was adversarial training starting from the baseline for 2 epochs (Adam, lr `3e-4`, batch size 128, at most 120 batches per epoch). Each batch was split into 50% clean and 50% FGSM examples with `epsilon=0.03` generated with the current weights. The trained model was saved as `results/robust_model.pth` and evaluated on clean data and on the same FGSM epsilon grid.

For Task 3, I loaded the Adult dataset (OpenML `adult` version 2, 48,842 rows) and used a stratified 60/20/20 train/validation/test split (seed 42). The label was income `>50K`; sex and race were kept out of the features and used only for evaluation. The baseline classifier was logistic regression (`C=1.0`, `max_iter=2000`) on standardized numeric features and one-hot encoded categorical features. For each group I computed accuracy, positive rate, TPR, and FPR; demographic parity difference was `max(positive rate) - min(positive rate)` and equalized odds difference was `max(max TPR - min TPR, max FPR - min FPR)`. The mitigation used race-specific decision thresholds tuned on the validation split to match the overall validation positive rate, then evaluated once on the test split; I reported overall accuracy and both fairness metrics before and after.

For Task 4, I wrote `results/model_card.md` covering intended use, data, metrics (including the corruption and FGSM results), limitations, and ethical considerations.

For Task 5, I applied the same corruption grid to the individual project TrashNet test set (380 images). Images were resized to 224x224 RGB, converted to raw `[0,1]` tensors, corrupted, and then normalized with ImageNet mean/std before running the baseline MobileNetV3-Small. Error slices were computed per class, by top confusions, by brightness quartiles, and by aspect ratio. The most serious weakness was noise sensitivity, so I fine-tuned the baseline for 1 epoch (AdamW, lr `3e-4`, batch size 32, seed 42) with per-sample Gaussian noise augmentation: 60% of samples received noise with `sigma ~ Uniform(0, 0.15)`, clipped to `[0,1]`. The checkpoint was selected on the validation split by `0.4 * clean_acc + 0.3 * acc(noise 0.05) + 0.3 * acc(noise 0.1)`, and the test set was used only for the final before/after evaluation.

For Task 6, the optional stretch estimated whether low-order or high-order bits matter most by symmetrically quantizing all convolution/linear weights to int8, flipping one bit position in 1% of random quantized weights, and measuring accuracy on 2,000 test images.

## 3. Results table or plot

### Task 1 - Corruption robustness

| Corruption | Severity | Test accuracy (%) | Drop vs clean (pp) |
|---|---:|---:|---:|
| Clean | - | 92.57 | 0.00 |
| Gaussian noise | sigma 0.05 | 90.05 | 2.52 |
| Gaussian noise | sigma 0.10 | 83.96 | 8.61 |
| Gaussian noise | sigma 0.20 | 46.36 | 46.21 |
| Gaussian blur | radius 1 | 87.58 | 4.99 |
| Gaussian blur | radius 2 | 74.30 | 18.27 |
| Brightness | 0.50 | 89.46 | 3.11 |
| Brightness | 0.75 | 91.75 | 0.82 |
| Brightness | 1.00 | 92.57 | 0.00 |
| Brightness | 1.25 | 91.43 | 1.14 |
| Brightness | 1.50 | 90.21 | 2.36 |

![Fashion-MNIST accuracy under corruptions](results/corruption_robustness.png)

Strong noise was the most damaging corruption (sigma 0.2 reduced accuracy from 92.57% to 46.36%), followed by blur radius 2. Brightness changes had the smallest effect: even factor 0.5 kept 89.46% accuracy. Full numbers are in `results/corruption_robustness.csv` and `results/corruption_robustness.json`.

### Task 2 - FGSM attack and adversarial training

Test accuracy on the first 2,000 test images (the same subset for both models):

| Epsilon | Baseline accuracy (%) | Adversarially trained accuracy (%) | Change (pp) |
|---:|---:|---:|---:|
| 0.00 (clean) | 93.30 | 92.60 | -0.70 |
| 0.01 | 80.85 | 88.85 | +8.00 |
| 0.02 | 67.50 | 83.85 | +16.35 |
| 0.05 | 43.55 | 68.05 | +24.50 |
| 0.10 | 22.35 | 43.85 | +21.50 |

![FGSM accuracy vs epsilon](results/adversarial_tradeoff.png)

Adversarial training raised robust accuracy at every attacked epsilon, e.g. from 67.50% to 83.85% at `epsilon=0.02`, at the cost of a 0.70 percentage point drop in clean accuracy (93.30% to 92.60% on this subset). The improvement is largest near the training attack size (`epsilon=0.03`); accuracy still falls to 43.85% at `epsilon=0.10`, so two epochs of single-step FGSM training give partial, not complete, robustness. Training logs: epoch 1 clean 92.20%, epoch 2 clean 92.60%. Numbers are in `results/fgsm_tradeoff.csv`, `results/fgsm_baseline.json`, and `results/adversarial_training.json`; weights in `results/robust_model.pth`.

### Task 3 - Fairness on Adult

Baseline (threshold 0.5) per-group test metrics:

| Attribute | Group | n | Accuracy | Positive rate | TPR | FPR |
|---|---|---:|---:|---:|---:|---:|
| Sex | Female | 3,206 | 0.933 | 0.078 | 0.547 | 0.016 |
| Sex | Male | 6,563 | 0.821 | 0.246 | 0.612 | 0.090 |
| Race | Amer-Indian-Eskimo | 97 | 0.928 | 0.113 | 0.643 | 0.024 |
| Race | Asian-Pac-Islander | 292 | 0.843 | 0.233 | 0.641 | 0.084 |
| Race | Black | 972 | 0.922 | 0.097 | 0.575 | 0.029 |
| Race | Other | 84 | 0.929 | 0.060 | 0.444 | 0.013 |
| Race | White | 8,324 | 0.849 | 0.203 | 0.602 | 0.067 |

Fairness summary before and after the race-specific threshold mitigation:

| Scenario | Overall accuracy | Attribute | Demographic parity difference | TPR difference | FPR difference | Equalized odds difference |
|---|---:|---|---:|---:|---:|---:|
| Baseline | 0.8575 | sex | 0.1683 | 0.0648 | 0.0738 | 0.0738 |
| Baseline | 0.8575 | race | 0.1734 | 0.1984 | 0.0708 | 0.1984 |
| Race thresholds | 0.8522 | sex | 0.1613 | 0.0468 | 0.0720 | 0.0720 |
| Race thresholds | 0.8522 | race | 0.0649 | 0.3242 | 0.0431 | 0.3242 |

The mitigation thresholds tuned on validation were: Amer-Indian-Eskimo 0.31, Asian-Pac-Islander 0.58, Black 0.295, Other 0.265, White 0.52 (the target validation positive rate was 0.1944). Full per-group results after mitigation are in `results/fairness_table.csv`; summary metrics are in `results/fairness_summary.csv` and `results/fairness.json`.

The mitigation cut race demographic parity difference from 0.1734 to 0.0649 and slightly reduced the sex gap, but overall accuracy fell by 0.53 percentage points (0.8575 to 0.8522) and race equalized odds difference worsened from 0.1984 to 0.3242 because the per-race TPR spread grew from 0.198 to 0.324. This is a clear fairness trade-off: equalizing selection rates across race groups did not equalize error rates.

### Task 4 - Model card

The model card is saved as `results/model_card.md`. It documents the intended use (course robustness benchmark, not production deployability), the Fashion-MNIST data and preprocessing, clean/corruption/FGSM metrics, limitations (noise and FGSM fragility, reduced training budget, no calibration/OOD detection, no protected attributes in Fashion-MNIST), and ethical considerations (fairness context, privacy, misuse, transparency, and deployment monitoring).

### Task 5 - Individual project hardening

Baseline corruption test on the 380-image project test set:

| Corruption | Severity | Accuracy (%) | Drop vs clean (pp) |
|---|---:|---:|---:|
| Clean | - | 85.79 | 0.00 |
| Gaussian noise | sigma 0.05 | 60.79 | 25.00 |
| Gaussian noise | sigma 0.10 | 37.11 | 48.68 |
| Gaussian noise | sigma 0.20 | 24.21 | 61.58 |
| Gaussian blur | radius 2 | 77.63 | 8.16 |
| Brightness | 0.50 | 79.74 | 6.05 |
| Brightness | 1.50 | 78.42 | 7.37 |

Error-slice analysis showed the weakest clean class was `trash` (recall 0.60, 8 misses on 20 test images; other classes 0.82-0.94), the brightest quartile was the weakest brightness slice (accuracy 0.82), and the top confusion was glass predicted as plastic (7 cases). There were high-confidence errors (e.g. cardboard predicted paper at confidence 0.9999), so confidence filtering would not catch them. The most serious weakness was clearly Gaussian-noise sensitivity: `sigma=0.10` dropped accuracy by 48.7 pp.

I fixed this with 1 epoch of noise-augmented fine-tuning (AdamW, lr `3e-4`, 60% of training samples given Gaussian noise `sigma ~ Uniform(0, 0.15)`, seed 42; checkpoint selected on validation reward `0.4*clean + 0.3*acc(0.05) + 0.3*acc(0.10)`). The test set was not used for training or selection. Validation after training: clean 0.8945, noise 0.05 0.8549, noise 0.10 0.7942, noise 0.20 0.6121.

| Metric / corruption | Baseline | Hardened | Change (pp) |
|---|---:|---:|---:|
| Clean accuracy | 85.79 | **87.89** | +2.11 |
| Macro F1 | 84.26 | **87.05** | +2.79 |
| Noise sigma 0.05 | 60.79 | **86.84** | +26.05 |
| Noise sigma 0.10 | 37.11 | **82.37** | +45.26 |
| Noise sigma 0.20 | 24.21 | **68.68** | +44.47 |
| Blur radius 2 | 77.63 | **86.32** | +8.68 |
| Brightness 0.50 | 79.74 | 79.47 | -0.26 |
| Brightness 1.50 | 78.42 | **80.79** | +2.37 |
| `trash` recall | 0.60 | **0.75** | +15.0 |

![Project baseline vs hardened corruption comparison](results/project_hardening.png)

The fix improved clean accuracy, noise robustness, blur robustness, and trash recall; brightness 0.5 stayed essentially flat (the only tiny regression). The hardened checkpoint became the deployed project model (`individual_project/models/hardened_mobilenetv3_small.pth`, default in `src/api.py`), all 19 project tests including the 380-image regression test pass, and the golden threshold (0.8379) is unchanged. Full tables and notes are in `results/project_hardening_notes.md`, `results/project_hardening_summary.json`, `results/project_fix_history.csv`, and `results/project_fix_summary.json`.

### Task 6 - Commit and optional stretch

All Lab 11 work was committed and pushed to the GitHub repository as `SaikoDiablo` on `main`, including the lab folder (`src/`, `results/`, `report.md`) and the hardened project model updates.

Optional stretch: I symmetrically quantized every convolution/linear weight tensor to int8 (per-tensor scale), verified that the dequantized model kept 93.30% accuracy on 2,000 test images, then flipped one bit position in 1% of randomly selected quantized weights (same positions for every bit test):

| Bit position | Role | Accuracy (%) | Drop vs int8 baseline (pp) |
|---:|---|---:|---:|
| 0 | low-order | 93.30 | 0.00 |
| 1 | low-order | 93.35 | -0.05 |
| 2 | low-order | 93.15 | 0.15 |
| 3 | low-order | 93.25 | 0.05 |
| 4 | low-order | 93.20 | 0.10 |
| 5 | magnitude | 93.20 | 0.10 |
| 6 | magnitude | 92.80 | 0.50 |
| 7 | sign (MSB) | 88.95 | 4.35 |

The sign bit was by far the most damaging bit to flip, followed by magnitude bit 6; flipping low-order bits in 1% of weights had almost no effect on accuracy. The b1 negative drop is just the rounding/random-flip difference on a 2,000-image sample. Results are in `results/bitflip_stretch.csv` and `results/bitflip_stretch.json`.

## 4. Three conclusions
1. **Robustness must be measured, not assumed.** The baseline CNN kept 92.57% clean accuracy but fell to 46.36% under Gaussian noise sigma 0.2 and to 74.30% under blur radius 2, while FGSM at `epsilon=0.02` dropped it to 67.50% on the 2,000-image subset. Adversarial training recovered accuracy to 83.85% at that epsilon and 68.05% at `epsilon=0.05` for only 0.70 pp of clean accuracy, showing the clean-versus-robust trade-off and that single-step training leaves larger epsilons fragile.
2. **Fairness metrics can move in opposite directions.** On Adult, the baseline had demographic parity differences of 0.168 (sex) and 0.173 (race). Per-group race thresholds reduced race DP to 0.065, but accuracy dropped from 0.8575 to 0.8522 and race equalized odds difference worsened from 0.198 to 0.324, showing that a mitigation must be judged against several metrics and the deployment context.
3. **Hardening should follow evidence from corruption tests and error slices.** For the project, noise sigma 0.10 cut baseline test accuracy from 85.79% to 37.11%, and error slices also flagged weak trash recall (0.60). Noise-augmented fine-tuning fixed the measured weakness: clean accuracy rose to 87.89% and sigma 0.10 accuracy to 82.37%, with trash recall up to 0.75, while brightness 0.5 was unchanged. The model card and project docs make the remaining limitations explicit (synthetic noise only, narrow image source, small trash class, no adversarial testing on the project, and fairness trade-offs on Adult), which is part of responsible deployment rather than an afterthought.
