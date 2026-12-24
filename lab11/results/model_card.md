# Model Card: Fashion-MNIST Baseline CNN (Lab 11)

## Model details

- **Name:** Fashion-MNIST `OversizedCNN` baseline (same FP32 model used in Labs 7-11).
- **Architecture:** three 3x3 convolution layers (64, 128, 256 channels, ReLU), max-pooling after the second and third convolutions, then `Flatten -> Linear(12544, 256) -> ReLU -> Linear(256, 10)`. Total: 3,583,754 parameters, 13.67 MB FP32 checkpoint.
- **Input:** single-channel 28x28 grayscale image, normalized as `(pixel/255 - 0.2860) / 0.3530`.
- **Output:** 10 class logits/softmax scores over T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot.
- **Training setup:** Lab 7 training protocol (seed 42, Adam, lr 1e-3, batch size 128, 5 epochs, at most 120 batches/epoch = 15,360 samples seen per epoch, 55k/5k/10k train/validation/test split). The Lab 8-validated FP32 weights (`baseline_fp32.pth`) are the reference model in this lab.
- **Artifacts:** adversarial fine-tuned variant saved as `results/robust_model.pth`; metrics in `results/corruption_robustness.csv`, `results/fgsm_baseline.csv`, and `results/fgsm_tradeoff.csv`.

## Intended use

- **Intended:** course lab benchmark for measuring robustness under corruptions and FGSM, studying the clean-versus-robust accuracy trade-off, and demonstrating deployment/security/fairness documentation. The model is also the baseline artifact for Labs 8-10 (compression, benchmarking, serving).
- **Not intended:** production fashion recognition, inventory counts, autonomous sorting, or any high-stakes decision about people. It expects centered 28x28 grayscale clothing images from the Fashion-MNIST distribution and has no out-of-distribution or abstention mechanism.

## Data

- **Dataset:** Fashion-MNIST (Xiao, Rasul, and Vollgraf, 2017), 60,000 training and 10,000 test 28x28 grayscale images, 10 balanced clothing classes. Split used here: 55k train / 5k validation / 10k test with seed 42.
- **Preprocessing:** pixel values scaled to `[0,1]`, then normalized with mean 0.2860 and standard deviation 0.3530.
- **Sensitive attributes:** none are collected or labeled in Fashion-MNIST; group fairness on protected attributes cannot be measured on this dataset. The separate Adult fairness audit in this lab (Task 3) uses sex and race for evaluation only.
- **Provenance/limits:** images originate from Zalando product photos and are low-resolution grayscale; this removes color/texture cues and limits transfer to real camera images with different backgrounds, lighting, resolution, or garment types.

## Metrics

- **Clean test accuracy:** 92.57% (9,257 / 10,000).
- **Corruption robustness (accuracy on all 10,000 test images, corruptions applied to raw `[0,1]` pixels before normalization):**

| Family | Severity values and accuracy |
|---|---|
| Gaussian noise (sigma) | 0.0: 92.57%; 0.05: 90.05%; 0.1: 83.96%; 0.2: 46.36% |
| Gaussian blur (radius) | 0: 92.57%; 1: 87.58%; 2: 74.30% |
| Brightness factor | 0.5: 89.46%; 0.75: 91.75%; 1.0: 92.57%; 1.25: 91.43%; 1.5: 90.21% |

Adversarial training (2 epochs, FGSM `epsilon=0.03`, 50/50 clean/adversarial batches) improved attacked accuracy on the 2,000-image subset at every epsilon:

| Epsilon | Baseline accuracy | Adversarially trained accuracy |
|---:|---:|---:|
| 0.0 (clean) | 93.30% | 92.60% |
| 0.01 | 80.85% | 88.85% |
| 0.02 | 67.50% | 83.85% |
| 0.05 | 43.55% | 68.05% |
| 0.1 | 22.35% | 43.85% |

The clean-versus-robust trade-off is a 0.70 pp clean-accuracy loss for up to +24.5 pp accuracy under FGSM at `epsilon=0.05`; robustness is partial and degrades at larger perturbations. Results are in `results/fgsm_tradeoff.csv` and `results/adversarial_training.json`, with the model at `results/robust_model.pth`.

- **Robustness-to-fairness note:** Fashion-MNIST accuracy is measured only as aggregate top-1 accuracy; per-class performance may differ even though test classes are balanced.

## Limitations

- **Security/robustness:** clean performance is high, but accuracy collapses under strong input noise and under FGSM: the model relies on fragile pixel-level features. Adversarial training recovers some robust accuracy at a cost in clean accuracy (trade-off reported above), and robustness is evaluated only for one attack type and epsilon grid, not for physical-world or adaptive attacks.
- **Data limitations:** trained on a reduced 15,360-sample-per-epoch budget and a single grayscale dataset; distribution shift, color images, rotations, occlusion, and real backgrounds are not represented. Corruptions in this lab are synthetic and may not match real camera noise or compression artifacts.
- **Evaluation limits:** top-1 accuracy is sensitive to class imbalance if deployed elsewhere; confidence scores are not calibrated, and there is no uncertainty, OOD, or human-override mechanism. The Fashion-MNIST baseline does not itself collect demographic data, so fairness cannot be claimed from this evaluation; fairness evidence comes from the separate Adult dataset.
- **Deployment scope:** Lab 10 showed that the offline model is fast (~4-5.6 ms p50 in Lab 9) but the service should validate inputs and monitor drift; the model is not safe for automated high-stakes use.

## Ethical considerations

- **Demographic fairness:** Fashion-MNIST contains no protected attributes, so a demographic fairness audit is not meaningful here. Fairness must be defined in context and measured on data with relevant group labels; on Adult, the baseline had a demographic parity difference of 0.168 (sex) and 0.173 (race), and per-group race thresholds reduced race DP to 0.065 at the cost of lower accuracy (0.8575 -> 0.8522) and worse race equalized-odds difference (0.198 -> 0.324). This demonstrates that one fairness metric can improve while another worsens.
- **Privacy and consent:** the lab model uses public benchmark data and no personal data. Any real deployment should document data provenance, licensing (Fashion-MNIST citation and Zalando terms), retention, and user consent; request logs in a service should avoid storing raw user images unless needed and protected.
- **Misuse and harm:** mistakes in clothing classification are low-stakes, but this architecture/protocol should not be repurposed for safety-critical recognition. Adversarial examples show that a model can be silently manipulated; deployment needs threat modeling, input validation, rate limiting, monitoring (Lab 10), and human review before consequential actions.
- **Transparency and accountability:** this model card, the corruption/FGSM evidence, and the Lab 10 technical-debt list should ship with the artifact. Known weaknesses (noise sensitivity, FGSM vulnerability, no fairness audit on Fashion-MNIST, limited training budget) should be disclosed to users and revisited if data or deployment context changes.
