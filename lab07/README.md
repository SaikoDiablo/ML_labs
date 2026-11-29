# Lab 7: Compression — Pruning and Distillation

This lab applies model compression techniques from Chapter 10 to an **oversized CNN (~1M params)** on Fashion-MNIST and compares baseline, pruned, and distilled models across accuracy, size, latency, compute, and energy (Ch. 9 efficiency pillars).

## What we are doing (and why)
- **Baseline (Task 1):** train an intentionally oversized CNN so there is redundancy to compress. Record accuracy, parameters, on-disk size, and batch-1 latency.
- **Pruning (Task 2):** remove less important weights/filters.
  - *Unstructured magnitude pruning* (global and per-layer) ranks weights by |w|, masks the smallest at sparsity targets `[0, 0.25, 0.5, 0.75, 0.9, 0.95]`, then fine-tunes 3 epochs with the mask fixed.
  - *Structured pruning* removes whole conv filters by L2 norm at `[10%, 25%, 50%]` (implemented as zeroing entire filters) and fine-tunes 3 epochs.
  - Plot **accuracy vs sparsity** for both.
- **Latency & storage (Task 3):** compare dense vs sparse on-disk representations and latency. Unstructured sparsity rarely speeds up dense CPU kernels because zeros remain in the same dense tensors/kernels unless specialized sparse kernels/hardware are used; storage can shrink with sparse formats/compression.
- **Knowledge distillation (Task 4):** train a compact **student (~100k params)** to mimic the **teacher** (oversized baseline) using  
  `loss = alpha * CE(student, labels) + (1-alpha) * T^2 * KL(softmax(student/T) || softmax(teacher/T))` with `T=4`, `alpha=0.5`. Compare student trained with vs without teacher.
- **Summary (Task 5):** one table organized by Ch. 9 efficiency pillars (data, model, compute, energy) and a conclusion.

## Folder layout (global rules)
- `report.md` — Goal, Method, Results, 3 conclusions (no code listings)
- `src/` — code (`models.py`, `utils.py`, `pruning.py`, `distill.py`, `main.py`, `print_versions.py`)
- `results/` — generated outputs (CSVs, plots, JSON, models as needed)
- `.gitignore`

## Setup
```bash
pip install torch torchvision numpy matplotlib
python src/print_versions.py > results/versions.txt
```

## Run
From the `lab7` folder:
```bash
python src/main.py
```
This runs Tasks 1–5 end-to-end and saves:
- `results/baseline_cnn.pth`, `results/student_plain.pth`, `results/student_distilled.pth`
- `results/magnitude_global.csv`, `results/magnitude_layerwise.csv`, `results/structured_pruning.csv`
- `results/magnitude_pruning_accuracy_vs_sparsity.png`, `results/structured_pruning_accuracy_vs_sparsity.png`
- `results/efficiency_pillars.csv`, `results/lab7_summary.json`

> Note: on CPU this can take a while (baseline training, many pruning fine-tunes, and distillation runs). You can reduce epochs inside `src/main.py` for a quick dry run, but report results from the required settings.

## Graded evidence
- Sparsity curves (accuracy vs sparsity for magnitude and structured pruning)
- Honest latency analysis + dense vs sparse on-disk size comparison and explanation
- Distillation vs plain student comparison
- Efficiency-pillars summary table and conclusion in `report.md`
