# TrashNet Waste Classification - Individual Project Baseline

Baseline for the individual project: classify TrashNet images into 6 recyclable waste categories (`cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash`).

## Project goal
- **Task:** Image classification for recyclable waste sorting.
- **Primary metric:** Top-1 test accuracy (target >= 85%).
- **Secondary metric:** Macro F1-score.
- **Deployment constraints (project target):** `<= 50 ms` batch-1 inference, `<= 5 MB` model size after optimization.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 1) Data pipeline

Downloads/prepares TrashNet (or uses an existing local copy) and creates a reproducible stratified 70/15/15 split.

```powershell
python src/data_pipeline.py --data-dir data --output-dir results
```

Outputs:
- `results/split.json` - train/val/test file lists and class counts
- `results/data_summary.json` - validation/ingestion summary
- `data/trashnet/` - prepared dataset (ignored by git)

The pipeline uses `seed=42`, checks for readable/valid images, and keeps the test split untouched by training-time fitting.

## 2) Train baseline

Trains a MobileNetV3-Small baseline (ImageNet pretrained) and saves the best validation checkpoint.

```powershell
python src/train_baseline.py --data-dir data --split-file results/split.json --output-dir results --model-dir models --epochs 10 --batch-size 32 --lr 0.001 --seed 42
```

Outputs:
- `models/baseline_mobilenetv3_small.pth`
- `results/train_history.csv`

## 3) Evaluate

Evaluates the saved baseline on the test split and writes required metrics.

```powershell
python src/eval.py --data-dir data --split-file results/split.json --model-path models/baseline_mobilenetv3_small.pth --output-dir results
```

Outputs:
- `results/metrics.json` (Task 6 required)
- `results/confusion_matrix.png`

## Task 6 deliverables
- [x] Data pipeline code (`src/data_pipeline.py`)
- [x] Baseline training/eval code (`src/train_baseline.py`, `src/eval.py`)
- [ ] Trained baseline model committed (`models/baseline_mobilenetv3_small.pth`) - generate by running training
- [ ] `results/metrics.json` with real test results - generate by running evaluation

## Notes
- Raw dataset is excluded by `.gitignore`.
- The TrashNet source commonly used is https://github.com/garythung/trashnet. Verify dataset license/terms before redistribution.
- After the baseline, planned optimization: INT8 post-training quantization, then pruning/fine-tuning if needed to meet size/latency targets.
