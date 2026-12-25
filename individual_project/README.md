# TrashNet Waste Classification - Individual Project

Classify TrashNet images into 6 recyclable waste categories (`cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash`). This repo contains the baseline model, the deployed prototype milestone, and the noise-hardened model that is now the default service artifact.

## Project goal
- **Task:** Image classification for recyclable waste sorting.
- **Primary metric:** Top-1 test accuracy (target >= 85%).
- **Secondary metric:** Macro F1-score.
- **Deployment constraints (project target):** `<= 50 ms` batch-1 inference, `<= 5 MB` model size after optimization.

## Structure

```
src/          data pipeline, training, evaluation, FastAPI service, preprocessing, monitoring
tests/        pytest suite + fixed 380-image test set (tests/data/golden)
scripts/      reference stats, drift demo, load test, offline benchmark, endpoint snapshot
models/       baseline_mobilenetv3_small.pth, hardened_mobilenetv3_small.pth (deployed artifact)
results/      metrics, split, load test, drift demo, benchmark, regression metrics
logs/         requests.jsonl, alerts.jsonl (monitoring evidence)
```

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
- `results/metrics.json`
- `results/confusion_matrix.png`

Baseline result: **test accuracy 0.8579**, macro F1 **0.8426**, test loss 0.5103 (380 test images).

###hardening (noise robustness)

Corruption testing found Gaussian noise was the most serious weakness: the baseline fell from 0.8579 clean to 0.6079 at `sigma=0.05` and 0.3711 at `sigma=0.10`. Fine-tuning the baseline for 1 epoch with Gaussian-noise augmentation (`sigma ~ Uniform(0, 0.15)` for 60% of samples) produced `models/hardened_mobilenetv3_small.pth`, now the default model in `src/api.py`. Hardened test results: clean accuracy **0.8789**, macro F1 **0.8705**; noise `sigma=0.10` **0.8237**; noise `sigma=0.20` **0.6868** (baseline 0.2421); `trash` recall 0.60 -> 0.75. Full notes: `../lab11/results/project_hardening_notes.md`, summary `results/hardening_summary.json`, plot `results/hardening_corruption.png`.

## 4) Deployed prototype (Lab 10 milestone)

The trained MobileNetV3-Small is served by a FastAPI app that loads the checkpoint once at startup.

**Live demo:** https://trashnet-classifier.onrender.com/ — open the page, upload a JPEG/PNG, and press Classify. If you don't have a single-item photo handy, click one of the example buttons (plastic bottle, metal can, glass bottle) to load and classify a test photo. Render's free instance may take 30-60 seconds to wake up after inactivity.

```powershell
python scripts/build_reference.py
uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Endpoints:

| Endpoint | Method | Behavior |
|---|---|---|
| `/` | GET | Browser upload page: choose a JPEG/PNG, press Classify, see prediction and 6 probabilities |
| `/health` | GET | status, model_loaded, model_version, image_size, classes |
| `/examples/{class}` | GET | Single-item test photo for `plastic`, `metal`, or `glass` used by the example buttons |
| `/predict` | POST | `{"image_base64": "<jpeg/png>"}` -> label, class_id, confidence, 6 probabilities |
| `/monitor/drift` | GET | KS test + PSI against the training reference |
| `/monitor/retraining-policy` | GET | retraining decision from the alert log |

Invalid payloads (bad base64, non-image bytes, images under 32 px, payloads over 5 MB) return HTTP 400 with a clear message.

The model was trained on TrashNet single-item photos and outputs one label per image. A photo showing a mix of materials (e.g. plastic bottles, metal cans and paper together) is outside that setup — the service still returns one class for the whole image, usually the dominant material, and cannot list several materials at once.

### Tests

```powershell
python -m pytest -q
```

22 tests: preprocessing unit tests, API tests with `TestClient`, monitoring/policy tests, and a regression test on the fixed 380-image test set. The regression threshold is the baseline accuracy minus 0.02 (`0.8379`); the current hardened model scores `0.8789`.

### Load test and offline benchmark

```powershell
python scripts/benchmark_offline.py
python scripts/run_load_test.py
```

`results/benchmark_offline.json` and `results/load_test.csv` hold the numbers; `deployment_report.md` compares them.

### Drift demo and monitoring

```powershell
python scripts/simulate_drift.py
python scripts/monitor_snapshot.py
```

Logs go to `logs/requests.jsonl` and `logs/alerts.jsonl`; alerts fire when the KS p-value is below 0.01 or PSI is above 0.2. The retraining policy triggers after 3 consecutive drift alerts or an accuracy drop above 5%.

### CI

`.github/workflows/ci.yml` installs CPU-only PyTorch and the requirements, then runs `pytest -q`. In the `ML_labs` monorepo the workflow that GitHub runs is `.github/workflows/project-ci.yml` at the repository root. Latest status: green on commit `6bbf187` ([run 51628312115](https://github.com/SaikoDiablo/ML_labs/actions/runs/51628312115)), the Lab 11 hardening commit; the original prototype pass (`15dd82d`, run 49632607309) and the earlier red run (`83ddb80`, run 49632166232, caused by `tests/data` being hidden by the dataset ignore rule) are kept in `results/ci_run.json`.

## Milestone checklist

- [x] Data pipeline code (`src/data_pipeline.py`)
- [x] Baseline training/eval code (`src/train_baseline.py`, `src/eval.py`)
- [x] Trained baseline model committed (`models/baseline_mobilenetv3_small.pth`)
- [x] `results/metrics.json` with real test results
- [x] FastAPI service with model loaded once (`src/api.py`)
- [x] pytest suite incl. regression test (`tests/`)
- [x] Locust load test at concurrency `[1, 10, 50, 100]` (`scripts/run_load_test.py`)
- [x] GitHub Actions CI (`.github/workflows/ci.yml`)
- [x] Request logging, drift detection, alerting, retraining policy (`src/monitoring.py`)
- [x] Deployed prototype write-up (`deployment_report.md`)
- [x] Lab 11 hardening: corruption test, error slices, noise-augmentation fix (`models/hardened_mobilenetv3_small.pth`)

## Notes

- Raw dataset is excluded by `.gitignore`.
- The TrashNet source commonly used is https://github.com/garythung/trashnet. Verify dataset license/terms before redistribution.
- Model size is 6.23 MB, so INT8 quantization is still needed to reach the 5 MB target.
- Planned next step: post-training quantization and a latency re-check, then a retrain/fine-tune on a wider photo set.
