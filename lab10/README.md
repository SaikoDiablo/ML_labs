# Lab 10 - Deployment and MLOps

FastAPI inference service for the Fashion-MNIST model from Lab 8, with tests, Locust load testing, CI, request logging, and drift detection.

## Quick start

```powershell
python -m pip install -r requirements.txt
python scripts/build_reference.py
uvicorn src.app:app --host 127.0.0.1 --port 8000
```

Endpoints:

- `GET /health`
- `POST /predict` with `{"image": [784 normalized floats]}`
- `GET /monitor/drift`
- `GET /monitor/retraining-policy`

## Tests

```powershell
python -m pytest -q
```

## Load test

```powershell
python scripts/run_load_test.py
```

Writes `results/load_test.csv` for concurrency `[1, 10, 50, 100]`.

## Drift demo

```powershell
python scripts/simulate_drift.py
```

Writes `results/drift_demo.json` and alert entries in `logs/alerts.jsonl`.

## Monitoring snapshot

```powershell
python scripts/monitor_snapshot.py
```

Starts the service, calls `/health`, `/monitor/drift` and `/monitor/retraining-policy`, and writes `results/monitor_endpoints.json`.

## CI

The workflow that GitHub actually runs lives in the repository root at `.github/workflows/lab10-ci.yml`. A standalone copy for submitting this folder on its own is in `lab10/.github/workflows/ci.yml`.

## Artifact

`models/final_model.pth` is the Lab 8 FP32 baseline (`OversizedCNN`).
