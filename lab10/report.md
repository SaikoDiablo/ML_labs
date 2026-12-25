# Lab 10: Deployment and MLOps

## 1. Goal
The goal of this lab was to deploy the Fashion-MNIST classifier as a validated FastAPI inference service, test it with unit/API/regression tests, measure online latency under increasing concurrency with Locust, set up a CI workflow, and add request logging, drift detection, alerting, a retraining policy, and a technical-debt analysis.

## 2. Method
I selected the Lab 8 FP32 baseline (`OversizedCNN`, 92.57% test accuracy) as the final artifact and saved it as `results/final_model.pth`. The input schema is a 28x28 grayscale image flattened to 784 float32 values in normalized space; the output schema is 10 class probabilities plus the predicted class and confidence.

I built a FastAPI service in `src/app.py` that loads the model once during the lifespan startup event. It exposes `POST /predict` and `GET /health`. `src/preprocessing.py` validates the input length (784), numeric/finite values, and range `[-3, 3]`, returning HTTP 400 with a clear message for bad input. Every successful request is logged to `results/logs/requests.jsonl` with time, input hash, prediction, label, confidence, latency, and mean input value. Writes are protected by a lock so concurrent requests do not interleave lines in the JSONL file.

Tests are in `src/tests/` and run with pytest: preprocessing unit tests, API tests with `TestClient`, and a regression test on the first 1000 Fashion-MNIST test images. The regression threshold is the Lab 8 accuracy minus 0.02, i.e. 0.9057.

For load testing, `src/locustfile.py` sends normalized test images to `/predict`, and `src/scripts/run_load_test.py` starts the service and runs Locust headless at concurrency `[1, 10, 50, 100]` for 20 s per level, then writes `results/load_test.csv`.

For monitoring, `src/monitoring.py` builds a training reference distribution (`results/reference_stats.json`) and compares recent requests against it using a two-sample KS test (`scipy.stats.ks_2samp`) and PSI. Alerts are written to `results/logs/alerts.jsonl` when `p < 0.01` or `PSI > 0.2`. `src/scripts/simulate_drift.py` demonstrates a non-drifted and a drifted input batch, and the retraining policy triggers after 3 consecutive drift alerts or an accuracy drop greater than 5%.

## 3. Results table or plot

### Task 1 - Final artifact and schema

| Item | Value |
|---|---|
| Model artifact | `results/final_model.pth` (from Lab 8 FP32 baseline) |
| Input | 28x28 grayscale, flattened to 784 float32 normalized values |
| Output | 10 class probabilities + predicted class + confidence |
| Lab 8 test accuracy | 92.57% |

### Task 2 - REST service

| Endpoint | Method | Behavior |
|---|---|---|
| `/health` | GET | Returns status, model_loaded, model_path, class count |
| `/predict` | POST | Validates 784 values and range, returns prediction/confidence/probabilities |
| Invalid input | POST | HTTP 400 with clear detail (shape, range, NaN) |

The model is loaded once at startup, not per request.

### Task 3 - Tests

| Test group | Result |
|---|---|
| Preprocessing unit tests | Passed |
| API tests (`TestClient`) | Passed |
| Monitoring/policy unit tests | Passed |
| Regression on 1000 test images | Accuracy 0.9310, threshold 0.9057, passed |

Overall: **17 passed** (`results/ci_pass.txt`).

### Task 4 - Locust load test vs Lab 9 offline

| Concurrency | Requests | Failures | p50 (ms) | p95 (ms) | p99 (ms) | Throughput (req/s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 520 | 0 | 12 | 21 | 33 | 37.7 |
| 10 | 1910 | 0 | 54 | 110 | 180 | 144.4 |
| 50 | 2136 | 0 | 280 | 400 | 490 | 154.5 |
| 100 | 2024 | 0 | 620 | 840 | 1100 | 146.6 |

Lab 9 offline single-sample p50 was about 4-5.6 ms. Online p50 at concurrency 1 was 12 ms, so HTTP/serialization/threadpool overhead roughly doubles the latency. Throughput rose from 37.7 req/s with one user to about 154 req/s at 50 users and then stayed almost flat at 100 users (146.6 req/s), while p95 grew from 400 ms to 840 ms. This is CPU saturation with queueing: past roughly 50 concurrent users the service stops gaining throughput and only latency grows.

### Task 5 - GitHub Actions CI

Workflow: `.github/workflows/lab10-ci.yml` in the repository root, because GitHub only reads workflows from there. It installs CPU-only PyTorch and `src/requirements.txt`, then runs `pytest -q src/tests` on every push/pull request that touches `lab10/`.

| Run | Trigger | Result | Evidence |
|---|---|---|---|
| Passing run (GitHub Actions) | push to `main`, commit `8ee5296` | success | run 49621706851, `results/ci_runs.json` |
| Failing run (GitHub Actions) | temporary branch `ci-failure-demo` with one failing test | failure | run 49622007479, `results/ci_runs.json` |
| Passing run (local) | `pytest -q src/tests` | 17 passed, exit code 0 | `results/ci_pass.txt` |
| Failing run (local) | `pytest -q src/tests` on a temporary failing test | 1 failed, exit code 1 | `results/ci_fail.txt` |

The failing test was pushed on a throwaway branch, the red run was recorded, and the branch was deleted afterwards, so `main` stays green.

### Task 6 - Monitoring and drift

Request log: `results/logs/requests.jsonl` (time, input hash, prediction, label, confidence, latency, mean input).

Drift demo (`results/drift_demo.json`):

| Case | KS p-value | PSI | Drift alert |
|---|---:|---:|---|
| Baseline test images | 0.311 | 0.064 | No |
| Shifted inputs (+0.60) | 1.03e-52 | 6.115 | Yes |

The drifted case triggered both conditions (`p < 0.01` and `PSI > 0.2`) and was written to `results/logs/alerts.jsonl`.

The live monitoring endpoint `GET /monitor/drift` checked the 200 most recent logged requests (`results/monitor_endpoints.json`): KS p = 0.095, PSI = 0.119, so no alert. The retraining endpoint reported `retrain: false` with one alert in the log.

Retraining policy: trigger if there are 3 consecutive drift alerts or accuracy drops by more than 5%. With three consecutive alerts the policy returned `retrain: true`.

### Individual project deployed prototype

The individual project milestone deployed the TrashNet waste classifier as a FastAPI service on Render: https://trashnet-classifier.onrender.com/ (browser upload page at `/`, health check at `/health`, API docs at `/docs`). The live deployment and its before/after hardening results are documented in `individual_project/deployment_report.md`. The deployed service predicts one class per image, so mixed-material photos are outside scope and the upload page states this.

### Technical debt

1. **Duplicated/assumed preprocessing contract.** The service accepts already-normalized inputs, while data loading and evaluation also normalize separately (`src/data.py` vs `src/preprocessing.py`). The contract is only implicit in code, so a client using a different normalization or range can silently produce wrong predictions (train/serve skew).
2. **Manual model and drift-reference lifecycle.** The model path and the frozen `results/reference_stats.json` snapshot are hard-coded/fixed files with no model registry, versioning, or automatic refresh. After retraining or a real data-distribution change, the service and the drift baseline can go stale unless someone updates them by hand.

## 4. Three conclusions
1. **Serving adds real latency beyond offline inference.** The same model that had ~4-5.6 ms offline p50 in Lab 9 had 12 ms online p50 at concurrency 1, and latency grew to 620 ms p50 at 100 users. The service stayed correct (0 failures), but throughput flattened around 150 req/s after 50 users, showing CPU/threadpool saturation rather than linear scaling.
2. **Tests and CI make the deployment safer.** The regression test kept the deployed artifact above 90.57% accuracy (it measured 93.10%), while preprocessing and API tests caught malformed requests with clear 400 responses. The GitHub Actions workflow runs the same suite on every push, and a deliberately failing test demonstrated that CI would block a broken change.
3. **Monitoring and drift detection turn deployment into an ongoing process.** Baseline inputs did not alert (KS p=0.311, PSI=0.064), but shifted inputs triggered both thresholds (p=1.03e-52, PSI=6.115), and three consecutive alerts would trigger retraining. The main risks are implicit preprocessing contracts and a manual model/reference update process, which are exactly the kind of hidden technical debt MLOps monitoring should surface.
