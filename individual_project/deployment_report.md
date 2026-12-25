# Individual Project: Deployed Prototype

## 1. Goal
The goal of this milestone was to turn the TrashNet baseline into a deployed prototype: a FastAPI inference service that loads the trained MobileNetV3-Small once, validates real image uploads, is covered by unit/API/regression tests and CI, is load-tested under concurrency, and has request logging, drift detection, alerting, and a retraining policy.

**Live deployment:** https://trashnet-classifier.onrender.com/ (Render free web service; the browser upload page is at `/`, health at `/health`, and Swagger docs at `/docs`). The free instance sleeps when idle, so the first request after a pause can take 30-60 seconds.

## 2. Method
The final artifact is `models/hardened_mobilenetv3_small.pth`, the Lab 11 noise-augmented fine-tune of the MobileNetV3-Small baseline (`models/baseline_mobilenetv3_small.pth` from the previous milestone). Clean test accuracy is 0.8789 (macro F1 0.8705, 6.23 MB), up from the baseline 0.8579/0.8426, and noise `sigma=0.10` accuracy rose from 0.3711 to 0.8237. The input schema is a base64-encoded JPEG or PNG of a single waste item (maximum 5 MB, minimum side 32 px). Images are converted to RGB, resized to 224x224, and normalized with ImageNet mean/std. The output schema is the predicted label, class id, confidence, six class probabilities, and the model version.

`src/api.py` loads the checkpoint during the lifespan startup event, so the weights are read once and every request only runs the forward pass. `POST /predict` rejects malformed input with HTTP 400: wrong field type, invalid base64, non-image bytes, too-small images, and oversized payloads. `GET /health` reports service status, model path/version, image size, and the class list. Every successful request is appended to `logs/requests.jsonl` with time, input hash, prediction, label, confidence, latency, mean pixel value, image bytes, and image dimensions.

Tests run with pytest. Preprocessing tests build images in memory, API tests use `TestClient` with real test images, monitoring tests cover PSI and the retraining policy, and the regression test runs the deployed model on the fixed 380-image test split, which is committed under `tests/data/golden` so CI does not need the dataset. The threshold is the baseline test accuracy minus 0.02, i.e. 0.8379; the hardened deployed model scores 0.8789.

For the load test, `locustfile.py` sends base64 payloads from the full golden set, so the traffic distribution matches the test set. `scripts/run_load_test.py` starts uvicorn, runs Locust headless at concurrency `[1, 10, 50, 100]` for 20 s per level, and writes `results/load_test.csv`. `scripts/benchmark_offline.py` measures batch-1 latency locally for the online/offline comparison.

Monitoring builds a training reference from the mean pixel value of 300 training images (`results/reference_stats.json`) and compares recent requests against it with `scipy.stats.ks_2samp` and PSI. Alerts are written to `logs/alerts.jsonl` when `p < 0.01` or `PSI > 0.2`. `scripts/simulate_drift.py` checks a clean batch and a brightness-shifted batch. The retraining policy fires after 3 consecutive drift alerts or an accuracy drop above 5%.

## 3. Results table or plot

### Service and tests

| Item | Result |
|---|---|
| Live deployment | https://trashnet-classifier.onrender.com/ (Render, free plan) |
| Artifact | `models/hardened_mobilenetv3_small.pth` (6.23 MB, noise-augmented) |
| Endpoints | `/health`, `/predict`, `/monitor/drift`, `/monitor/retraining-policy` |
| Test suite | 22 passed (`results/ci_pass.txt`) |
| Regression test | 380 images, accuracy 0.8789 vs threshold 0.8379 -> pass |
| Invalid input | HTTP 400 for bad base64, non-image bytes, tiny images, oversized payloads |

### Offline vs online latency

| Setting | p50 (ms) | p95 (ms) | p99 (ms) | Throughput |
|---|---:|---:|---:|---:|
| Offline batch-1 (100 runs) | 27.70 | 35.81 | 50.78 | 35.5 samples/s |

| Concurrency | Requests | Failures | p50 (ms) | p95 (ms) | p99 (ms) | Throughput (req/s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 262 | 0 | 52 | 100 | 200 | 14.3 |
| 10 | 585 | 0 | 280 | 450 | 630 | 30.2 |
| 50 | 400 | 0 | 2200 | 3200 | 3500 | 20.4 |
| 100 | 347 | 0 | 4400 | 7300 | 7900 | 17.8 |

Offline p50 is 27.7 ms, which meets the 50 ms batch-1 target. Online p50 at one user is 52 ms, so base64 decoding, resizing, JSON serialization, and the threadpool roughly double the latency. Throughput peaks at about 30 req/s with 10 users and then falls at 50 and 100 users while p95/p99 grow to 3.2 s and 7.3 s. The service is CPU-bound: Locust and uvicorn share the same 4 CPU cores, so more concurrent users mainly add queueing, not throughput.

### CI

`.github/workflows/ci.yml` installs CPU-only PyTorch plus the requirements and runs `pytest -q` on every push. The workflow that GitHub actually runs in the monorepo is `.github/workflows/project-ci.yml`. The latest run on commit `6bbf187` (Lab 11 hardened model) passed ([run 51628312115](https://github.com/SaikoDiablo/ML_labs/actions/runs/51628312115)); the original prototype run on commit `15dd82d` also passed ([run 49632607309](https://github.com/SaikoDiablo/ML_labs/actions/runs/49632607309)), and the first attempt failed because `tests/data` was covered by the dataset ignore rule, so the golden images were missing in CI. The ignore file now explicitly un-ignores `tests/data`, and `results/ci_run.json` keeps all three runs.

### Monitoring and drift

| Case | KS p-value | PSI | Alert |
|---|---:|---:|---|
| Clean test batch (200 images) | 0.147 | 0.054 | No |
| Brightened batch (1.8x, 200 images) | 4.39e-108 | 12.51 | Yes |
| Live traffic, last 200 requests | 0.274 | 0.096 | No |

The simulated brightness shift triggered both conditions and was written to `logs/alerts.jsonl`. The live endpoint on the most recent real requests stayed below both thresholds (`results/monitor_endpoints.json`). With three consecutive alerts the policy returns `retrain: true`; with the single alert in the log it returns `retrain: false`.

### Lab 11 hardening update

The Lab 11 corruption test showed Gaussian noise was the worst weakness of the baseline (test accuracy 0.8579 clean, 0.6079 at `sigma=0.05`, 0.3711 at `sigma=0.10`, 0.2421 at `sigma=0.20`). I fine-tuned the baseline for 1 epoch with Gaussian-noise augmentation (`sigma ~ Uniform(0, 0.15)` on 60% of training samples). The hardened model improved clean accuracy to 0.8789 and macro F1 to 0.8705, raised noise `sigma=0.10` accuracy to 0.8237 and `sigma=0.20` to 0.6868, and raised `trash` recall from 0.60 to 0.75; blur radius 2 rose from 0.7763 to 0.8632. Brightness factor 0.5 was essentially unchanged (0.7974 -> 0.7947). Full before/after evidence is in `results/hardening_summary.json`, `results/hardening_corruption.png`, and the lab report at `../lab11/report.md`.

### Technical debt

1. **The regression set and the load-test traffic come from the same 380 test JPEGs.** Lab 11 hardening improved robustness to synthetic noise, but the model is still validated and load-tested only on the dataset's own compressed images, so it may fail on phone photos with different lighting, backgrounds, and framing. Nothing in the pipeline measures that gap, so it stays hidden until real users hit the service.
2. **Model and drift-reference lifecycle is manual.** The checkpoint path, model version string, and `results/reference_stats.json` are fixed files updated by hand; there is no registry or automatic refresh after retraining. Drift monitoring only tracks mean brightness, not the prediction distribution, so a silent accuracy drop would not be caught by the drift check.

### Scope limitation

The model was trained on TrashNet single-item photos, so the service predicts one label per image. A photo that contains several materials at once (for example plastic bottles, metal cans and paper together) is outside the training distribution: the model still returns one of the six classes for the whole image, usually the dominant material, and cannot output several materials at the same time. This was observed during manual testing with a mixed-recycling photo; the upload page now states this limitation.

## 4. Three conclusions
1. **The prototype meets the single-request latency goal but not the size goal.** Offline p50 was 27.7 ms against the 50 ms target, and even the online p50 at one user (52 ms) is close, but the model is still 6.23 MB after the Lab 11 noise-hardening fine-tune, so INT8 quantization is still required before the artifact can hit the 5 MB target. The hardened model did improve clean accuracy from 0.8579 to 0.8789 and noise `sigma=0.10` accuracy from 0.3711 to 0.8237 at the same latency class.
2. **Load behaviour is limited by CPU, not by users.** Throughput peaked around 30 req/s at 10 concurrent users and dropped at 50 and 100, with p99 reaching 7.9 s. Capacity planning has to use the load-test curve, because offline latency understates queueing by more than an order of magnitude.
3. **Tests, CI, and drift monitoring are what make the prototype maintainable.** The golden-set regression test guards the deployed artifact at 0.8789 against a 0.8379 threshold, CI reruns it on every push, and the drift demo showed a clean batch staying quiet (PSI 0.054) while a brightness shift triggered alerts (PSI 12.51). The remaining risks are the narrow image source and the manual model/reference refresh, which is exactly the technical debt to address in the next iteration.
