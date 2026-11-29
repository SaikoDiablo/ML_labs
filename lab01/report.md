## 1. Goal
The goal of this lab was to set up a reproducible Python environment with pinned dependencies, train baseline models on the Breast Cancer Wisconsin dataset, measure system-level performance metrics, and assess whether each model fits the resource constraints of Cloud, Edge, Mobile, and TinyML deployment targets.

## 2. Method
The experiment was run in a Python 3.11.8 virtual environment with the packages specified in `requirements.txt`. To make results reproducible, I fixed the random seed to 42 in `random`, `numpy`, and `torch`. The dataset was loaded with `load_breast_cancer` and split into 70% training and 30% test data using stratified sampling. I trained two baseline models: `LogisticRegression(max_iter=1000, random_state=42)` and `RandomForestClassifier(n_estimators=100, random_state=42)`. For both models, I recorded test accuracy, training time as the median of 5 runs after 1 warm-up, single-sample inference latency as the median of 100 runs, serialized model size in bytes/KB using `joblib.dump`, and peak RAM usage during execution.

## 3. Results table or plot

### Baseline Accuracy

| Model | Test Accuracy |
|---|---:|
| LogisticRegression | 0.9474 |
| RandomForest | 0.9357 |

### System Metrics

| Model | Accuracy | Train Time (s) | Inference Latency (ms) | Size (Bytes) | Size (KB) | Peak Memory (MB) |
|---|---:|---:|---:|---:|---:|---:|
| LogisticRegression | 0.9474 | 0.69250 | 0.0708 | 1055 | 1.03 | 267.73 |
| RandomForest | 0.9357 | 0.21219 | 3.5399 | 290889 | 284.07 | 268.98 |

### Resource Budgets

| Platform | Constraints | Logistic Regression | Random Forest | Notes |
|---|---|---|---|---|
| Cloud | RAM >= 1 GB, Latency <= 100 ms, Size <= 500 MB | Yes | Yes | Both models are well within Cloud limits. |
| Edge | RAM 256-1024 MB, Latency <= 50 ms, Size <= 50 MB | Yes | Yes | Both satisfy Edge latency and size requirements. |
| Mobile | RAM 64-256 MB, Latency <= 20 ms, Size <= 10 MB | Yes | Yes | Both models remain within Mobile constraints. |
| TinyML | RAM <= 256 KB, Latency <= 10 ms, Size <= 100 KB | Yes | No | Logistic Regression fits, but Random Forest exceeds the 100 KB storage limit. |

## 4. Three conclusions
1. Logistic Regression achieved slightly higher test accuracy (0.9474 vs 0.9357) and much lower single-sample inference latency (0.0708 ms vs 3.5399 ms), making it the more efficient model for prediction.
2. Random Forest trained faster in this measurement, but its serialized size was substantially larger (284.07 KB vs 1.03 KB) because storing an ensemble of 100 trees requires far more space than a single linear model.
3. Both models can be deployed on Cloud, Edge, and Mobile targets under the given budgets; however, only Logistic Regression is suitable for TinyML, since Random Forest’s 284.07 KB model size exceeds the 100 KB limit.
