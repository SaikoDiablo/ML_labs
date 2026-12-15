"""Offline batch-1 latency of the deployed model for the online/offline comparison."""

import json
import statistics
import sys
import time
from pathlib import Path

import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.api import DEFAULT_MODEL_PATH, load_model
from src.preprocessing import image_to_tensor

WARMUP = 10
RUNS = 100


def main():
    model, _ = load_model(DEFAULT_MODEL_PATH)
    img_path = sorted((PROJECT_ROOT / "tests" / "data" / "golden").glob("*.jpg"))[0]
    x = image_to_tensor(Image.open(img_path).convert("RGB"))

    with torch.no_grad():
        for _ in range(WARMUP):
            model(x)

        samples = []
        for _ in range(RUNS):
            start = time.perf_counter()
            out = model(x)
            out.argmax(dim=1)
            samples.append((time.perf_counter() - start) * 1000.0)

    samples.sort()
    mean = statistics.fmean(samples)
    result = {
        "runs": RUNS,
        "warmup": WARMUP,
        "batch_size": 1,
        "p50_ms": statistics.median(samples),
        "p95_ms": samples[int(0.95 * len(samples)) - 1],
        "p99_ms": samples[int(0.99 * len(samples)) - 1],
        "mean_ms": mean,
        "throughput_samples_per_s": 1000.0 / mean,
        "model_size_mb": DEFAULT_MODEL_PATH.stat().st_size / 1e6,
        "model_path": str(DEFAULT_MODEL_PATH),
    }
    with open(PROJECT_ROOT / "results" / "benchmark_offline.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"p50 {result['p50_ms']:.2f} ms, p95 {result['p95_ms']:.2f} ms, "
          f"p99 {result['p99_ms']:.2f} ms, {result['throughput_samples_per_s']:.1f} samples/s, "
          f"model {result['model_size_mb']:.2f} MB")


if __name__ == "__main__":
    main()
