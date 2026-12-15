"""Demonstrate the drift detector on clean and brightened test images."""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.monitoring import (
    REQUESTS_LOG,
    ALERTS_LOG,
    check_drift,
    log_request,
    retraining_decision,
)

RESULTS = PROJECT_ROOT / "results"
SAMPLE_SIZE = 200


def mean_pixel(img):
    return float(np.asarray(img, dtype=np.float32).mean() / 255.0)


def log_batch(name, means):
    for value in means:
        log_request({
            "time": 0.0,
            "input_hash": "simulated",
            "prediction": -1,
            "label": "simulated",
            "confidence": 0.0,
            "latency_ms": 0.0,
            "mean_pixel": value,
            "simulated": name,
        })


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(PROJECT_ROOT / "results" / "split.json", "r", encoding="utf-8") as f:
        split = json.load(f)

    paths = [item["path"] for item in split["test"]][:SAMPLE_SIZE]
    images = [Image.open(p).convert("RGB") for p in paths]

    clean_means = [mean_pixel(img) for img in images]
    baseline = check_drift(clean_means)
    log_batch("baseline", clean_means)

    bright = [ImageEnhance.Brightness(img).enhance(1.8) for img in images]
    bright_means = [mean_pixel(img) for img in bright]
    shifted = check_drift(bright_means)
    log_batch("brightened_1.8x", bright_means)

    policy = retraining_decision(
        [{"drift": True}, {"drift": True}, {"drift": True}],
        accuracy_drop=0.0,
    )

    out = {
        "baseline": baseline,
        "brightened": shifted,
        "three_consecutive_alerts_policy": policy,
        "requests_log": str(REQUESTS_LOG),
        "alerts_log": str(ALERTS_LOG),
    }
    with open(RESULTS / "drift_demo.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    for key in ["baseline", "brightened"]:
        d = out[key]
        print(f"{key}: drift={d['drift']} ks_p={d['ks_p_value']} psi={d['psi']:.4f} reasons={d['reasons']}")
    print("retraining after 3 alerts:", policy)


if __name__ == "__main__":
    main()
