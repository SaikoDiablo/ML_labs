import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import load_normalized_images
from src.monitoring import (
    ALERTS_LOG,
    REQUESTS_LOG,
    check_drift,
    input_hash,
    log_request,
    retraining_decision,
)

RESULTS = ROOT / "results"


def run_case(name, images, drift_history):
    result = check_drift(images)
    for img in images[:20]:
        log_request({
            "time": 0.0,
            "input_hash": input_hash(img),
            "prediction": -1,
            "label": "simulated",
            "confidence": 0.0,
            "latency_ms": 0.0,
            "mean_input": float(np.asarray(img, dtype=np.float32).mean()),
            "simulated": name,
        })
    policy = retraining_decision(drift_history, accuracy_drop=0.0)
    return {"case": name, "drift": result, "retraining_policy": policy}


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)

    images, _ = load_normalized_images(train=False, limit=200)

    # Baseline: real test images, should not alert.
    baseline = run_case("baseline", images, [{"drift": False}])

    # Simulate drift by shifting pixel intensities.
    shifted = np.clip(images + 0.60, -3.0, 3.0)
    drift = run_case("shifted_plus_0.60", shifted, [{"drift": False}])

    # Three consecutive drift alerts trigger retraining.
    history = [{"drift": True}, {"drift": True}, {"drift": True}]
    policy = retraining_decision(history, accuracy_drop=0.0)

    out = {
        "baseline": baseline,
        "shifted": drift,
        "three_consecutive_alerts_policy": policy,
        "requests_log": str(REQUESTS_LOG),
        "alerts_log": str(ALERTS_LOG),
    }
    with open(RESULTS / "drift_demo.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    for key in ["baseline", "shifted"]:
        d = out[key]["drift"]
        print(f"{key}: drift={d['drift']} ks_p={d['ks_p_value']} psi={d['psi']:.4f} reasons={d['reasons']}")
    print("retraining after 3 consecutive alerts:", policy)


if __name__ == "__main__":
    main()
