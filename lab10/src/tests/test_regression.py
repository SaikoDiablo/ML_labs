import json
from pathlib import Path

import numpy as np
import torch

from src.app import DEFAULT_MODEL_PATH, load_model

THRESHOLD = 0.9057  # Lab 8 baseline accuracy 92.57% minus 0.02
RESULTS = Path(__file__).resolve().parents[2] / "results"


def test_accuracy_on_fixed_1000_test_images(test_images):
    images, labels = test_images
    assert images.shape == (1000, 784)

    model = load_model(DEFAULT_MODEL_PATH)
    x = torch.from_numpy(images.reshape(-1, 1, 28, 28))

    preds = []
    with torch.no_grad():
        for i in range(0, len(x), 128):
            out = model(x[i:i + 128])
            preds.extend(out.argmax(dim=1).tolist())

    preds = np.asarray(preds)
    accuracy = float((preds == labels).mean())

    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "regression_metrics.json", "w", encoding="utf-8") as f:
        json.dump({
            "num_images": int(len(labels)),
            "accuracy": accuracy,
            "threshold": THRESHOLD,
            "model_path": str(DEFAULT_MODEL_PATH),
            "passed": accuracy >= THRESHOLD,
        }, f, indent=2)

    assert accuracy >= THRESHOLD, f"accuracy {accuracy:.4f} below threshold {THRESHOLD}"
