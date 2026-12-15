import json
from pathlib import Path

import torch
from PIL import Image

from src.api import DEFAULT_MODEL_PATH, load_model
from src.preprocessing import image_to_tensor
from src.utils import CLASSES

THRESHOLD = 0.8379  # project test accuracy 0.8579 minus 0.02
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / "results"


def test_accuracy_on_fixed_test_set(golden_images):
    model, _ = load_model(DEFAULT_MODEL_PATH)
    correct = 0

    with torch.no_grad():
        for path, label in golden_images:
            img = Image.open(path).convert("RGB")
            pred = int(model(image_to_tensor(img)).argmax(dim=1).item())
            correct += int(CLASSES[pred] == label)

    accuracy = correct / len(golden_images)

    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "regression_metrics.json", "w", encoding="utf-8") as f:
        json.dump({
            "num_images": len(golden_images),
            "accuracy": accuracy,
            "threshold": THRESHOLD,
            "model_path": str(DEFAULT_MODEL_PATH),
            "passed": accuracy >= THRESHOLD,
        }, f, indent=2)

    assert accuracy >= THRESHOLD, f"accuracy {accuracy:.4f} below threshold {THRESHOLD}"
