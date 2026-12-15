"""Build the drift reference from a sample of the training images."""

import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.monitoring import REFERENCE_PATH, build_reference_stats

SAMPLE_SIZE = 300
SEED = 42


def main():
    with open(PROJECT_ROOT / "results" / "split.json", "r", encoding="utf-8") as f:
        split = json.load(f)

    paths = [item["path"] for item in split["train"]]
    rng = random.Random(SEED)
    rng.shuffle(paths)
    paths = paths[:SAMPLE_SIZE]

    means = []
    for path in paths:
        img = Image.open(path).convert("RGB")
        means.append(np.asarray(img, dtype=np.float32).mean() / 255.0)

    stats = build_reference_stats(means)
    REFERENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REFERENCE_PATH, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(f"Saved reference stats for {stats['num_images']} images to {REFERENCE_PATH}")
    print(f"mean pixel: {stats['mean_of_means']:.4f}, std: {stats['std_of_means']:.4f}")


if __name__ == "__main__":
    main()
