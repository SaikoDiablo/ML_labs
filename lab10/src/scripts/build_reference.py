import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import load_normalized_images
from src.monitoring import REFERENCE_PATH, build_reference_stats


def main():
    images, _ = load_normalized_images(train=True, limit=2000)
    stats = build_reference_stats(images, num_bins=10)
    REFERENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REFERENCE_PATH, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"Saved reference stats for {stats['num_images']} images to {REFERENCE_PATH}")
    print(f"mean of means: {stats['mean_of_means']:.4f}, std: {stats['std_of_means']:.4f}")


if __name__ == "__main__":
    main()
