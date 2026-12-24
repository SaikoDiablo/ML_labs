import argparse
import csv
import json
import time
from pathlib import Path

import torch

from data import BASELINE_MODEL, load_raw_split
from fgsm import accuracy, fgsm_perturb
from model import OversizedCNN

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
EPSILONS = [0.0, 0.01, 0.02, 0.05, 0.1]


def load_baseline():
    model = OversizedCNN()
    state = torch.load(BASELINE_MODEL, map_location="cpu")
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=2000)
    args = parser.parse_args()

    torch.manual_seed(42)
    torch.set_num_threads(4)
    RESULTS_DIR.mkdir(exist_ok=True)
    images, labels = load_raw_split(train=False)
    images = images[:args.limit]
    labels = labels[:args.limit]
    model = load_baseline()
    print(f"FGSM baseline on {len(images)} test images", flush=True)

    rows = []
    for eps in EPSILONS:
        t0 = time.time()
        if eps == 0.0:
            acc = accuracy(model, images, labels)
        else:
            adv = fgsm_perturb(model, images, labels, eps)
            acc = accuracy(model, adv, labels)
        row = {"model": "baseline", "epsilon": eps, "accuracy": acc, "n_test": len(images)}
        rows.append(row)
        print(f"baseline eps={eps}: acc {acc:.4f} [{time.time() - t0:.1f}s]", flush=True)

    with open(RESULTS_DIR / "fgsm_baseline.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "model": "Lab 8 baseline FP32 (OversizedCNN)",
        "seed": 42,
        "test_images": len(images),
        "eval_note": "first N Fashion-MNIST test images (CPU budget), same subset for baseline and adversarial model",
        "epsilons": EPSILONS,
        "rows": rows,
    }
    with open(RESULTS_DIR / "fgsm_baseline.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("saved results/fgsm_baseline.csv and .json")


if __name__ == "__main__":
    main()
