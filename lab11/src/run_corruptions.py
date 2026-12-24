import csv
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from corruptions import evaluate_with_corruption
from data import BASELINE_MODEL, load_raw_split
from model import OversizedCNN

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

GRID = {
    "noise": [0.0, 0.05, 0.1, 0.2],
    "blur": [0, 1, 2],
    "brightness": [0.5, 0.75, 1.0, 1.25, 1.5],
}


def main():
    torch.manual_seed(42)
    torch.set_num_threads(4)
    RESULTS_DIR.mkdir(exist_ok=True)

    images, labels = load_raw_split(train=False)
    print("test images:", len(images))

    model = OversizedCNN()
    state = torch.load(BASELINE_MODEL, map_location="cpu")
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)
    model.eval()

    rows = []
    clean_acc = evaluate_with_corruption(model, images, labels, "clean", 0.0)
    print(f"clean accuracy {clean_acc:.4f}")

    for corruption, values in GRID.items():
        for value in values:
            t0 = time.time()
            if corruption == "brightness" and value == 1.0:
                acc = clean_acc
            elif corruption == "noise" and value == 0.0:
                acc = clean_acc
            elif corruption == "blur" and value == 0:
                acc = clean_acc
            else:
                acc = evaluate_with_corruption(model, images, labels, corruption, value)
            row = {
                "corruption": corruption,
                "value": value,
                "accuracy": acc,
                "accuracy_drop": clean_acc - acc,
                "n_test": len(images),
                "seconds": round(time.time() - t0, 1),
            }
            rows.append(row)
            print(f"{corruption} {value}: acc {acc:.4f} (drop {clean_acc - acc:.4f}) [{row['seconds']}s]", flush=True)

    with open(RESULTS_DIR / "corruption_robustness.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "model": "Lab 8 baseline FP32 (OversizedCNN)",
        "model_path": str(BASELINE_MODEL),
        "seed": 42,
        "test_images": len(images),
        "clean_accuracy": clean_acc,
        "rows": rows,
    }
    with open(RESULTS_DIR / "corruption_robustness.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    titles = {
        "noise": "Gaussian noise (sigma)",
        "blur": "Gaussian blur (radius)",
        "brightness": "Brightness factor",
    }
    for ax, corruption in zip(axes, GRID):
        pts = [r for r in rows if r["corruption"] == corruption]
        xs = [r["value"] for r in pts]
        ys = [r["accuracy"] * 100 for r in pts]
        ax.plot(xs, ys, marker="o", linewidth=2)
        for x, y in zip(xs, ys):
            ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
        ax.set_title(titles[corruption])
        ax.set_xlabel("severity")
        ax.set_ylim(0, 100)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Test accuracy (%)")
    fig.suptitle("Fashion-MNIST baseline accuracy under test-time corruptions")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "corruption_robustness.png", dpi=150)
    plt.close(fig)
    print("saved results/corruption_robustness.csv, .json, .png")


if __name__ == "__main__":
    main()
