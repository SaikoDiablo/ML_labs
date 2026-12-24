import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

TITLES = {
    "noise": "Gaussian noise (sigma)",
    "blur": "Gaussian blur (radius)",
    "brightness": "Brightness factor",
}


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    base = read_csv(RESULTS_DIR / "project_baseline_corruption.csv")
    hard = read_csv(RESULTS_DIR / "project_hardened_corruption.csv")
    base_slices = json.loads((RESULTS_DIR / "project_baseline_error_slices.json").read_text(encoding="utf-8"))
    hard_slices = json.loads((RESULTS_DIR / "project_hardened_error_slices.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    summary = {"corruption": {}, "per_class_recall": {}}
    for ax, family in zip(axes, TITLES):
        b_pts = [r for r in base if r["corruption"] == family]
        h_pts = [r for r in hard if r["corruption"] == family]
        b_map = {float(r["value"]): float(r["accuracy"]) for r in b_pts}
        h_map = {float(r["value"]): float(r["accuracy"]) for r in h_pts}
        values = sorted(b_map)
        ax.plot(values, [b_map[v] * 100 for v in values], "o-", linewidth=2, label="Baseline")
        ax.plot(values, [h_map[v] * 100 for v in values], "s-", linewidth=2, label="Hardened (noise aug)")
        ax.set_title(TITLES[family])
        ax.set_xlabel("severity")
        ax.set_ylim(0, 100)
        ax.grid(alpha=0.3)
        if family == "noise":
            ax.set_ylabel("Test accuracy (%)")
            ax.legend()
        summary["corruption"][family] = [
            {
                "value": v,
                "baseline": b_map[v],
                "hardened": h_map[v],
                "delta_pp": 100 * (h_map[v] - b_map[v]),
            }
            for v in values
        ]

    fig.suptitle("TrashNet test accuracy under corruptions: baseline vs hardened model")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "project_hardening.png", dpi=150)
    plt.close(fig)

    summary["clean_accuracy"] = {
        "baseline": base_slices["overall_accuracy"],
        "hardened": hard_slices["overall_accuracy"],
        "delta_pp": 100 * (hard_slices["overall_accuracy"] - base_slices["overall_accuracy"]),
    }
    for cls in base_slices["per_class"]:
        summary["per_class_recall"][cls] = {
            "baseline": base_slices["per_class"][cls]["recall"],
            "hardened": hard_slices["per_class"][cls]["recall"],
        }
    summary["brightness_quartiles"] = [
        {
            "slice": b["slice"],
            "range": b["brightness_range"],
            "baseline": b["accuracy"],
            "hardened": h["accuracy"],
        }
        for b, h in zip(base_slices["brightness_slices"], hard_slices["brightness_slices"])
    ]
    summary["macro_f1_approx"] = {
        "baseline": sum(v["f1"] for v in base_slices["per_class"].values()) / len(base_slices["per_class"]),
        "hardened": sum(v["f1"] for v in hard_slices["per_class"].values()) / len(hard_slices["per_class"]),
    }
    with open(RESULTS_DIR / "project_hardening_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print("saved results/project_hardening.png and project_hardening_summary.json")


if __name__ == "__main__":
    main()
