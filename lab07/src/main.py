import argparse
import copy
import csv
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from models import OversizedCNN, StudentCNN, count_parameters
from utils import set_seed, get_device, get_dataloaders, train_standard, evaluate, measure_latency, save_model_size
from pruning import (make_global_mask, make_layerwise_mask, apply_masks, fine_tune_with_mask,
                     current_sparsity, structured_prune_filters, dense_state_dict_bytes, sparse_state_dict_bytes)
from distill import train_student

SEED = 42
BATCH_SIZE = 128
DATA_ROOT = "./data"
RESULTS_DIR = Path("./results")


def bytes_to_kb(b):
    return b / 1024.0


def bytes_to_mb(b):
    return b / (1024.0 * 1024.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="Fast mode: fewer epochs/batches for quick run")
    args = parser.parse_args()
    fast = args.fast or os.environ.get("LAB_FAST", "0") == "1"

    # Fast mode is for quickly generating Lab 7 artifacts/Lab 8 handoff on CPU.
    # For full graded results, run without --fast.
    if fast:
        baseline_epochs, finetune_epochs, distill_epochs = 2, 1, 3
        max_train_batches = 120  # ~15k samples/epoch on batch 128
        latency_runs, latency_warmup = 30, 5
        print("FAST MODE enabled: reduced epochs/batches for quicker run.")
    else:
        baseline_epochs, finetune_epochs, distill_epochs = 5, 3, 10
        max_train_batches = None
        latency_runs, latency_warmup = 100, 10

    set_seed(SEED)
    device = get_device()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    train_loader, val_loader, test_loader = get_dataloaders(BATCH_SIZE, SEED, DATA_ROOT)

    summary = {"fast_mode": fast}

    # Task 1: oversized baseline (~1M params)
    print("\n=== Task 1: Oversized baseline CNN ===")
    baseline = OversizedCNN().to(device)
    base_params = count_parameters(baseline)
    print(f"Baseline parameters: {base_params:,}")
    train_standard(baseline, train_loader, val_loader, device, epochs=baseline_epochs, lr=1e-3, max_train_batches=max_train_batches)
    base_loss, base_acc = evaluate(baseline, test_loader, device)
    base_latency = measure_latency(baseline, device, batch_size=1, runs=latency_runs, warmup=latency_warmup)
    base_path = RESULTS_DIR / "baseline_cnn.pth"
    base_size = save_model_size(base_path, baseline.state_dict())
    print(f"Baseline test acc: {base_acc:.2f}% | params: {base_params} | size: {bytes_to_mb(base_size):.3f} MB | latency: {base_latency:.3f} ms")

    summary["baseline"] = {
        "accuracy": base_acc, "params": base_params, "size_bytes": base_size,
        "size_mb": bytes_to_mb(base_size), "latency_ms_batch1": base_latency, "test_loss": base_loss
    }

    # Task 2: magnitude pruning (global and per-layer) at sparsity targets
    sparsity_targets = [0.0, 0.25, 0.5, 0.75, 0.9, 0.95]
    pruning_results = {"global": [], "layerwise": []}

    for mode in ["global", "layerwise"]:
        print(f"\n=== Task 2: Magnitude pruning ({mode}) ===")
        for s in sparsity_targets:
            print(f"\n-- sparsity target {s} --")
            model_p = copy.deepcopy(baseline)
            if mode == "global":
                masks = make_global_mask(model_p, s)
            else:
                masks = make_layerwise_mask(model_p, s)
            apply_masks(model_p, masks)
            actual_s = current_sparsity(model_p)
            # fine-tune with mask fixed (even at 0 we do same procedure for consistency)
            fine_tune_with_mask(model_p, masks, train_loader, val_loader, device, epochs=finetune_epochs, lr=5e-4, max_train_batches=max_train_batches)
            _, acc = evaluate(model_p, test_loader, device)
            lat = measure_latency(model_p, device, batch_size=1, runs=latency_runs, warmup=latency_warmup)
            dense_bytes = len(dense_state_dict_bytes(model_p))
            sparse_bytes = len(sparse_state_dict_bytes(model_p))
            row = {
                "target_sparsity": s, "actual_sparsity": actual_s, "accuracy": acc,
                "latency_ms_batch1": lat, "dense_size_bytes": dense_bytes, "sparse_size_bytes": sparse_bytes
            }
            pruning_results[mode].append(row)
            print(f"Result: acc={acc:.2f}% actual_sparsity={actual_s:.3f} dense={bytes_to_kb(dense_bytes):.1f}KB sparse={bytes_to_kb(sparse_bytes):.1f}KB latency={lat:.3f}ms")
            # Save a representative pruned model for Lab 8 handoff
            if mode == "global" and abs(s - 0.5) < 1e-9:
                save_model_size(RESULTS_DIR / "pruned_model.pth", model_p.state_dict())
                print("Saved representative pruned model to results/pruned_model.pth")

    # Structured pruning: remove whole filters by L2 norm at [10%,25%,50%]
    structured_fracs = [0.10, 0.25, 0.50]
    structured_results = []
    print("\n=== Task 2: Structured pruning (filter L2 norm) ===")
    for frac in structured_fracs:
        print(f"\n-- prune {int(frac*100)}% filters --")
        model_s = structured_prune_filters(baseline, frac)
        actual_s = current_sparsity(model_s)
        # fine-tune
        train_standard(model_s, train_loader, val_loader, device, epochs=finetune_epochs, lr=5e-4, max_train_batches=max_train_batches)
        _, acc = evaluate(model_s, test_loader, device)
        lat = measure_latency(model_s, device, batch_size=1, runs=latency_runs, warmup=latency_warmup)
        row = {"prune_fraction": frac, "actual_sparsity": actual_s, "accuracy": acc, "latency_ms_batch1": lat}
        structured_results.append(row)
        print(f"Result: acc={acc:.2f}% actual_sparsity={actual_s:.3f} latency={lat:.3f}ms")

    summary["magnitude_pruning"] = pruning_results
    summary["structured_pruning"] = structured_results

    # Task 2 plots: accuracy vs sparsity
    plt.figure(figsize=(7, 5))
    for mode, label in [("global", "Magnitude (global)"), ("layerwise", "Magnitude (per-layer)")]:
        xs = [r["actual_sparsity"] for r in pruning_results[mode]]
        ys = [r["accuracy"] for r in pruning_results[mode]]
        plt.plot(xs, ys, marker="o", label=label)
    plt.xlabel("Actual sparsity (fraction of zero weights)")
    plt.ylabel("Test accuracy (%)")
    plt.title("Accuracy vs Sparsity: Magnitude Pruning")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "magnitude_pruning_accuracy_vs_sparsity.png", dpi=200)
    plt.close()

    plt.figure(figsize=(7, 5))
    xs = [r["actual_sparsity"] for r in structured_results]
    ys = [r["accuracy"] for r in structured_results]
    plt.plot(xs, ys, marker="o", color="tab:green", label="Structured (filter L2)")
    plt.xlabel("Actual sparsity (fraction of zero weights)")
    plt.ylabel("Test accuracy (%)")
    plt.title("Accuracy vs Sparsity: Structured Pruning")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "structured_pruning_accuracy_vs_sparsity.png", dpi=200)
    plt.close()

    # Task 3: latency and dense vs sparse on-disk size comparison (use global pruning results)
    # Pick representative sparsities
    task3 = {
        "explanation": (
            "Unstructured (magnitude) pruning sets individual weights to zero but keeps the tensor shapes and "
            "dense storage/computation layout unchanged. Standard dense CPU kernels (and many GPU kernels) still "
            "perform the same multiply-accumulate operations over all elements, so latency usually does not improve "
            "without specialized sparse kernels/hardware. On-disk size can shrink if weights are saved in a sparse "
            "format (e.g. COO/CSR) or compressed, but the in-memory/dense .pth and runtime compute often remain the same."
        ),
        "dense_vs_sparse_examples": pruning_results["global"]
    }
    summary["task3_latency_size"] = task3

    # Task 4: Distillation
    print("\n=== Task 4: Knowledge distillation ===")
    teacher = copy.deepcopy(baseline)
    teacher.eval()

    # Student without teacher
    student_plain = StudentCNN().to(device)
    student_plain_params = count_parameters(student_plain)
    print(f"Student parameters: {student_plain_params:,}")
    train_student(student_plain, train_loader, val_loader, device, teacher=None, epochs=distill_epochs, lr=1e-3, max_train_batches=max_train_batches)
    _, plain_acc = evaluate(student_plain, test_loader, device)
    plain_lat = measure_latency(student_plain, device, batch_size=1, runs=latency_runs, warmup=latency_warmup)
    plain_size = save_model_size(RESULTS_DIR / "student_plain.pth", student_plain.state_dict())

    # Student with teacher (distillation)
    student_distill = StudentCNN().to(device)
    train_student(student_distill, train_loader, val_loader, device, teacher=teacher, epochs=distill_epochs, lr=1e-3, T=4.0, alpha=0.5, max_train_batches=max_train_batches)
    _, distill_acc = evaluate(student_distill, test_loader, device)
    distill_lat = measure_latency(student_distill, device, batch_size=1, runs=latency_runs, warmup=latency_warmup)
    distill_size = save_model_size(RESULTS_DIR / "student_distilled.pth", student_distill.state_dict())

    summary["distillation"] = {
        "teacher": {"accuracy": base_acc, "params": base_params, "size_mb": bytes_to_mb(base_size), "latency_ms_batch1": base_latency},
        "student_plain": {"accuracy": plain_acc, "params": student_plain_params, "size_mb": bytes_to_mb(plain_size), "latency_ms_batch1": plain_lat},
        "student_distilled": {"accuracy": distill_acc, "params": student_plain_params, "size_mb": bytes_to_mb(distill_size), "latency_ms_batch1": distill_lat},
        "config": {"T": 4.0, "alpha": 0.5, "epochs": distill_epochs}
    }

    # Task 5: summary table organized by Ch.9 efficiency pillars (data, model, compute, energy)
    # Energy not directly measured without codecarbon hardware integration; provide qualitative/estimated note.
    efficiency_table = [
        {"pillar": "Data", "baseline": "Fashion-MNIST (55k train), standard preprocessing", "pruned": "Same data; fine-tune 3 epochs with fixed mask after pruning", "distilled": "Same data; student trained with teacher soft targets (T=4, alpha=0.5)"},
        {"pillar": "Model", "baseline": f"{base_params:,} params, {bytes_to_mb(base_size):.2f} MB, acc {base_acc:.2f}%", "pruned": f"Up to {0.95*100:.0f}% target sparsity (global/layerwise) or 10-50% filter pruning; size/acc vary (see curves)", "distilled": f"{student_plain_params:,} params, {bytes_to_mb(distill_size):.2f} MB, acc {distill_acc:.2f}% (distilled) vs {plain_acc:.2f}% (plain)"},
        {"pillar": "Compute", "baseline": f"Latency {base_latency:.3f} ms (batch 1), dense ops", "pruned": "Unstructured sparsity rarely speeds dense CPU kernels (latency ~similar); structured zeros can help only with specialized support", "distilled": f"Latency {distill_lat:.3f} ms (batch 1), much fewer params/ops than teacher"},
        {"pillar": "Energy", "baseline": "Highest compute footprint (largest model)", "pruned": "Potential savings if sparse/structured kernels used; on dense CPU energy/latency often unchanged", "distilled": "Lower inference compute/energy due to compact student model (smallest latency/size among learned models)"}
    ]
    summary["efficiency_pillars"] = efficiency_table

    # Save outputs
    with open(RESULTS_DIR / "lab7_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # CSVs for graded evidence
    def write_csv(path, rows, fieldnames):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k) for k in fieldnames})

    write_csv(RESULTS_DIR / "magnitude_global.csv", pruning_results["global"], ["target_sparsity","actual_sparsity","accuracy","latency_ms_batch1","dense_size_bytes","sparse_size_bytes"])
    write_csv(RESULTS_DIR / "magnitude_layerwise.csv", pruning_results["layerwise"], ["target_sparsity","actual_sparsity","accuracy","latency_ms_batch1","dense_size_bytes","sparse_size_bytes"])
    write_csv(RESULTS_DIR / "structured_pruning.csv", structured_results, ["prune_fraction","actual_sparsity","accuracy","latency_ms_batch1"])

    with open(RESULTS_DIR / "efficiency_pillars.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["pillar","baseline","pruned","distilled"])
        w.writeheader()
        for r in efficiency_table:
            w.writerow(r)

    print("\nSaved results to", RESULTS_DIR.resolve())
    print(json.dumps({
        "baseline_acc": base_acc, "baseline_params": base_params,
        "student_plain_acc": plain_acc, "student_distilled_acc": distill_acc, "student_params": student_plain_params
    }, indent=2))


if __name__ == "__main__":
    main()
