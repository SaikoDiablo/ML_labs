import copy
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from models import OversizedCNN, StudentCNN
from utils import set_seed, get_device, get_dataloaders, calibration_loader, evaluate, measure_latency, save_state, model_size_bytes
from manual_quant import run_manual_quantization
from ptq import get_quant_backend, apply_dynamic_quantization, apply_static_quantization
from onnx_utils import export_to_onnx, validate_onnx, onnx_latency

SEED = 42
BATCH_SIZE = 128
RESULTS = Path("./results")
LAB7_RESULTS = Path("../lab7/results")
DATA_ROOT = "./data"


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fieldnames})


def try_load_state(model, path: Path):
    if path.exists():
        model.load_state_dict(torch.load(path, map_location="cpu"))
        print(f"Loaded {path}")
        return True
    print(f"Missing {path} - using current model weights")
    return False


def quick_train(model, train_loader, val_loader, device, epochs=3, lr=1e-3):
    import torch.nn as nn
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    for ep in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
        _, va = evaluate(model, val_loader, device)
        print(f"  quick train {ep}/{epochs} val acc {va:.2f}%")


def summarize_model(name, model, test_loader, device, size_path=None):
    loss, acc = evaluate(model, device=device, loader=test_loader) if False else None
    # evaluate expects (model, loader, device)
    loss, acc = evaluate(model, test_loader, device)
    lat = measure_latency(model, device, batch_size=1, runs=100, warmup=10)
    size_bytes = model_size_bytes(size_path) if size_path and Path(size_path).exists() else None
    params = sum(p.numel() for p in model.parameters())
    return {"name": name, "accuracy": acc, "loss": loss, "latency_ms_batch1": lat, "size_bytes": size_bytes, "params": params}


def main():
    set_seed(SEED)
    device = get_device()
    print("Device:", device)
    RESULTS.mkdir(parents=True, exist_ok=True)

    train_set, train_loader, val_loader, test_loader = get_dataloaders(BATCH_SIZE, SEED, DATA_ROOT)
    calib = calibration_loader(train_set, n=500, seed=SEED, batch_size=32)

    # ===== Prepare base models (from Lab 7 if available) =====
    baseline = OversizedCNN()
    loaded_base = try_load_state(baseline, LAB7_RESULTS / "baseline_cnn.pth")
    if not loaded_base:
        print("Training fallback baseline (short)...")
        quick_train(baseline, train_loader, val_loader, device, epochs=3)

    student_plain = StudentCNN()
    try_load_state(student_plain, LAB7_RESULTS / "student_plain.pth")

    student_distilled = StudentCNN()
    loaded_distill = try_load_state(student_distilled, LAB7_RESULTS / "student_distilled.pth")
    if not loaded_distill:
        print("Distilled student not found; training quick fallback student...")
        quick_train(student_distilled, train_loader, val_loader, device, epochs=3)

    # Pruned model: use baseline with simple global magnitude mask as fallback/pruned representative
    pruned = copy.deepcopy(baseline)
    # load if a pruned model was saved; otherwise create a quick 50% global magnitude pruned+finetuned model
    pruned_path = LAB7_RESULTS / "pruned_model.pth"
    if not try_load_state(pruned, pruned_path):
        print("Creating fallback pruned model (50% global magnitude, 1 finetune epoch)...")
        with torch.no_grad():
            all_w = torch.cat([p.abs().flatten() for n, p in pruned.named_parameters() if p.ndim >= 2 and "weight" in n])
            k = int(0.5 * all_w.numel())
            thresh = torch.kthvalue(all_w.cpu(), max(k, 1)).values.item()
            for n, p in pruned.named_parameters():
                if p.ndim >= 2 and "weight" in n:
                    p.mul_((p.abs() > thresh).float())
        quick_train(pruned, train_loader, val_loader, device, epochs=1)

    # ===== Task 1: Manual quantization =====
    print("\n=== Task 1: Manual quantization ===")
    tensor_name, manual_rows = run_manual_quantization(baseline.cpu(), tensor_name=None)
    print("Quantized tensor:", tensor_name)
    for r in manual_rows:
        print(r)
    write_csv(RESULTS / "manual_quantization.csv", manual_rows,
              ["tensor","bits","per_tensor_mse","per_tensor_scale","per_channel_mse","per_channel_scale_mean","per_channel_scale_std"])

    # ===== Task 2: Dynamic PTQ =====
    print("\n=== Task 2: Dynamic PTQ ===")
    backend = get_quant_backend()
    supported_engines = list(getattr(torch.backends.quantized, "supported_engines", []))
    print("Supported quantized engines:", supported_engines)
    print("Selected quantization backend:", backend)
    dyn_model = dyn_acc = dyn_loss = dyn_lat = dyn_size = None
    if backend == "none":
        print("No quantized engine supported in this PyTorch build; skipping dynamic/static PTQ.")
    else:
        try:
            torch.backends.quantized.engine = backend
        except Exception as e:
            print(f"Could not set quantized engine {backend}: {e}")
            if supported_engines:
                backend = supported_engines[0]
                print(f"Falling back to {backend}")
                torch.backends.quantized.engine = backend
            else:
                backend = "none"
        if backend != "none":
            try:
                dyn_model = apply_dynamic_quantization(baseline)
                dyn_path = RESULTS / "baseline_dynamic_quantized.pth"
                torch.save(dyn_model.state_dict(), dyn_path)
                dyn_loss, dyn_acc = evaluate(dyn_model, test_loader, torch.device("cpu"))
                dyn_lat = measure_latency(dyn_model, torch.device("cpu"), batch_size=1, runs=100, warmup=10)
                dyn_size = model_size_bytes(dyn_path)
                print(f"Dynamic quant: acc {dyn_acc:.2f}% loss {dyn_loss:.4f} size {dyn_size/1024/1024:.3f}MB latency {dyn_lat:.3f}ms")
            except Exception as e:
                print("Dynamic quantization failed:", e)
                dyn_model = dyn_acc = dyn_loss = dyn_lat = dyn_size = None

    # ===== Task 3: Static PTQ =====
    print("\n=== Task 3: Static PTQ ===")
    static_model = st_acc = st_loss = st_lat = st_size = used_backend = None
    if backend == "none":
        print("No quantized engine supported; skipping static PTQ.")
    else:
        try:
            static_model, used_backend = apply_static_quantization(baseline, calib)
            static_path = RESULTS / "baseline_static_quantized.pth"
            torch.save(static_model.state_dict(), static_path)
            st_loss, st_acc = evaluate(static_model, test_loader, torch.device("cpu"))
            st_lat = measure_latency(static_model, torch.device("cpu"), batch_size=1, runs=100, warmup=10)
            st_size = model_size_bytes(static_path)
            print(f"Static quant: acc {st_acc:.2f}% loss {st_loss:.4f} size {st_size/1024/1024:.3f}MB latency {st_lat:.3f}ms backend {used_backend}")
        except Exception as e:
            print("Static quantization failed:", e)
            static_model, st_acc, st_loss, st_lat, st_size, used_backend = None, None, None, None, None, backend

    # ===== Task 4: ONNX export and validation =====
    print("\n=== Task 4: ONNX export and validation ===")
    onnx_path = RESULTS / "baseline.onnx"
    export_to_onnx(baseline.cpu(), onnx_path)
    val = validate_onnx(baseline.cpu(), onnx_path, atol=1e-4)
    ort_lat = onnx_latency(onnx_path)
    print("ONNX validation:", val)
    print("ONNX Runtime latency ms:", ort_lat)

    # ===== Task 5: Combine pruned/distilled with quantization and compare =====
    print("\n=== Task 5: Variant comparison ===")
    variants = []

    # baseline
    base_path = RESULTS / "baseline_fp32.pth"
    save_state(baseline.cpu(), base_path)
    b_loss, b_acc = evaluate(baseline, test_loader, torch.device("cpu"))
    b_lat = measure_latency(baseline, torch.device("cpu"))
    variants.append({"variant":"baseline_fp32","accuracy":b_acc,"latency_ms_batch1":b_lat,"size_mb":model_size_bytes(base_path)/1024/1024,"notes":"fp32 baseline"})

    # pruned fp32
    pruned_path_out = RESULTS / "pruned_fp32.pth"; save_state(pruned.cpu(), pruned_path_out)
    p_loss, p_acc = evaluate(pruned, test_loader, torch.device("cpu"))
    p_lat = measure_latency(pruned, torch.device("cpu"))
    variants.append({"variant":"pruned_fp32","accuracy":p_acc,"latency_ms_batch1":p_lat,"size_mb":model_size_bytes(pruned_path_out)/1024/1024,"notes":"pruned from Lab 7/fallback"})

    # distilled fp32
    dist_path_out = RESULTS / "distilled_fp32.pth"; save_state(student_distilled.cpu(), dist_path_out)
    d_loss, d_acc = evaluate(student_distilled, test_loader, torch.device("cpu"))
    d_lat = measure_latency(student_distilled, torch.device("cpu"))
    variants.append({"variant":"distilled_fp32","accuracy":d_acc,"latency_ms_batch1":d_lat,"size_mb":model_size_bytes(dist_path_out)/1024/1024,"notes":"distilled student"})

    # dynamic quant baseline
    if dyn_model is not None:
        variants.append({"variant":"dynamic_quant_baseline","accuracy":dyn_acc,"latency_ms_batch1":dyn_lat,"size_mb":dyn_size/1024/1024,"notes":f"dynamic PTQ, backend={backend}"})

    # static quant baseline
    if static_model is not None:
        variants.append({"variant":"static_quant_baseline","accuracy":st_acc,"latency_ms_batch1":st_lat,"size_mb":st_size/1024/1024,"notes":f"static PTQ, backend={used_backend}, calib=500"})

    # pruned + dynamic quant
    try:
        pruned_dyn = apply_dynamic_quantization(pruned)
        pd_path = RESULTS / "pruned_dynamic.pth"; torch.save(pruned_dyn.state_dict(), pd_path)
        pd_loss, pd_acc = evaluate(pruned_dyn, test_loader, torch.device("cpu"))
        pd_lat = measure_latency(pruned_dyn, torch.device("cpu"))
        variants.append({"variant":"pruned_plus_dynamic_quant","accuracy":pd_acc,"latency_ms_batch1":pd_lat,"size_mb":model_size_bytes(pd_path)/1024/1024,"notes":"pruned + dynamic PTQ"})
    except Exception as e:
        print("pruned+dynamic failed:", e)

    # distilled + dynamic quant
    try:
        dist_dyn = apply_dynamic_quantization(student_distilled)
        dd_path = RESULTS / "distilled_dynamic.pth"; torch.save(dist_dyn.state_dict(), dd_path)
        dd_loss, dd_acc = evaluate(dist_dyn, test_loader, torch.device("cpu"))
        dd_lat = measure_latency(dist_dyn, torch.device("cpu"))
        variants.append({"variant":"distilled_plus_dynamic_quant","accuracy":dd_acc,"latency_ms_batch1":dd_lat,"size_mb":model_size_bytes(dd_path)/1024/1024,"notes":"distilled + dynamic PTQ"})
    except Exception as e:
        print("distilled+dynamic failed:", e)

    write_csv(RESULTS / "variant_comparison.csv", variants, ["variant","accuracy","latency_ms_batch1","size_mb","notes"])

    # Plots
    names = [v["variant"] for v in variants]
    accs = [v["accuracy"] for v in variants]
    lats = [v["latency_ms_batch1"] for v in variants]
    sizes = [v["size_mb"] for v in variants]

    plt.figure(figsize=(8,5))
    plt.scatter(lats, accs)
    for i, n in enumerate(names):
        plt.annotate(n, (lats[i], accs[i]), fontsize=7, xytext=(3,3), textcoords="offset points")
    plt.xlabel("Latency batch-1 (ms)")
    plt.ylabel("Test accuracy (%)")
    plt.title("Accuracy vs Latency")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(RESULTS / "accuracy_vs_latency.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8,5))
    plt.scatter(sizes, accs)
    for i, n in enumerate(names):
        plt.annotate(n, (sizes[i], accs[i]), fontsize=7, xytext=(3,3), textcoords="offset points")
    plt.xlabel("Model size (MB)")
    plt.ylabel("Test accuracy (%)")
    plt.title("Accuracy vs Size")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(RESULTS / "accuracy_vs_size.png", dpi=200)
    plt.close()

    summary = {
        "device": str(device),
        "backend": backend,
        "supported_quantized_engines": supported_engines,
        "manual_quantization_tensor": tensor_name,
        "manual_quantization": manual_rows,
        "dynamic_quant": {"accuracy": dyn_acc, "loss": dyn_loss, "latency_ms_batch1": dyn_lat, "size_mb": (dyn_size/1024/1024) if dyn_size else None} if dyn_model is not None else {"skipped": True, "reason": "No supported quantized engine or quantization failed"},
        "static_quant": {"accuracy": st_acc, "loss": st_loss, "latency_ms_batch1": st_lat, "size_mb": (st_size/1024/1024) if st_size else None, "backend": used_backend, "calibration_images": 500} if static_model is not None else {"skipped": True, "reason": "No supported quantized engine or quantization failed"},
        "onnx_validation": val,
        "onnx_runtime_latency_ms_batch1": ort_lat,
        "variants": variants,
        "deployment_recommendations": {
            "cloud": "Choose highest-accuracy variant meeting service latency/SLA (often fp32 baseline or distilled fp32) if compute is plentiful.",
            "edge": "Choose balanced accuracy-latency-size variant (distilled or pruned+quantized) within device CPU/GPU/NPU constraints.",
            "mobile": "Prefer small size and low latency (distilled+quantized/static-quantized) with acceptable accuracy drop.",
            "tinyml": "Prefer smallest/most quantized variant that fits memory/compute; may require further INT8-aware optimization or smaller architecture."
        }
    }
    with open(RESULTS / "lab8_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nSaved to", RESULTS.resolve())
    print("Done.")


if __name__ == "__main__":
    main()
