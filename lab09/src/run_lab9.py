import json
import os
import platform
import statistics
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms

from model import OversizedCNN

SEED = 42
WARMUP = 10
REPS = 100
BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64, 128]
THREAD_COUNTS = [1, 2, 4, 8, "max"]
MATMUL_SIZES = [128, 256, 512, 1024, 2048]


def set_seed(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_cpu_name():
    try:
        return platform.processor() or platform.machine()
    except Exception:
        return "unknown"


def make_input(batch_size=1):
    # single-sample, Fashion-MNIST shape
    torch.manual_seed(SEED)
    return torch.randn(batch_size, 1, 28, 28)


def load_fashion_mnist(batch_size=64):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,))
    ])
    root = Path(__file__).resolve().parents[1] / "data"
    train = datasets.FashionMNIST(root=str(root), train=True, download=True, transform=transform)
    test = datasets.FashionMNIST(root=str(root), train=False, download=True, transform=transform)
    train_loader = torch.utils.data.DataLoader(train, batch_size=batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader


def load_or_init_model(device="cpu"):
    model = OversizedCNN().to(device)
    model.eval()
   
    candidates = [
        Path(__file__).resolve().parents[2] / "lab7" / "results" / "baseline_cnn.pth",
        Path(__file__).resolve().parents[2] / "lab8" / "results" / "baseline_fp32.pth",
    ]
    for p in candidates:
        if p.exists():
            try:
                state = torch.load(p, map_location=device)
                if isinstance(state, dict) and "model_state_dict" in state:
                    state = state["model_state_dict"]
                model.load_state_dict(state, strict=False)
                print(f"Loaded weights: {p}")
                break
            except Exception as e:
                print(f"Could not load {p}: {e}")
    return model


def measure_latency(model, x, warmup=WARMUP, reps=REPS):
    model.eval()
    times = []
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x)
        for _ in range(reps):
            t0 = time.perf_counter()
            _ = model(x)
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000.0)  # ms
    arr = np.array(times)
    return {
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "mean_ms": float(arr.mean()),
        "std_ms": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
        "raw_ms": [float(v) for v in arr],
    }


def task2_single_sample_latency(model, results_dir):
    print("\n=== Task 2: Single-sample latency ===")
    x = make_input(1)
    stats = measure_latency(model, x)
    print(f"p50={stats['p50_ms']:.4f} ms, p95={stats['p95_ms']:.4f} ms, p99={stats['p99_ms']:.4f} ms")

    raw = stats["raw_ms"]
    plt.figure(figsize=(8, 4.5))
    plt.hist(raw, bins=20, edgecolor="black", alpha=0.8)
    plt.axvline(stats["p50_ms"], color="tab:green", linestyle="--", label=f"p50={stats['p50_ms']:.3f} ms")
    plt.axvline(stats["p95_ms"], color="tab:orange", linestyle="--", label=f"p95={stats['p95_ms']:.3f} ms")
    plt.axvline(stats["p99_ms"], color="tab:red", linestyle="--", label=f"p99={stats['p99_ms']:.3f} ms")
    plt.xlabel("Latency (ms)")
    plt.ylabel("Count")
    plt.title("Single-sample inference latency histogram")
    plt.legend()
    plt.tight_layout()
    plt.savefig(results_dir / "latency_histogram.png", dpi=200)
    plt.close()

    # simple cold-start check
    first5 = float(np.mean(raw[:5]))
    rest = float(np.mean(raw[5:]))
    stats["first5_mean_ms"] = first5
    stats["rest_mean_ms"] = rest
    stats["cold_start_ratio_first5_over_rest"] = float(first5 / rest) if rest else None
    return stats


def task3_throughput(model, results_dir):
    print("\n=== Task 3: Throughput vs batch size ===")
    rows = []
    model.eval()
    with torch.no_grad():
        for bs in BATCH_SIZES:
            x = make_input(bs)
            for _ in range(WARMUP):
                _ = model(x)
            times = []
            for _ in range(REPS):
                t0 = time.perf_counter()
                _ = model(x)
                t1 = time.perf_counter()
                times.append(t1 - t0)
            mean_s = float(np.mean(times))
            throughput = bs / mean_s
            latency_ms = mean_s * 1000
            rows.append({
                "batch_size": bs,
                "mean_batch_latency_ms": latency_ms,
                "throughput_samples_per_s": throughput,
            })
            print(f"bs={bs:>3}: {throughput:>10.2f} samples/s, {latency_ms:>8.3f} ms/batch")

    df = pd.DataFrame(rows)
    df.to_csv(results_dir / "throughput_batch.csv", index=False)

    plt.figure(figsize=(7, 4.5))
    plt.plot(df["batch_size"], df["throughput_samples_per_s"], marker="o")
    plt.xlabel("Batch size")
    plt.ylabel("Throughput (samples/s)")
    plt.title("Throughput vs batch size")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(results_dir / "throughput_vs_batch.png", dpi=200)
    plt.close()

    # identify where it stops improving
    stop_bs = None
    for i in range(1, len(df)):
        prev = df.loc[i - 1, "throughput_samples_per_s"]
        cur = df.loc[i, "throughput_samples_per_s"]
        improvement = (cur - prev) / prev if prev else 0
        if improvement < 0.05:
            stop_bs = int(df.loc[i, "batch_size"])
            break
    return {"rows": rows, "stops_improving_at_batch_size": stop_bs}


def task4_thread_scaling(results_dir):
    print("\n=== Task 4: CPU thread scaling ===")
    max_threads = os.cpu_count() or 1
    rows = []
    base_mean = None
    for tc in THREAD_COUNTS:
        n_threads = max_threads if tc == "max" else int(tc)
        n_threads = max(1, min(n_threads, max_threads))
        torch.set_num_threads(n_threads)
        # fresh model to avoid weird thread state issues
        model = OversizedCNN().eval()
        x = make_input(1)
        with torch.no_grad():
            for _ in range(WARMUP):
                _ = model(x)
            times = []
            for _ in range(REPS):
                t0 = time.perf_counter()
                _ = model(x)
                t1 = time.perf_counter()
                times.append((t1 - t0) * 1000.0)
        mean_ms = float(np.mean(times))
        if base_mean is None:
            base_mean = mean_ms
        speedup = base_mean / mean_ms if mean_ms else 0
        ideal = n_threads / 1.0
        rows.append({
            "requested_threads": tc,
            "threads": n_threads,
            "mean_latency_ms": mean_ms,
            "speedup_vs_1_thread": speedup,
            "ideal_linear_speedup": ideal,
        })
        print(f"threads={n_threads:>2}: {mean_ms:.4f} ms, speedup={speedup:.2f}x, ideal={ideal:.2f}x")

    df = pd.DataFrame(rows)
    df.to_csv(results_dir / "thread_scaling.csv", index=False)

    plt.figure(figsize=(7, 4.5))
    plt.plot(df["threads"], df["speedup_vs_1_thread"], marker="o", label="Measured speedup")
    plt.plot(df["threads"], df["ideal_linear_speedup"], linestyle="--", label="Ideal linear speedup")
    plt.xlabel("CPU threads")
    plt.ylabel("Speedup vs 1 thread")
    plt.title("CPU thread scaling")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(results_dir / "thread_speedup.png", dpi=200)
    plt.close()

    # reset to default for next tasks
    torch.set_num_threads(max_threads)
    return {"rows": rows, "max_threads": max_threads}


def task5_roofline(results_dir):
    print("\n=== Task 5: Roofline-style experiment ===")
    # Matrix multiply
    mat_rows = []
    for n in MATMUL_SIZES:
        a = torch.randn(n, n)
        b = torch.randn(n, n)
        for _ in range(5):
            _ = a @ b
        times = []
        for _ in range(30):
            t0 = time.perf_counter()
            _ = a @ b
            t1 = time.perf_counter()
            times.append(t1 - t0)
        mean_s = float(np.mean(times))
        flops = 2.0 * (n ** 3)
        gflops = flops / mean_s / 1e9
        mat_rows.append({"size_n": n, "mean_time_s": mean_s, "achieved_gflops": gflops})
        print(f"matmul n={n:>4}: {gflops:>8.2f} GFLOP/s")

    # Element-wise add: 3*4*N bytes moved
    add_rows = []
    add_sizes = [10**5, 10**6, 10**7, 5 * 10**7]
    for N in add_sizes:
        a = torch.randn(N)
        b = torch.randn(N)
        for _ in range(5):
            _ = a + b
        times = []
        reps = 50 if N < 10**7 else 20
        for _ in range(reps):
            t0 = time.perf_counter()
            c = a + b
            t1 = time.perf_counter()
            times.append(t1 - t0)
            _ = c  # keep
        mean_s = float(np.mean(times))
        bytes_moved = 3.0 * 4.0 * N
        gbps = bytes_moved / mean_s / 1e9
        add_rows.append({"N": N, "mean_time_s": mean_s, "achieved_gbps": gbps})
        print(f"add N={N:>8}: {gbps:>8.2f} GB/s")

    mat_df = pd.DataFrame(mat_rows)
    add_df = pd.DataFrame(add_rows)
    mat_df.to_csv(results_dir / "roofline_matmul.csv", index=False)
    add_df.to_csv(results_dir / "roofline_add.csv", index=False)

    plt.figure(figsize=(7, 4.5))
    plt.plot(mat_df["size_n"], mat_df["achieved_gflops"], marker="o")
    plt.xlabel("Matrix size n (n x n)")
    plt.ylabel("Achieved GFLOP/s")
    plt.title("Matrix multiplication achieved performance")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(results_dir / "roofline_matmul.png", dpi=200)
    plt.close()

    plt.figure(figsize=(7, 4.5))
    plt.plot(add_df["N"], add_df["achieved_gbps"], marker="o")
    plt.xlabel("Vector size N")
    plt.ylabel("Achieved memory bandwidth (GB/s)")
    plt.title("Element-wise add achieved bandwidth")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(results_dir / "roofline_add.png", dpi=200)
    plt.close()

    return {"matmul": mat_rows, "add": add_rows}


def task6_codecarbon(results_dir):
    print("\n=== Task 6: CodeCarbon energy/carbon estimate ===")
    try:
        from codecarbon import EmissionsTracker
    except Exception as e:
        print("CodeCarbon not available:", e)
        return {"error": str(e)}

    # Small training run estimate
    train_loader, _ = load_fashion_mnist(batch_size=64)
    model = OversizedCNN()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    tracker_train = EmissionsTracker(project_name="lab9_training", output_dir=str(results_dir), output_file="codecarbon_train.csv", log_level="error")
    tracker_train.start()
    model.train()
    # short run
    max_batches = 20
    for i, (x, y) in enumerate(train_loader):
        if i >= max_batches:
            break
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
    train_emissions = tracker_train.stop()

    # Inference run estimate
    model.eval()
    x = make_input(1)
    tracker_inf = EmissionsTracker(project_name="lab9_inference", output_dir=str(results_dir), output_file="codecarbon_inference.csv", log_level="error")
    tracker_inf.start()
    with torch.no_grad():
        for _ in range(500):
            _ = model(x)
    inf_emissions = tracker_inf.stop()

    res = {
        "training_emissions_kg_co2eq": float(train_emissions) if train_emissions is not None else None,
        "inference_emissions_kg_co2eq": float(inf_emissions) if inf_emissions is not None else None,
        "training_note": "1 epoch limited to 20 batches on CPU for estimation",
        "inference_note": "500 single-sample inferences on CPU for estimation",
    }
    print(res)
    return res


def export_onnx_if_needed(model, onnx_path):
    if onnx_path.exists():
        return onnx_path

    lab8_onnx = Path(__file__).resolve().parents[2] / "lab8" / "results" / "baseline.onnx"
    if lab8_onnx.exists():
        import shutil
        shutil.copy(lab8_onnx, onnx_path)
        # also copy .data if exists
        data = lab8_onnx.with_suffix(".onnx.data")
        if data.exists():
            shutil.copy(data, onnx_path.with_suffix(".onnx.data"))
        return onnx_path
    # export fresh
    model.eval()
    x = make_input(1)
    torch.onnx.export(model, x, str(onnx_path), input_names=["input"], output_names=["output"], opset_version=17)
    return onnx_path


def measure_onnx_latency(session, x_np, warmup=WARMUP, reps=REPS):
    inp = session.get_inputs()[0].name
    for _ in range(warmup):
        _ = session.run(None, {inp: x_np})
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        _ = session.run(None, {inp: x_np})
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000.0)
    arr = np.array(times)
    return {
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "mean_ms": float(arr.mean()),
        "std_ms": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "raw_ms": [float(v) for v in arr],
    }


def task7_pytorch_vs_onnx(model, results_dir):
    print("\n=== Task 7: PyTorch vs ONNX Runtime ===")
    onnx_path = results_dir / "baseline.onnx"
    export_onnx_if_needed(model, onnx_path)

    x = make_input(1)
    x_np = x.numpy()

    # PyTorch measurements
    pt_runs = []
    for _ in range(5):
        stats = measure_latency(model, x, warmup=WARMUP, reps=REPS)
        pt_runs.append(stats)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_runs = []
    for _ in range(5):
        stats = measure_onnx_latency(sess, x_np, warmup=WARMUP, reps=REPS)
        ort_runs.append(stats)

    def summarize(runs, name):
        p50s = [r["p50_ms"] for r in runs]
        means = [r["mean_ms"] for r in runs]
        return {
            "runtime": name,
            "p50_ms_median_of_runs": float(np.median(p50s)),
            "p50_ms_mean_of_runs": float(np.mean(p50s)),
            "p50_ms_std_across_runs": float(np.std(p50s, ddof=1)) if len(p50s) > 1 else 0.0,
            "mean_ms_median_of_runs": float(np.median(means)),
            "mean_ms_std_across_runs": float(np.std(means, ddof=1)) if len(means) > 1 else 0.0,
            "all_run_p50_ms": p50s,
        }

    pt_sum = summarize(pt_runs, "PyTorch")
    ort_sum = summarize(ort_runs, "ONNXRuntime")
    diff = abs(pt_sum["p50_ms_median_of_runs"] - ort_sum["p50_ms_median_of_runs"])
    variation = max(pt_sum["p50_ms_std_across_runs"], ort_sum["p50_ms_std_across_runs"])
    exceeds = diff > variation if variation > 0 else diff > 0

    comparison = {
        "pytorch": pt_sum,
        "onnxruntime": ort_sum,
        "p50_diff_ms": float(diff),
        "max_run_to_run_p50_std_ms": float(variation),
        "difference_exceeds_run_to_run_variation": bool(exceeds),
    }

    pd.DataFrame([
        {
            "runtime": "PyTorch",
            "p50_median_ms": pt_sum["p50_ms_median_of_runs"],
            "p50_std_ms": pt_sum["p50_ms_std_across_runs"],
        },
        {
            "runtime": "ONNXRuntime",
            "p50_median_ms": ort_sum["p50_ms_median_of_runs"],
            "p50_std_ms": ort_sum["p50_ms_std_across_runs"],
        },
    ]).to_csv(results_dir / "pytorch_vs_onnx.csv", index=False)

    print(json.dumps(comparison, indent=2))
    return comparison


def main():
    set_seed(SEED)
    results_dir = Path(__file__).resolve().parents[1] / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    env = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "onnxruntime": ort.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "cpu": get_cpu_name(),
        "cpu_count": os.cpu_count(),
        "cuda_available": torch.cuda.is_available(),
    }
    try:
        import codecarbon
        env["codecarbon"] = getattr(codecarbon, "__version__", "installed")
    except Exception:
        env["codecarbon"] = "not installed"
    print("Environment:", env)

    model = load_or_init_model("cpu")

    summary = {"env": env, "protocol": {"warmup": WARMUP, "reps": REPS, "seed": SEED}}

    # Task 2
    lat = task2_single_sample_latency(model, results_dir)
    summary["task2_latency"] = {k: v for k, v in lat.items() if k != "raw_ms"}
    pd.DataFrame({"latency_ms": lat["raw_ms"]}).to_csv(results_dir / "latency_raw.csv", index=False)

    # Task 3
    summary["task3_throughput"] = task3_throughput(model, results_dir)

    # Task 4
    summary["task4_threads"] = task4_thread_scaling(results_dir)

    # Task 5
    summary["task5_roofline"] = task5_roofline(results_dir)

    # Task 6
    summary["task6_codecarbon"] = task6_codecarbon(results_dir)

    # Task 7 - reload model with default threads
    torch.set_num_threads(os.cpu_count() or 1)
    model = load_or_init_model("cpu")
    summary["task7_pytorch_vs_onnx"] = task7_pytorch_vs_onnx(model, results_dir)

    with open(results_dir / "lab9_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved results to {results_dir}")


if __name__ == "__main__":
    main()
