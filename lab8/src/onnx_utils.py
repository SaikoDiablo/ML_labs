import time
from pathlib import Path

import numpy as np
import torch


def export_to_onnx(model, path: Path, input_shape=(1, 1, 28, 28), opset=17):
    path.parent.mkdir(parents=True, exist_ok=True)
    model = model.cpu().eval()
    dummy = torch.randn(*input_shape)
    torch.onnx.export(
        model,
        dummy,
        str(path),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    )
    return path


def validate_onnx(model, onnx_path: Path, input_shape=(1, 1, 28, 28), atol=1e-4):
    import onnxruntime as ort

    model = model.cpu().eval()
    dummy = torch.randn(*input_shape)
    with torch.inference_mode():
        torch_out = model(dummy).numpy()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"input": dummy.numpy().astype(np.float32)})[0]

    diff = np.abs(torch_out - ort_out)
    max_abs = float(diff.max())
    mean_abs = float(diff.mean())
    matches = max_abs <= atol
    return {
        "matches_within_atol": matches,
        "atol": atol,
        "max_abs_diff": max_abs,
        "mean_abs_diff": mean_abs,
    }


def onnx_latency(onnx_path: Path, input_shape=(1, 1, 28, 28), runs=100, warmup=10):
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    x = np.random.randn(*input_shape).astype(np.float32)
    for _ in range(warmup):
        sess.run(None, {"input": x})
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        sess.run(None, {"input": x})
        times.append((time.perf_counter() - start) * 1000.0)
    return float(np.median(times))
