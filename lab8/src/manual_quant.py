import numpy as np
import torch


def symmetric_quantize_tensor(w: torch.Tensor, bits: int):
    """Symmetric per-tensor quantization with zero-point 0."""
    qmax = (2 ** (bits - 1)) - 1
    max_abs = w.abs().max().item()
    scale = max_abs / qmax if qmax > 0 else 1.0
    if scale == 0:
        scale = 1.0
    q = torch.clamp(torch.round(w / scale), -qmax - 1, qmax)
    w_hat = q * scale
    mse = torch.mean((w - w_hat) ** 2).item()
    return w_hat, mse, scale


def symmetric_quantize_per_channel(w: torch.Tensor, bits: int, channel_dim=0):
    """Symmetric per-channel quantization (scale per output channel)."""
    qmax = (2 ** (bits - 1)) - 1
    # move channel dim to front for easy iteration
    w_perm = w.transpose(0, channel_dim)
    shape = w_perm.shape
    flat = w_perm.reshape(shape[0], -1)
    max_abs = flat.abs().max(dim=1).values
    scale = max_abs / qmax
    scale[scale == 0] = 1.0
    scale_view = scale.view(-1, *([1] * (flat.dim() - 1)))
    q = torch.clamp(torch.round(flat / scale_view), -qmax - 1, qmax)
    deq = q * scale_view
    mse = torch.mean((flat - deq) ** 2).item()
    deq = deq.reshape(shape).transpose(0, channel_dim)
    return deq, mse, scale


def run_manual_quantization(model, tensor_name=None):
    """Task 1: quantize one weight tensor by hand at 8/4/2-bit, per-tensor and per-channel."""
    # pick a weight tensor
    chosen_name, chosen_w = None, None
    for name, p in model.named_parameters():
        if p.ndim >= 2 and "weight" in name:
            chosen_name, chosen_w = name, p.detach().cpu().float()
            if tensor_name is None or tensor_name in name:
                break
    if chosen_w is None:
        raise ValueError("No suitable weight tensor found")

    rows = []
    for bits in [8, 4, 2]:
        _, mse_t, scale_t = symmetric_quantize_tensor(chosen_w, bits)
        _, mse_c, scale_c = symmetric_quantize_per_channel(chosen_w, bits, channel_dim=0)
        rows.append({
            "tensor": chosen_name,
            "bits": bits,
            "per_tensor_mse": mse_t,
            "per_tensor_scale": float(scale_t),
            "per_channel_mse": mse_c,
            "per_channel_scale_mean": float(scale_c.mean().item()),
            "per_channel_scale_std": float(scale_c.std().item()),
        })
    return chosen_name, rows
