import csv
import json
from pathlib import Path

import torch

from data import BASELINE_MODEL, load_raw_split, normalize
from fgsm import accuracy
from model import OversizedCNN

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def quantize_state(state):
    q_state = {}
    scales = {}
    for name, tensor in state.items():
        if tensor.ndim > 1:
            scale = tensor.abs().max() / 127.0
            q = torch.round(tensor / scale).clamp(-127, 127).to(torch.int16)
            q_state[name] = q
            scales[name] = scale
        else:
            q_state[name] = tensor.clone()
    return q_state, scales


def dequantize_state(q_state, scales, flip_bit=None, masks=None):
    state = {}
    for name, q in q_state.items():
        if name not in scales:
            state[name] = q.clone()
            continue
        qq = q.clone()
        if flip_bit is not None:
            u = (qq + 128).to(torch.int16)
            mask = masks[name]
            u_flipped = torch.where(mask, u ^ (1 << flip_bit), u)
            qq = u_flipped - 128
        state[name] = qq.float() * scales[name]
    return state


def main():
    torch.manual_seed(42)
    torch.set_num_threads(4)
    RESULTS_DIR.mkdir(exist_ok=True)

    images, labels = load_raw_split(train=False)
    n_eval = 2000
    images = images[:n_eval]
    labels = labels[:n_eval]

    state = torch.load(BASELINE_MODEL, map_location="cpu")
    if "model_state_dict" in state:
        state = state["model_state_dict"]
    q_state, scales = quantize_state(state)

    model = OversizedCNN()
    model.load_state_dict(dequantize_state(q_state, scales))
    base_acc = accuracy(model, images, labels)
    print(f"int8 quantized baseline (no flips) accuracy on {n_eval}: {base_acc:.4f}", flush=True)

    generator = torch.Generator().manual_seed(42)
    flip_fraction = 0.01
    masks = {}
    for name, q in q_state.items():
        if name in scales:
            masks[name] = torch.rand(q.shape, generator=generator) < flip_fraction

    rows = []
    for bit in range(8):
        model = OversizedCNN()
        model.load_state_dict(dequantize_state(q_state, scales, flip_bit=bit, masks=masks))
        acc = accuracy(model, images, labels)
        rows.append({
            "bit": bit,
            "role": "sign (MSB)" if bit == 7 else ("magnitude" if bit >= 4 else "low-order"),
            "flip_fraction": flip_fraction,
            "n_flipped_weights": int(sum(m.sum().item() for m in masks.values())),
            "accuracy": acc,
            "accuracy_drop": base_acc - acc,
            "n_eval": n_eval,
        })
        print(f"bit {bit}: acc {acc:.4f} drop {base_acc - acc:.4f}", flush=True)

    with open(RESULTS_DIR / "bitflip_stretch.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "description": "Symmetric int8 weight quantization (per-tensor) then XOR-flip one bit position in 1% of random quantized weights",
        "seed": 42,
        "eval_images": n_eval,
        "flip_fraction": flip_fraction,
        "baseline_int8_accuracy": base_acc,
        "rows": rows,
    }
    with open(RESULTS_DIR / "bitflip_stretch.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("saved results/bitflip_stretch.csv and .json")


if __name__ == "__main__":
    main()
