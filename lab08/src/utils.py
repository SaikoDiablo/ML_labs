import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split, Subset
import torchvision
import torchvision.transforms as transforms


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_dataloaders(batch_size=128, seed=42, data_root="./data"):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
    ])
    train_full = torchvision.datasets.FashionMNIST(root=data_root, train=True, download=True, transform=transform)
    test_set = torchvision.datasets.FashionMNIST(root=data_root, train=False, download=True, transform=transform)
    g = torch.Generator().manual_seed(seed)
    train_set, val_set = random_split(train_full, [55000, 5000], generator=g)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_set, train_loader, val_loader, test_loader


def calibration_loader(train_set, n=500, seed=42, batch_size=32):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(train_set), size=min(n, len(train_set)), replace=False)
    subset = Subset(train_set, idx)
    return DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=0)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct, total, loss_sum = 0, 0, 0.0
    criterion = nn.CrossEntropyLoss()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss = criterion(out, y)
        loss_sum += loss.item() * y.size(0)
        pred = out.argmax(1)
        correct += (pred == y).sum().item()
        total += y.size(0)
    return loss_sum / max(total, 1), 100.0 * correct / max(total, 1)


def measure_latency(model, device, batch_size=1, runs=100, warmup=10, input_size=(1, 28, 28)):
    model.eval()
    x = torch.randn(batch_size, *input_size, device=device)
    times = []
    with torch.inference_mode():
        for _ in range(warmup):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        for _ in range(runs):
            start = time.perf_counter()
            model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000.0)
    return float(np.median(times))


def model_size_bytes(path: Path) -> int:
    return os.path.getsize(path)


def save_state(model, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    return os.path.getsize(path)
