from pathlib import Path

import numpy as np
import torch
from torchvision import datasets

MEAN = 0.2860
STD = 0.3530


def get_data_root():
    lab10_root = Path(__file__).resolve().parents[1]
    lab8_data = Path(__file__).resolve().parents[2] / "lab8" / "data"
    if (lab8_data / "FashionMNIST").exists():
        return lab8_data
    return lab10_root / "data"


def load_split(train, download=True):
    root = get_data_root()
    ds = datasets.FashionMNIST(root=str(root), train=train, download=download)
    return ds


def load_normalized_images(train, limit=None, download=True):
    """Return images as float32 (N, 784) normalized with Fashion-MNIST mean/std."""
    ds = load_split(train=train, download=download)
    n = len(ds) if limit is None else min(limit, len(ds))
    images = np.zeros((n, 784), dtype=np.float32)
    labels = np.zeros(n, dtype=np.int64)
    for i in range(n):
        img, label = ds[i]
        arr = np.asarray(img, dtype=np.float32).reshape(-1) / 255.0
        arr = (arr - MEAN) / STD
        images[i] = arr
        labels[i] = int(label)
    return images, labels
