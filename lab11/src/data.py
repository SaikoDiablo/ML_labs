from pathlib import Path

import torch
from torchvision import datasets

MEAN = 0.2860
STD = 0.3530

CLASSES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]

# lab11/src/data.py -> parents[2] is the folder containing the lab folders
WORKSPACE = Path(__file__).resolve().parents[2]


def _find_lab8_dir():
    for name in ("lab8", "lab08"):
        candidate = WORKSPACE / name
        if candidate.exists():
            return candidate
    return WORKSPACE / "lab8"


LAB8_DIR = _find_lab8_dir()
LAB8_DATA = LAB8_DIR / "data"
BASELINE_MODEL = LAB8_DIR / "results" / "baseline_fp32.pth"


def get_data_root():
    if (LAB8_DATA / "FashionMNIST").exists():
        return LAB8_DATA
    return Path(__file__).resolve().parents[1] / "data"


def load_split(train, download=True):
    return datasets.FashionMNIST(root=str(get_data_root()), train=train, download=download)


def load_raw_split(train):
    """Return raw images in [0, 1] as float tensor (N, 1, 28, 28) and labels."""
    ds = load_split(train=train)
    images = ds.data.float().unsqueeze(1) / 255.0
    labels = ds.targets.long()
    return images, labels


def normalize(x):
    return (x - MEAN) / STD
