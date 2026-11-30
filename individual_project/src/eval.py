import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from torchvision import models

from utils import CLASSES, SplitImageDataset, build_transforms, get_device, load_split, save_json, set_seed


def build_model(num_classes=6):
    model = models.mobilenet_v3_small(weights=None)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def plot_confusion_matrix(cm, classes, out_path):
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation="nearest")
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(cm.shape[1]), yticks=np.arange(cm.shape[0]),
           xticklabels=classes, yticklabels=classes,
           ylabel="True label", xlabel="Predicted label", title="TrashNet Confusion Matrix")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], "d"), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Evaluate TrashNet baseline")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--split-file", default="results/split.json")
    parser.add_argument("--model-path", default="models/baseline_mobilenetv3_small.pth")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device()
    print(f"Device: {device}")

    split_data, _ = load_split(args.split_file, args.data_dir)
    class_to_idx = {c: i for i, c in enumerate(CLASSES)}
    test_ds = SplitImageDataset(split_data["test"], class_to_idx, build_transforms(args.image_size, train=False))
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    ckpt = torch.load(args.model_path, map_location=device)
    classes = ckpt.get("classes", CLASSES)
    image_size = ckpt.get("image_size", args.image_size)
    if image_size != args.image_size:
        # rebuild loader with checkpoint image size
        test_ds = SplitImageDataset(split_data["test"], {c: i for i, c in enumerate(classes)}, build_transforms(image_size, train=False))
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = build_model(num_classes=len(classes)).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    criterion = nn.CrossEntropyLoss()
    all_preds, all_labels = [], []
    total_loss = 0.0
    total = 0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            total_loss += loss.item() * x.size(0)
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(y.cpu().numpy().tolist())
            total += y.size(0)

    test_loss = total_loss / max(total, 1)
    acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro")
    report = classification_report(all_labels, all_preds, target_names=classes, output_dict=True, zero_division=0)
    cm = confusion_matrix(all_labels, all_preds)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cm_path = output_dir / "confusion_matrix.png"
    plot_confusion_matrix(cm, classes, cm_path)

    per_class = {}
    for cls in classes:
        r = report.get(cls, {})
        per_class[cls] = {
            "precision": float(r.get("precision", 0.0)),
            "recall": float(r.get("recall", 0.0)),
            "f1": float(r.get("f1-score", 0.0)),
            "support": int(r.get("support", 0)),
        }

    metrics = {
        "project": "TrashNet waste classification",
        "dataset": "TrashNet",
        "classes": classes,
        "split": {"train": 0.70, "val": 0.15, "test": 0.15},
        "seed": args.seed,
        "baseline_model": "MobileNetV3-Small",
        "input_size": [image_size, image_size],
        "metrics": {
            "test_accuracy": float(acc),
            "test_macro_f1": float(macro_f1),
            "test_loss": float(test_loss),
        },
        "per_class": per_class,
        "artifacts": {
            "model_path": str(args.model_path),
            "confusion_matrix": str(cm_path),
            "split_file": str(args.split_file),
        },
    }
    save_json(output_dir / "metrics.json", metrics)

    print(f"Test accuracy: {acc:.4f}")
    print(f"Test macro F1: {macro_f1:.4f}")
    print(f"Test loss: {test_loss:.4f}")
    print(f"Saved metrics to {output_dir / 'metrics.json'}")
    print(f"Saved confusion matrix to {cm_path}")


if __name__ == "__main__":
    main()
