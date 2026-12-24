import argparse
import csv
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

LAB_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = LAB_DIR / "results"
WORKSPACE = Path(__file__).resolve().parents[2]
PROJECT_DIR = WORKSPACE / "trashnet-project"
if not PROJECT_DIR.exists():
    PROJECT_DIR = WORKSPACE / "individual_project"

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
IMAGE_SIZE = 224


def build_model(num_classes=6):
    model = models.mobilenet_v3_small(weights=None)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def load_raw_items(items):
    resize = transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))
    to_tensor = transforms.ToTensor()
    raws = []
    labels = []
    for item in items:
        path = Path(item["path"])
        if not path.exists():
            path = PROJECT_DIR / "tests" / "data" / "golden" / path.name
        with Image.open(path) as img:
            raw = to_tensor(resize(img.convert("RGB")))
        raws.append(raw.half())
        labels.append(CLASSES.index(item["label"]))
    return torch.stack(raws), torch.tensor(labels)


def normalize(raw):
    return (raw - MEAN) / STD


def predict_accuracy(model, raw, labels, batch_size=32):
    model.eval()
    correct = 0
    with torch.inference_mode():
        for start in range(0, len(raw), batch_size):
            batch = normalize(raw[start:start + batch_size].float())
            logits = model(batch)
            correct += (logits.argmax(dim=1) == labels[start:start + batch_size]).sum().item()
    return correct / len(raw)


def add_noise(raw, sigma, seed=42):
    if sigma == 0:
        return raw.clone()
    generator = torch.Generator().manual_seed(seed)
    noise = torch.randn(raw.shape, generator=generator)
    return (raw + sigma * noise).clamp(0.0, 1.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--noise-prob", type=float, default=0.6)
    parser.add_argument("--noise-max", type=float, default=0.15)
    parser.add_argument("--brightness-jitter", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-model", default="project_hardened_model.pth")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    RESULTS_DIR.mkdir(exist_ok=True)

    split = json.loads((PROJECT_DIR / "results" / "split.json").read_text(encoding="utf-8"))
    train_raw, train_y = load_raw_items(split["train"])
    val_raw, val_y = load_raw_items(split["val"])
    print(f"train {len(train_raw)} val {len(val_raw)}", flush=True)

    val_noise = {
        "clean": val_raw,
        "noise_0.05": add_noise(val_raw, 0.05),
        "noise_0.1": add_noise(val_raw, 0.1),
        "noise_0.2": add_noise(val_raw, 0.2),
    }

    ckpt = torch.load(PROJECT_DIR / "models" / "baseline_mobilenetv3_small.pth", map_location="cpu")
    model = build_model()
    model.load_state_dict(ckpt["model_state_dict"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(args.seed)

    history = []
    best_score = -1.0
    best_state = None
    best_epoch = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(train_raw), generator=generator)
        running_loss = 0.0
        correct = 0
        total = 0
        t0 = time.time()
        for start in range(0, len(train_raw), args.batch_size):
            idx = order[start:start + args.batch_size]
            x = train_raw[idx].float()
            y = train_y[idx]
            if args.brightness_jitter > 0:
                factor = 1.0 + (torch.rand(len(x), generator=generator) * 2 - 1) * args.brightness_jitter
                x = (x * factor.view(-1, 1, 1, 1)).clamp(0.0, 1.0)
            if args.noise_max > 0:
                use_noise = (torch.rand(len(x), generator=generator) < args.noise_prob).float()
                sigma = torch.rand(len(x), generator=generator) * args.noise_max * use_noise
                noise = torch.randn(x.shape, generator=generator)
                x = (x + sigma.view(-1, 1, 1, 1) * noise).clamp(0.0, 1.0)
            logits = model(normalize(x))
            loss = F.cross_entropy(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(x)
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += len(x)

        val_metrics = {name: predict_accuracy(model, raw, val_y) for name, raw in val_noise.items()}
        score = 0.4 * val_metrics["clean"] + 0.3 * val_metrics["noise_0.05"] + 0.3 * val_metrics["noise_0.1"]
        row = {
            "epoch": epoch,
            "train_loss": running_loss / total,
            "train_acc": correct / total,
            "val_clean": val_metrics["clean"],
            "val_noise_0.05": val_metrics["noise_0.05"],
            "val_noise_0.1": val_metrics["noise_0.1"],
            "val_noise_0.2": val_metrics["noise_0.2"],
            "selection_score": score,
            "seconds": round(time.time() - t0, 1),
        }
        history.append(row)
        print(
            f"epoch {epoch}/{args.epochs}: loss {row['train_loss']:.4f} train {row['train_acc']:.4f} | "
            f"val clean {row['val_clean']:.4f} noise0.05 {row['val_noise_0.05']:.4f} "
            f"noise0.1 {row['val_noise_0.1']:.4f} noise0.2 {row['val_noise_0.2']:.4f} "
            f"score {score:.4f} [{row['seconds']}s]",
            flush=True,
        )
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    with open(RESULTS_DIR / "project_fix_history.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    out_path = RESULTS_DIR / args.output_model
    torch.save({
        "model_state_dict": best_state,
        "classes": CLASSES,
        "image_size": IMAGE_SIZE,
        "seed": args.seed,
        "epoch": best_epoch,
        "val_score": best_score,
        "config": vars(args),
        "history": history,
    }, out_path)
    with open(RESULTS_DIR / "project_fix_summary.json", "w", encoding="utf-8") as f:
        json.dump({
            "description": "Fine-tune TrashNet MobileNetV3-Small from the baseline with Gaussian-noise augmentation to fix noise sensitivity",
            "config": vars(args),
            "best_epoch": best_epoch,
            "best_val_score": best_score,
            "history": history,
            "model_path": str(out_path),
        }, f, indent=2)
    print(f"saved {out_path} (best epoch {best_epoch}) and results/project_fix_history.csv")


if __name__ == "__main__":
    main()
