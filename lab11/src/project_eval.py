import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import models, transforms

from corruptions import add_gaussian_noise, blur_images, change_brightness

LAB_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = LAB_DIR / "results"
WORKSPACE = Path(__file__).resolve().parents[2]
PROJECT_DIR = WORKSPACE / "trashnet-project"
if not PROJECT_DIR.exists():
    PROJECT_DIR = WORKSPACE / "individual_project"

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMAGE_SIZE = 224
GRID = {
    "noise": [0.0, 0.05, 0.1, 0.2],
    "blur": [0, 1, 2],
    "brightness": [0.5, 0.75, 1.0, 1.25, 1.5],
}


def build_model(num_classes=6):
    model = models.mobilenet_v3_small(weights=None)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = torch.nn.Linear(in_features, num_classes)
    return model


def load_model(model_path):
    ckpt = torch.load(model_path, map_location="cpu")
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model = build_model()
    model.load_state_dict(state)
    model.eval()
    return model


def load_test_images():
    split = json.loads((PROJECT_DIR / "results" / "split.json").read_text(encoding="utf-8"))
    items = split["test"]
    resize = transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))
    to_tensor = transforms.ToTensor()
    raw_images = []
    labels = []
    meta = []
    for idx, item in enumerate(items):
        path = Path(item["path"])
        if not path.exists():
            alt = PROJECT_DIR / "tests" / "data" / "golden" / path.name
            path = alt
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            orig_w, orig_h = rgb.size
            raw = to_tensor(resize(rgb))
        raw_images.append(raw)
        labels.append(CLASSES.index(item["label"]))
        meta.append({
            "path": str(path),
            "filename": path.name,
            "true_label": item["label"],
            "orig_width": orig_w,
            "orig_height": orig_h,
            "aspect_ratio": round(orig_w / orig_h, 3),
            "mean_pixel": float(raw.mean().item()),
            "mean_brightness": float(raw.mean(dim=0).mean().item()),
        })
    return torch.stack(raw_images), torch.tensor(labels), meta


def normalize(raw):
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (raw - mean) / std


def predict(model, raw_images, batch_size=32):
    model.eval()
    logits_all = []
    with torch.inference_mode():
        for start in range(0, len(raw_images), batch_size):
            batch = normalize(raw_images[start:start + batch_size])
            logits_all.append(model(batch))
    logits = torch.cat(logits_all)
    probs = torch.softmax(logits, dim=1)
    return probs


def corruption_accuracy(model, raw_images, labels, corruption, value, batch_size=32):
    if corruption == "clean" or (corruption == "noise" and value == 0) or (corruption == "blur" and value == 0) or (corruption == "brightness" and value == 1.0):
        corrupted = raw_images
    elif corruption == "noise":
        corrupted = add_gaussian_noise(raw_images, value)
    elif corruption == "blur":
        corrupted = torch.cat([blur_images(raw_images[i:i + batch_size], value) for i in range(0, len(raw_images), batch_size)])
    elif corruption == "brightness":
        corrupted = change_brightness(raw_images, value)
    else:
        raise ValueError(corruption)
    probs = predict(model, corrupted, batch_size=batch_size)
    preds = probs.argmax(dim=1)
    return float((preds == labels).float().mean().item()), probs, corrupted


def slice_metrics(meta, labels, probs):
    preds = probs.argmax(dim=1).numpy()
    labels_np = labels.numpy()
    conf = probs.max(dim=1).values.numpy()

    per_class = {}
    for i, cls in enumerate(CLASSES):
        true_mask = labels_np == i
        pred_mask = preds == i
        tp = int((true_mask & pred_mask).sum())
        fp = int((~true_mask & pred_mask).sum())
        fn = int((true_mask & ~pred_mask).sum())
        per_class[cls] = {
            "support": int(true_mask.sum()),
            "recall": float(tp / true_mask.sum()) if true_mask.sum() else 0.0,
            "precision": float(tp / pred_mask.sum()) if pred_mask.sum() else 0.0,
            "f1": float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0,
        }

    confusion = {}
    for t, p in zip(labels_np, preds):
        if t != p:
            key = f"{CLASSES[t]}->{CLASSES[p]}"
            confusion[key] = confusion.get(key, 0) + 1
    top_confusions = sorted(confusion.items(), key=lambda kv: -kv[1])[:10]

    brightness = np.array([m["mean_brightness"] for m in meta])
    edges = np.quantile(brightness, [0.0, 0.25, 0.5, 0.75, 1.0])
    brightness_slices = []
    for q in range(4):
        lo, hi = edges[q], edges[q + 1]
        if q == 3:
            mask = (brightness >= lo) & (brightness <= hi)
        else:
            mask = (brightness >= lo) & (brightness < hi)
        brightness_slices.append({
            "slice": f"Q{q + 1}",
            "brightness_range": [round(float(lo), 4), round(float(hi), 4)],
            "n": int(mask.sum()),
            "accuracy": float((preds[mask] == labels_np[mask]).mean()),
            "mean_confidence": float(conf[mask].mean()),
        })

    aspect = np.array([m["aspect_ratio"] for m in meta])
    aspect_slices = []
    for name, mask in [
        ("portrait", aspect < 0.99),
        ("square", (aspect >= 0.99) & (aspect <= 1.01)),
        ("landscape", aspect > 1.01),
    ]:
        if mask.sum():
            aspect_slices.append({
                "slice": name,
                "n": int(mask.sum()),
                "accuracy": float((preds[mask] == labels_np[mask]).mean()),
            })

    misclassified = []
    for i in np.where(preds != labels_np)[0]:
        misclassified.append({
            "filename": meta[i]["filename"],
            "true_label": CLASSES[labels_np[i]],
            "predicted_label": CLASSES[preds[i]],
            "confidence": round(float(conf[i]), 4),
            "mean_brightness": round(meta[i]["mean_brightness"], 4),
        })
    misclassified.sort(key=lambda x: -x["confidence"])

    return {
        "overall_accuracy": float((preds == labels_np).mean()),
        "n_test": int(len(labels_np)),
        "n_errors": int((preds != labels_np).sum()),
        "per_class": per_class,
        "top_confusions": [{"pair": k, "count": int(v)} for k, v in top_confusions],
        "brightness_slices": brightness_slices,
        "aspect_slices": aspect_slices,
        "misclassified": misclassified,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(PROJECT_DIR / "models" / "baseline_mobilenetv3_small.pth"))
    parser.add_argument("--prefix", default="project_baseline")
    parser.add_argument("--skip-corruptions", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(4)
    RESULTS_DIR.mkdir(exist_ok=True)
    raw_images, labels, meta = load_test_images()
    print("project test images:", len(raw_images), "model:", args.model, flush=True)
    model = load_model(args.model)

    t0 = time.time()
    probs = predict(model, raw_images)
    print(f"clean predictions done in {time.time() - t0:.1f}s", flush=True)
    slices = slice_metrics(meta, labels, probs)
    clean_acc = slices["overall_accuracy"]
    print("clean accuracy:", round(clean_acc, 4), "errors:", slices["n_errors"])
    for cls, m in slices["per_class"].items():
        print(f"  {cls:10s} n={m['support']:3d} recall={m['recall']:.3f} precision={m['precision']:.3f} f1={m['f1']:.3f}")
    print("top confusions:", slices["top_confusions"][:5])
    print("brightness slices:", slices["brightness_slices"])

    with open(RESULTS_DIR / f"{args.prefix}_error_slices.json", "w", encoding="utf-8") as f:
        json.dump(slices, f, indent=2)

    preds = probs.argmax(dim=1).numpy()
    conf = probs.max(dim=1).values.numpy()
    with open(RESULTS_DIR / f"{args.prefix}_predictions.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "true_label", "predicted_label", "confidence", "correct", "mean_brightness", "orig_width", "orig_height"])
        for i, m in enumerate(meta):
            writer.writerow([
                m["filename"], m["true_label"], CLASSES[preds[i]], round(float(conf[i]), 5),
                int(preds[i] == labels[i].item()), round(m["mean_brightness"], 5),
                m["orig_width"], m["orig_height"],
            ])

    if not args.skip_corruptions:
        rows = []
        for corruption, values in GRID.items():
            for value in values:
                t0 = time.time()
                acc, _, _ = corruption_accuracy(model, raw_images, labels, corruption, value)
                row = {
                    "model": Path(args.model).stem,
                    "corruption": corruption,
                    "value": value,
                    "accuracy": acc,
                    "accuracy_drop": clean_acc - acc,
                    "n_test": len(labels),
                    "seconds": round(time.time() - t0, 1),
                }
                rows.append(row)
                print(f"{corruption} {value}: acc {acc:.4f} (drop {clean_acc - acc:.4f}) [{row['seconds']}s]", flush=True)
        with open(RESULTS_DIR / f"{args.prefix}_corruption.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    print(f"saved results/{args.prefix}_error_slices.json, predictions.csv and corruption csv")


if __name__ == "__main__":
    main()
