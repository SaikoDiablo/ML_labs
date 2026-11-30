import argparse
import io
import random
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import requests
from sklearn.model_selection import train_test_split

from utils import CLASSES, is_image_readable, save_json, set_seed

GITHUB_ZIP_URLS = [
    "https://github.com/garythung/trashnet/archive/refs/heads/master.zip",
    "https://github.com/garythung/trashnet/archive/refs/heads/main.zip",
]


def download_and_extract(data_dir: Path):
    data_dir.mkdir(parents=True, exist_ok=True)
    target = data_dir / "trashnet" / "dataset-resized"
    if target.exists():
        return target

    last_err = None
    for url in GITHUB_ZIP_URLS:
        tmp = data_dir / "_trashnet_tmp"
        try:
            print(f"Downloading TrashNet from {url} ...")
            resp = requests.get(url, timeout=120)
            resp.raise_for_status()
            if tmp.exists():
                shutil.rmtree(tmp, ignore_errors=True)
            tmp.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                zf.extractall(tmp)

            dest_root = data_dir / "trashnet"
            dest_root.mkdir(parents=True, exist_ok=True)
            dest = dest_root / "dataset-resized"

            # Case 1: extracted directory named dataset-resized
            dir_candidates = [p for p in tmp.rglob("dataset-resized") if p.is_dir()]
            if dir_candidates:
                src = dir_candidates[0]
                if dest.exists():
                    shutil.rmtree(dest, ignore_errors=True)
                shutil.move(str(src), str(dest))
                shutil.rmtree(tmp, ignore_errors=True)
                return dest

            # Case 2: dataset-resized.zip inside repo archive
            zip_candidates = [p for p in tmp.rglob("dataset-resized.zip") if p.is_file()]
            if zip_candidates:
                inner_zip = zip_candidates[0]
                with zipfile.ZipFile(inner_zip) as zf2:
                    zf2.extractall(dest_root)
                # extracted may be dataset-resized/ directly under dest_root
                if dest.exists():
                    shutil.rmtree(tmp, ignore_errors=True)
                    return dest
                # sometimes extracts into another nested folder
                nested = [p for p in dest_root.rglob("dataset-resized") if p.is_dir()]
                if nested:
                    shutil.move(str(nested[0]), str(dest))
                    shutil.rmtree(tmp, ignore_errors=True)
                    return dest
                raise FileNotFoundError("dataset-resized.zip extracted but folder not found")

            raise FileNotFoundError("dataset-resized not found in archive")
        except Exception as e:
            last_err = e
            print(f"Download failed: {e}")
            shutil.rmtree(tmp, ignore_errors=True)
    raise RuntimeError(f"Could not download TrashNet. Last error: {last_err}")


def collect_images(dataset_dir: Path):
    items = []
    invalid = []
    class_counts = Counter()
    for cls in CLASSES:
        cls_dir = dataset_dir / cls
        if not cls_dir.exists():
            raise FileNotFoundError(f"Missing class directory: {cls_dir}")
        for ext in ("*.jpg", "*.jpeg", "*.png"):
            for p in cls_dir.glob(ext):
                if is_image_readable(p):
                    items.append({"path": str(p.resolve()), "label": cls})
                    class_counts[cls] += 1
                else:
                    invalid.append(str(p))
    return items, dict(class_counts), invalid


def stratified_split(items, seed=42):
    labels = [it["label"] for it in items]
    paths = [it["path"] for it in items]
    # 70/15/15
    X_train, X_temp, y_train, y_temp = train_test_split(
        paths, labels, test_size=0.30, stratify=labels, random_state=seed
    )
    # split temp into 15/15 => 50/50 of temp
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=seed
    )
    def pack(X, y):
        return [{"path": p, "label": l} for p, l in zip(X, y)]
    return {
        "train": pack(X_train, y_train),
        "val": pack(X_val, y_val),
        "test": pack(X_test, y_test),
    }


def summarize_split(split):
    summary = {}
    for k, items in split.items():
        summary[k] = {
            "count": len(items),
            "class_counts": dict(Counter([it["label"] for it in items])),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description="Prepare TrashNet and create leakage-safe split")
    parser.add_argument("--data-dir", default="data", help="Base data directory")
    parser.add_argument("--output-dir", default="results", help="Where to write split/summary")
    parser.add_argument("--source-dir", default=None, help="Existing dataset-resized directory")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.source_dir:
        dataset_dir = Path(args.source_dir)
    else:
        dataset_dir = download_and_extract(data_dir)

    print(f"Using dataset directory: {dataset_dir}")
    items, class_counts, invalid = collect_images(dataset_dir)
    if not items:
        raise RuntimeError("No valid images found.")

    split = stratified_split(items, seed=args.seed)
    split_meta = {
        "seed": args.seed,
        "classes": CLASSES,
        "split_ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
        "dataset_dir": str(dataset_dir.resolve()),
        **split,
    }
    save_json(output_dir / "split.json", split_meta)

    summary = {
        "dataset_dir": str(dataset_dir.resolve()),
        "total_valid_images": len(items),
        "class_counts": class_counts,
        "invalid_images": invalid,
        "num_invalid_images": len(invalid),
        "split_summary": summarize_split(split),
    }
    save_json(output_dir / "data_summary.json", summary)

    print("Data pipeline complete.")
    print(f"Total valid images: {len(items)}")
    print(f"Invalid/unreadable images: {len(invalid)}")
    for k, v in summarize_split(split).items():
        print(f"{k}: {v['count']} {v['class_counts']}")
    print(f"Saved: {output_dir / 'split.json'}")
    print(f"Saved: {output_dir / 'data_summary.json'}")


if __name__ == "__main__":
    main()
