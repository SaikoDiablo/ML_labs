"""Copy the fixed test split into the repo so CI can run the regression test offline."""

import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import CLASSES


def main():
    with open(PROJECT_ROOT / "results" / "split.json", "r", encoding="utf-8") as f:
        split = json.load(f)

    by_class = defaultdict(list)
    for item in split["test"]:
        by_class[item["label"]].append(Path(item["path"]))

    out_dir = PROJECT_ROOT / "tests" / "data" / "golden"
    out_dir.mkdir(parents=True, exist_ok=True)

    images = []
    for cls in CLASSES:
        for i, path in enumerate(sorted(by_class[cls])):
            name = f"{cls}_{i:03d}.jpg"
            shutil.copyfile(path, out_dir / name)
            images.append({"file": name, "label": cls})

    meta = {
        "seed": split.get("seed", 42),
        "source": "results/split.json test split",
        "images": images,
    }
    with open(out_dir.parent / "golden_labels.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Saved {len(images)} golden images to {out_dir}")
    for cls in CLASSES:
        print(f"  {cls}: {sum(1 for it in images if it['label'] == cls)}")


if __name__ == "__main__":
    main()
