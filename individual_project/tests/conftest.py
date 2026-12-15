import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture(scope="session")
def project_root():
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def app_client():
    from fastapi.testclient import TestClient

    from src.api import app

    with TestClient(app) as client:
        yield client


@pytest.fixture(scope="session")
def golden_images(project_root):
    import json

    labels_path = project_root / "tests" / "data" / "golden_labels.json"
    with open(labels_path, "r", encoding="utf-8") as f:
        labels = json.load(f)
    base = labels_path.parent / "golden"
    items = [(base / it["file"], it["label"]) for it in labels["images"]]
    return items
