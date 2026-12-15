import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def test_images():
    from src.data import load_normalized_images

    images, labels = load_normalized_images(train=False, limit=1000)
    return images, labels


@pytest.fixture(scope="session")
def app_client():
    from fastapi.testclient import TestClient
    from src.app import app

    with TestClient(app) as client:
        yield client
