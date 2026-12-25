import base64

import pytest

from src.utils import CLASSES


@pytest.fixture(scope="session")
def sample_base64(golden_images):
    path, _ = golden_images[0]
    return base64.b64encode(path.read_bytes()).decode("ascii")


def test_home_page_has_upload_form(app_client):
    r = app_client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert "TrashNet Waste Classifier" in r.text
    assert "What this model can classify" in r.text
    assert 'type="file"' in r.text
    assert "No single-item photo handy?" in r.text
    assert 'data-class="plastic"' in r.text
    for cls in CLASSES:
        assert cls in r.text


def test_example_image_returns_jpeg(app_client):
    r = app_client.get("/examples/plastic")
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/jpeg"
    assert r.content[:2] == b"\xff\xd8"


def test_example_image_unknown_class_returns_404(app_client):
    r = app_client.get("/examples/banana")
    assert r.status_code == 404


def test_health(app_client):
    r = app_client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["classes"] == CLASSES
    assert body["image_size"] == 224


def test_predict_returns_six_probabilities(app_client, sample_base64):
    r = app_client.post("/predict", json={"image_base64": sample_base64})
    assert r.status_code == 200
    body = r.json()
    assert body["prediction"] in CLASSES
    assert 0 <= body["class_id"] < len(CLASSES)
    assert 0.0 <= body["confidence"] <= 1.0
    assert len(body["probabilities"]) == 6
    assert abs(sum(body["probabilities"]) - 1.0) < 1e-4


def test_predict_missing_field_returns_400(app_client):
    r = app_client.post("/predict", json={})
    assert r.status_code == 400


def test_predict_bad_base64_returns_400(app_client):
    r = app_client.post("/predict", json={"image_base64": "%%%not-base64%%%"})
    assert r.status_code == 400
    assert "base64" in r.json()["detail"].lower()


def test_predict_non_image_returns_400(app_client):
    payload = base64.b64encode(b"hello world").decode("ascii")
    r = app_client.post("/predict", json={"image_base64": payload})
    assert r.status_code == 400
    assert "image" in r.json()["detail"].lower()


def test_predict_empty_string_returns_400(app_client):
    r = app_client.post("/predict", json={"image_base64": ""})
    assert r.status_code == 400
