import numpy as np


def test_health(app_client):
    r = app_client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_predict_valid(app_client):
    image = [0.0] * 784
    r = app_client.post("/predict", json={"image": image})
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["prediction"] <= 9
    assert 0.0 <= body["confidence"] <= 1.0
    assert len(body["probabilities"]) == 10
    assert abs(sum(body["probabilities"]) - 1.0) < 1e-4


def test_predict_wrong_shape_returns_400(app_client):
    r = app_client.post("/predict", json={"image": [0.0] * 100})
    assert r.status_code == 400
    assert "784" in r.json()["detail"]


def test_predict_out_of_range_returns_400(app_client):
    image = [0.0] * 784
    image[0] = 5.0
    r = app_client.post("/predict", json={"image": image})
    assert r.status_code == 400
    assert "range" in r.json()["detail"].lower() or "3.0" in r.json()["detail"]


def test_predict_missing_field_returns_400(app_client):
    r = app_client.post("/predict", json={})
    assert r.status_code == 400
