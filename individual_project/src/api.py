import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from src.model import build_model
from src.monitoring import (
    check_drift,
    log_request,
    read_alerts,
    read_requests,
    retraining_decision,
)
from src.preprocessing import InputValidationError, prepare_image
from src.utils import CLASSES

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "hardened_mobilenetv3_small.pth"
MODEL_PATH = Path(os.environ.get("MODEL_PATH", str(DEFAULT_MODEL_PATH)))
MODEL_VERSION = os.environ.get("MODEL_VERSION", "mobilenetv3-small-fp32-noise-aug")


class PredictRequest(BaseModel):
    image_base64: str = Field(
        ...,
        description="Base64-encoded JPEG or PNG image of a single waste item",
    )


class PredictResponse(BaseModel):
    prediction: str
    class_id: int
    confidence: float
    probabilities: list[float]
    model_version: str


def load_model(path=MODEL_PATH):
    checkpoint = torch.load(str(path), map_location="cpu")
    classes = checkpoint.get("classes", CLASSES)
    if list(classes) != list(CLASSES):
        raise RuntimeError(f"Checkpoint classes {classes} do not match service classes {CLASSES}")
    model = build_model(num_classes=len(classes))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint.get("image_size", 224)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the weights once at startup; requests only run the forward pass.
    app.state.model, app.state.image_size = load_model()
    app.state.model_path = str(MODEL_PATH)
    yield


app = FastAPI(
    title="TrashNet Waste Classifier",
    description="Deployed prototype for the individual project: 6-class recyclable waste sorting.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def request_validation_handler(request, exc):
    return JSONResponse(
        status_code=400,
        content={"detail": f"Invalid request body: {exc.errors()}"},
    )


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": hasattr(app.state, "model"),
        "model_path": getattr(app.state, "model_path", None),
        "model_version": MODEL_VERSION,
        "image_size": getattr(app.state, "image_size", None),
        "classes": CLASSES,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    if not hasattr(app.state, "model"):
        raise HTTPException(status_code=503, detail="Model is not loaded yet")

    try:
        tensor, meta = prepare_image(request.image_base64)
    except InputValidationError as e:
        raise HTTPException(status_code=400, detail=str(e))

    start = time.perf_counter()
    with torch.no_grad():
        logits = app.state.model(tensor)
        probs = torch.softmax(logits, dim=1)[0]
    latency_ms = (time.perf_counter() - start) * 1000.0

    class_id = int(torch.argmax(probs).item())
    confidence = float(probs[class_id].item())
    label = CLASSES[class_id]

    log_request({
        "time": time.time(),
        "input_hash": meta["sha256"],
        "prediction": class_id,
        "label": label,
        "confidence": confidence,
        "latency_ms": latency_ms,
        "mean_pixel": meta["mean_pixel"],
        "image_bytes": meta["bytes"],
        "image_size": [meta["width"], meta["height"]],
        "model_version": MODEL_VERSION,
    })

    return PredictResponse(
        prediction=label,
        class_id=class_id,
        confidence=confidence,
        probabilities=[float(p) for p in probs.tolist()],
        model_version=MODEL_VERSION,
    )


@app.get("/monitor/drift")
def monitor_drift(limit: int = 200):
    records = read_requests(limit=limit)
    if len(records) < 2:
        return {"status": "not_enough_data", "requests": len(records)}
    recent = [r["mean_pixel"] for r in records if "mean_pixel" in r]
    if len(recent) < 2:
        return {"status": "not_enough_data", "requests": len(records)}
    result = check_drift(recent)
    result["requests_checked"] = len(records)
    return result


@app.get("/monitor/retraining-policy")
def monitor_retraining():
    alerts = read_alerts()
    history = [{"drift": bool(a.get("drift", False))} for a in alerts]
    result = retraining_decision(history or [{"drift": False}], accuracy_drop=0.0)
    result["alerts_in_log"] = len(alerts)
    return result
