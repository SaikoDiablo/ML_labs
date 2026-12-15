import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .model import OversizedCNN
from .monitoring import (
    check_drift,
    image_mean,
    input_hash,
    log_request,
    read_alerts,
    read_requests,
    retraining_decision,
)
from .preprocessing import InputValidationError, validate_image

CLASSES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "lab8" / "results" / "baseline_fp32.pth"
LOCAL_MODEL_PATH = Path(__file__).resolve().parents[1] / "results" / "final_model.pth"
if LOCAL_MODEL_PATH.exists():
    DEFAULT_MODEL_PATH = LOCAL_MODEL_PATH
MODEL_PATH = Path(os.environ.get("MODEL_PATH", str(DEFAULT_MODEL_PATH)))


class PredictRequest(BaseModel):
    image: list[float] = Field(..., description="28x28 grayscale image flattened to 784 normalized floats")


class PredictResponse(BaseModel):
    prediction: int
    label: str
    confidence: float
    probabilities: list[float]


def load_model(path=MODEL_PATH):
    model = OversizedCNN()
    state = torch.load(str(path), map_location="cpu")
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)
    model.eval()
    return model


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model exactly once when the service starts.
    app.state.model = load_model()
    app.state.model_path = str(MODEL_PATH)
    yield


app = FastAPI(title="Fashion-MNIST Inference Service", version="1.0.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def request_validation_handler(request, exc):
    return JSONResponse(status_code=400, content={"detail": f"Invalid request body: {exc.errors()}"})


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": hasattr(app.state, "model"),
        "model_path": getattr(app.state, "model_path", None),
        "classes": len(CLASSES),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    if not hasattr(app.state, "model"):
        raise HTTPException(status_code=503, detail="Model is not loaded yet")

    try:
        tensor = validate_image(request.image)
    except InputValidationError as e:
        raise HTTPException(status_code=400, detail=str(e))

    x = torch.from_numpy(tensor)
    start = time.perf_counter()
    with torch.no_grad():
        logits = app.state.model(x)
        probs = torch.softmax(logits, dim=1)[0]
    latency_ms = (time.perf_counter() - start) * 1000.0

    prediction = int(torch.argmax(probs).item())
    confidence = float(probs[prediction].item())

    log_request({
        "time": time.time(),
        "input_hash": input_hash(request.image),
        "prediction": prediction,
        "label": CLASSES[prediction],
        "confidence": confidence,
        "latency_ms": latency_ms,
        "mean_input": image_mean(request.image),
    })

    return PredictResponse(
        prediction=prediction,
        label=CLASSES[prediction],
        confidence=confidence,
        probabilities=[float(p) for p in probs.tolist()],
    )


@app.get("/monitor/drift")
def monitor_drift(limit: int = 200):
    records = read_requests(limit=limit)
    if len(records) < 2:
        return {"status": "not_enough_data", "requests": len(records)}
    images = []
    for r in records:
        # We only stored the mean per request; drift here uses per-request mean values.
        images.append([r["mean_input"]])
    result = check_drift(images)
    result["requests_checked"] = len(records)
    return result


@app.get("/monitor/retraining-policy")
def monitor_retraining():
    alerts = read_alerts()
    history = [{"drift": bool(a.get("drift", False))} for a in alerts]
    result = retraining_decision(history or [{"drift": False}], accuracy_drop=0.0)
    result["alerts_in_log"] = len(alerts)
    return result
