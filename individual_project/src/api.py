import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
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
EXAMPLES_DIR = PROJECT_ROOT / "tests" / "data" / "golden"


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


UPLOAD_PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>TrashNet Waste Classifier</title>
  <style>
    body { font-family: system-ui, sans-serif; background: #f4f6f4; color: #1d2b1f; margin: 0; padding: 32px; }
    main { max-width: 560px; margin: 0 auto; background: #fff; border-radius: 12px; padding: 24px; box-shadow: 0 2px 12px rgba(0,0,0,.08); }
    h1 { margin-top: 0; font-size: 1.5rem; }
    input[type=file] { margin: 12px 0; }
    img { display: block; max-width: 100%; max-height: 260px; border-radius: 8px; margin: 12px 0; }
    button { background: #2e7d32; color: #fff; border: 0; border-radius: 6px; padding: 10px 18px; font-size: 1rem; cursor: pointer; }
    button:disabled { background: #9e9e9e; cursor: default; }
    #status { min-height: 1.2em; color: #555; }
    .result { margin-top: 16px; padding: 16px; background: #eef5ee; border-radius: 8px; }
    .label { font-size: 1.3rem; font-weight: 600; }
    ul { padding-left: 18px; }
    .classes { background: #f4f8f4; border-radius: 8px; padding: 12px 16px; margin: 16px 0; }
    .classes h2 { font-size: 1.05rem; margin: 0 0 8px; }
    .classes ul { margin: 0; }
    .note { font-size: 0.88rem; color: #555; margin-bottom: 0; }
    .examples-box { margin: 14px 0 4px; }
    .examples-box h2 { font-size: 1.05rem; margin: 0 0 4px; }
    .examples { display: flex; gap: 8px; flex-wrap: wrap; margin: 8px 0 4px; }
    .examples button { background: #eef5ee; color: #1d2b1f; border: 1px solid #b9cdb9; padding: 8px 12px; font-size: 0.9rem; }
    .examples button:disabled { background: #e0e0e0; color: #777; border-color: #ccc; }
  </style>
</head>
<body>
<main>
  <h1>TrashNet Waste Classifier</h1>
  <p>Upload a JPEG or PNG photo of a single waste item and press Classify.</p>
  <section class="classes">
    <h2>What this model can classify</h2>
    <ul>
      <li><b>cardboard</b> - boxes and card packaging</li>
      <li><b>glass</b> - bottles and jars</li>
      <li><b>metal</b> - cans and metal containers</li>
      <li><b>paper</b> - paper, newspaper, envelopes</li>
      <li><b>plastic</b> - bottles, containers, plastic packaging</li>
      <li><b>trash</b> - general non-recyclable waste</li>
    </ul>
    <p class="note">The model expects a photo of <b>one</b> waste item and returns a single label for the whole image. Mixed piles containing several materials (for example plastic, cans and paper together) are outside the training setup, so the result will usually reflect only the dominant material. Other images (for example people, animals, or cars) will still be assigned one of these six labels and may get a high confidence score.</p>
  </section>
  <section class="examples-box">
    <h2>No single-item photo handy?</h2>
    <p class="note">Click one of these single-item photos to load it and classify it:</p>
    <div class="examples">
      <button type="button" class="example" data-class="plastic">Plastic bottle</button>
      <button type="button" class="example" data-class="metal">Metal can</button>
      <button type="button" class="example" data-class="glass">Glass bottle</button>
    </div>
  </section>
  <input id="file" type="file" accept="image/jpeg,image/png">
  <img id="preview" alt="Selected image" hidden>
  <button id="go" type="button" disabled>Classify</button>
  <p id="status"></p>
  <div id="result" class="result" hidden>
    <div class="label" id="label"></div>
    <div id="confidence"></div>
    <ul id="probs"></ul>
    <div id="version"></div>
  </div>
</main>
<script>
const input = document.getElementById("file");
const button = document.getElementById("go");
const preview = document.getElementById("preview");
const statusEl = document.getElementById("status");
const resultEl = document.getElementById("result");
const labelEl = document.getElementById("label");
const confidenceEl = document.getElementById("confidence");
const probsEl = document.getElementById("probs");
const versionEl = document.getElementById("version");

const exampleButtons = document.querySelectorAll(".example");
let currentFile = null;

function setBusy(busy) {
  button.disabled = busy || !currentFile;
  exampleButtons.forEach((b) => { b.disabled = busy; });
}

function selectFile(file) {
  currentFile = file;
  resultEl.hidden = true;
  statusEl.textContent = "";
  if (!file) {
    preview.hidden = true;
    setBusy(false);
    return;
  }
  preview.src = URL.createObjectURL(file);
  preview.hidden = false;
  setBusy(false);
}

async function classifyFile(file) {
  if (!file) return;
  if (file.size > 5 * 1024 * 1024) {
    statusEl.textContent = "Image is too large (maximum 5 MB).";
    return;
  }
  setBusy(true);
  statusEl.textContent = "Classifying...";
  resultEl.hidden = true;
  try {
    const dataUrl = await new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result);
      reader.onerror = () => reject(reader.error);
      reader.readAsDataURL(file);
    });
    const base64 = dataUrl.split(",")[1];
    const res = await fetch("/predict", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({image_base64: base64})
    });
    const data = await res.json();
    if (!res.ok) {
      statusEl.textContent = "Error: " + (data.detail || res.status);
      return;
    }
    statusEl.textContent = "";
    labelEl.textContent = data.prediction;
    confidenceEl.textContent = "Confidence: " + (data.confidence * 100).toFixed(1) + "%";
    versionEl.textContent = "Model: " + data.model_version;
    probsEl.innerHTML = "";
    data.probabilities
      .map((p, i) => ({p, i}))
      .sort((a, b) => b.p - a.p)
      .forEach(({p, i}) => {
        const li = document.createElement("li");
        li.textContent = ["cardboard", "glass", "metal", "paper", "plastic", "trash"][i]
          + ": " + (p * 100).toFixed(1) + "%";
        probsEl.appendChild(li);
      });
    resultEl.hidden = false;
  } catch (err) {
    statusEl.textContent = "Request failed: " + err;
  } finally {
    setBusy(false);
  }
}

input.addEventListener("change", () => {
  selectFile(input.files[0] || null);
});

button.addEventListener("click", () => {
  classifyFile(currentFile);
});

exampleButtons.forEach((btn) => {
  btn.addEventListener("click", async () => {
    setBusy(true);
    statusEl.textContent = "Loading example...";
    resultEl.hidden = true;
    try {
      const res = await fetch("/examples/" + btn.dataset.class);
      if (!res.ok) throw new Error("HTTP " + res.status);
      const blob = await res.blob();
      input.value = "";
      selectFile(new File([blob], btn.dataset.class + "_example.jpg", {type: "image/jpeg"}));
      await classifyFile(currentFile);
    } catch (err) {
      statusEl.textContent = "Could not load example: " + err;
      setBusy(false);
    }
  });
});
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    return UPLOAD_PAGE


@app.get("/examples/{class_name}")
def example_image(class_name: str):
    if class_name not in CLASSES:
        raise HTTPException(status_code=404, detail="Unknown class")
    path = EXAMPLES_DIR / f"{class_name}_000.jpg"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Example image not found")
    return FileResponse(path, media_type="image/jpeg")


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
