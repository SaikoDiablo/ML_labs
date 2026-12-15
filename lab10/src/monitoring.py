import hashlib
import json
import threading
import time
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

REFERENCE_PATH = Path(__file__).resolve().parents[1] / "results" / "reference_stats.json"
LOGS_DIR = Path(__file__).resolve().parents[1] / "results" / "logs"
REQUESTS_LOG = LOGS_DIR / "requests.jsonl"
ALERTS_LOG = LOGS_DIR / "alerts.jsonl"

_WRITE_LOCK = threading.Lock()

PSI_ALERT = 0.2
KS_ALPHA = 0.01


def _ensure_dirs():
    LOGS_DIR.mkdir(parents=True, exist_ok=True)


def input_hash(image):
    arr = np.asarray(image, dtype=np.float32)
    return hashlib.sha256(arr.tobytes()).hexdigest()[:32]


def image_mean(image):
    return float(np.asarray(image, dtype=np.float32).mean())


def log_request(record):
    _ensure_dirs()
    line = json.dumps(record) + "\n"
    with _WRITE_LOCK:
        with open(REQUESTS_LOG, "a", encoding="utf-8") as f:
            f.write(line)


def log_alert(alert):
    _ensure_dirs()
    line = json.dumps(alert) + "\n"
    with _WRITE_LOCK:
        with open(ALERTS_LOG, "a", encoding="utf-8") as f:
            f.write(line)


def _read_jsonl(path, limit=None):
    if not path.exists():
        return []
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                # A half-written line can appear if the process died mid-write.
                continue
    return rows[-limit:] if limit else rows


def read_alerts(limit=None):
    return _read_jsonl(ALERTS_LOG, limit)


def read_requests(limit=None):
    return _read_jsonl(REQUESTS_LOG, limit)


def build_reference_stats(images, num_bins=10):
    """Build reference distribution from an array of images (N, 784)."""
    imgs = np.asarray(images, dtype=np.float32)
    means = imgs.mean(axis=1)
    hist, edges = np.histogram(means, bins=num_bins, density=False)
    total = hist.sum()
    props = (hist / total).tolist() if total else [1.0 / num_bins] * num_bins
    sample = means[:1000] if means.size > 1000 else means
    return {
        "num_images": int(imgs.shape[0]),
        "mean_of_means": float(means.mean()),
        "std_of_means": float(means.std()),
        "bin_edges": [float(e) for e in edges],
        "bin_proportions": [float(p) for p in props],
        "reference_means_sample": [float(m) for m in sample],
    }


def load_reference_stats(path=REFERENCE_PATH):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def population_stability_index(reference_props, actual_props, eps=1e-6):
    ref = np.asarray(reference_props, dtype=np.float64)
    act = np.asarray(actual_props, dtype=np.float64)
    ref = np.clip(ref, eps, None)
    act = np.clip(act, eps, None)
    ref = ref / ref.sum()
    act = act / act.sum()
    return float(np.sum((act - ref) * np.log(act / ref)))


def check_drift(recent_images, reference=None):
    """Compare recent inputs against the reference distribution."""
    if reference is None:
        reference = load_reference_stats()
    recent = np.asarray(recent_images, dtype=np.float32)
    if recent.ndim == 1:
        recent = recent.reshape(1, -1)
    recent_means = recent.mean(axis=1)

    # For KS we need the original per-image means of the reference. Rebuild from
    # stored summary is not possible, so store a sample of reference means too.
    ref_means = np.asarray(reference.get("reference_means_sample", []), dtype=np.float32)
    if ref_means.size >= 2:
        ks_stat, ks_p = ks_2samp(ref_means, recent_means)
        ks_stat, ks_p = float(ks_stat), float(ks_p)
    else:
        ks_stat, ks_p = None, None

    hist, _ = np.histogram(recent_means, bins=np.asarray(reference["bin_edges"], dtype=np.float64))
    total = hist.sum()
    actual_props = (hist / total).tolist() if total else [0.0] * len(hist)
    psi = population_stability_index(reference["bin_proportions"], actual_props)

    drift = False
    reasons = []
    if ks_p is not None and ks_p < KS_ALPHA:
        drift = True
        reasons.append(f"KS p-value {ks_p:.4g} < {KS_ALPHA}")
    if psi > PSI_ALERT:
        drift = True
        reasons.append(f"PSI {psi:.3f} > {PSI_ALERT}")

    result = {
        "timestamp": time.time(),
        "n_recent": int(recent.shape[0]),
        "ks_stat": ks_stat,
        "ks_p_value": ks_p,
        "psi": psi,
        "drift": bool(drift),
        "reasons": reasons,
    }
    if drift:
        log_alert(result)
    return result


def retraining_decision(drift_history, accuracy_drop):
    """Retraining policy: 3 consecutive drift alerts or accuracy drop > 5%."""
    consecutive = 0
    for alert in reversed(drift_history):
        if alert.get("drift"):
            consecutive += 1
        else:
            break
    reasons = []
    if consecutive >= 3:
        reasons.append(f"{consecutive} consecutive drift alerts")
    if accuracy_drop is not None and accuracy_drop > 0.05:
        reasons.append(f"accuracy drop {accuracy_drop:.3f} > 0.05")
    return {
        "retrain": bool(reasons),
        "consecutive_drift_alerts": consecutive,
        "reasons": reasons,
    }
