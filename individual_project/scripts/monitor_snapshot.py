import json
import subprocess
import sys
import time
from pathlib import Path

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / "results"
HOST = "http://127.0.0.1:8000"


def wait_health(timeout=90):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if httpx.get(f"{HOST}/health", timeout=2.0).status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "src.api:app", "--host", "127.0.0.1", "--port", "8000", "--log-level", "warning"],
        cwd=str(PROJECT_ROOT),
    )
    try:
        if not wait_health():
            raise RuntimeError("Service did not become healthy")
        snapshot = {
            "health": httpx.get(f"{HOST}/health", timeout=10).json(),
            "drift": httpx.get(f"{HOST}/monitor/drift", params={"limit": 200}, timeout=60).json(),
            "retraining_policy": httpx.get(f"{HOST}/monitor/retraining-policy", timeout=10).json(),
        }
        with open(RESULTS / "monitor_endpoints.json", "w", encoding="utf-8") as f:
            json.dump(snapshot, f, indent=2)
        print(json.dumps(snapshot, indent=2))
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()


if __name__ == "__main__":
    main()
