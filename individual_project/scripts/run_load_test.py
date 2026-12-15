import csv
import subprocess
import sys
import time
from pathlib import Path

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / "results"
HOST = "http://127.0.0.1:8000"
CONCURRENCY = [1, 10, 50, 100]
DURATION = "20s"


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


def parse_stats(path):
    with open(path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        if row.get("Name") == "Aggregated":
            return row
    return rows[0] if rows else {}


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "src.api:app", "--host", "127.0.0.1", "--port", "8000", "--log-level", "warning"],
        cwd=str(PROJECT_ROOT),
    )
    try:
        if not wait_health():
            raise RuntimeError("Service did not become healthy")
        print("Service is healthy")

        rows = []
        for c in CONCURRENCY:
            prefix = RESULTS / f"locust_c{c}"
            print(f"\nRunning Locust with {c} users for {DURATION} ...")
            cmd = [
                sys.executable, "-m", "locust", "-f", str(PROJECT_ROOT / "locustfile.py"),
                "--headless", "-u", str(c), "-r", str(c), "-t", DURATION,
                "--host", HOST, "--csv", str(prefix), "--only-summary", "--loglevel", "ERROR",
            ]
            subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=True)
            row = parse_stats(prefix.with_name(prefix.name + "_stats.csv"))
            rows.append({
                "concurrency": c,
                "requests": row.get("Request Count"),
                "failures": row.get("Failure Count"),
                "p50_ms": row.get("50%"),
                "p95_ms": row.get("95%"),
                "p99_ms": row.get("99%"),
                "requests_per_s": row.get("Requests/s"),
            })
            print(rows[-1])

        with open(RESULTS / "load_test.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nSaved {RESULTS / 'load_test.csv'}")
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()


if __name__ == "__main__":
    main()
