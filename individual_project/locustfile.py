import json
import random
import sys
from pathlib import Path

from locust import HttpUser, between, task

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import base64

GOLDEN_DIR = PROJECT_ROOT / "tests" / "data" / "golden"
# Use the whole golden set as the payload pool so request traffic looks like
# real test images instead of one repeated image per class.
PAYLOADS = [
    base64.b64encode(p.read_bytes()).decode("ascii")
    for p in sorted(GOLDEN_DIR.glob("*.jpg"))
]


class PredictUser(HttpUser):
    wait_time = between(0.001, 0.01)

    @task
    def predict(self):
        payload = PAYLOADS[random.randrange(len(PAYLOADS))]
        self.client.post("/predict", json={"image_base64": payload})
