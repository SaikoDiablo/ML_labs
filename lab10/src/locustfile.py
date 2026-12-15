import random
import sys
from pathlib import Path

from locust import HttpUser, between, task

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import load_normalized_images

IMAGES, _ = load_normalized_images(train=False, limit=200)


class PredictUser(HttpUser):
    wait_time = between(0.001, 0.01)

    @task
    def predict(self):
        image = IMAGES[random.randrange(len(IMAGES))]
        self.client.post("/predict", json={"image": image.tolist()})
