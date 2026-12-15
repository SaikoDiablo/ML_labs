import torch.nn as nn
from torchvision import models


def build_model(num_classes=6):
    """MobileNetV3-Small with a fresh 6-class head (same as the baseline)."""
    model = models.mobilenet_v3_small(weights=None)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model
