import base64
import binascii
import hashlib
import io

import numpy as np
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

from src.utils import IMAGENET_MEAN, IMAGENET_STD

IMAGE_SIZE = 224
MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_BASE64_CHARS = 7 * 1024 * 1024
MIN_SIDE = 32

_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


class InputValidationError(ValueError):
    pass


def decode_image(image_base64):
    """Decode a base64 payload into an RGB PIL image plus its raw bytes."""
    if not isinstance(image_base64, str) or not image_base64.strip():
        raise InputValidationError("'image_base64' must be a non-empty base64 string")
    if len(image_base64) > MAX_BASE64_CHARS:
        raise InputValidationError(
            f"'image_base64' is too large ({len(image_base64)} chars, max {MAX_BASE64_CHARS})"
        )
    try:
        raw = base64.b64decode(image_base64, validate=True)
    except (binascii.Error, ValueError):
        raise InputValidationError("'image_base64' is not valid base64 data")
    if not raw:
        raise InputValidationError("'image_base64' decoded to zero bytes")
    if len(raw) > MAX_IMAGE_BYTES:
        raise InputValidationError(
            f"decoded image is too large ({len(raw)} bytes, max {MAX_IMAGE_BYTES})"
        )
    try:
        img = Image.open(io.BytesIO(raw))
        img.load()
    except (UnidentifiedImageError, OSError):
        raise InputValidationError("decoded payload is not a readable image (expected JPEG or PNG)")

    img = img.convert("RGB")
    if min(img.size) < MIN_SIDE:
        raise InputValidationError(
            f"image is too small ({img.size[0]}x{img.size[1]}, minimum side {MIN_SIDE}px)"
        )
    return img, raw


def image_to_tensor(img):
    return _transform(img).unsqueeze(0)


def prepare_image(image_base64):
    """Base64 image -> normalized (1, 3, 224, 224) tensor plus request metadata."""
    img, raw = decode_image(image_base64)
    tensor = image_to_tensor(img)
    pixels = np.asarray(img, dtype=np.float32) / 255.0
    meta = {
        "sha256": hashlib.sha256(raw).hexdigest()[:32],
        "bytes": len(raw),
        "width": int(img.size[0]),
        "height": int(img.size[1]),
        "mean_pixel": float(pixels.mean()),
    }
    return tensor, meta
