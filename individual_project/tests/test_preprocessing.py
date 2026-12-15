import base64
import io

import numpy as np
import pytest
from PIL import Image

from src.preprocessing import (
    IMAGE_SIZE,
    MAX_BASE64_CHARS,
    InputValidationError,
    decode_image,
    prepare_image,
)


def make_png(size=(64, 64), color=(120, 80, 40)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_prepare_image_returns_normalized_tensor():
    tensor, meta = prepare_image(make_png())
    assert tuple(tensor.shape) == (1, 3, IMAGE_SIZE, IMAGE_SIZE)
    assert meta["width"] == 64 and meta["height"] == 64
    assert 0.0 <= meta["mean_pixel"] <= 1.0
    assert len(meta["sha256"]) == 32


def test_decode_image_resizes_to_rgb():
    img, raw = decode_image(make_png(size=(300, 200)))
    assert img.mode == "RGB"
    assert img.size == (300, 200)
    assert len(raw) > 0


def test_rejects_empty_payload():
    with pytest.raises(InputValidationError):
        decode_image("")


def test_rejects_invalid_base64():
    with pytest.raises(InputValidationError):
        decode_image("not-base64!!")


def test_rejects_non_image_bytes():
    payload = base64.b64encode(b"definitely not an image").decode("ascii")
    with pytest.raises(InputValidationError):
        decode_image(payload)


def test_rejects_too_small_image():
    with pytest.raises(InputValidationError):
        decode_image(make_png(size=(16, 16)))


def test_rejects_oversized_base64_string():
    with pytest.raises(InputValidationError):
        decode_image("A" * (MAX_BASE64_CHARS + 1))
