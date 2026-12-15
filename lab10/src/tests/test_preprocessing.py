import numpy as np
import pytest

from src.preprocessing import (
    INPUT_DIM,
    InputValidationError,
    preprocess_raw,
    validate_image,
)


def test_validate_image_accepts_correct_shape():
    arr = validate_image([0.0] * INPUT_DIM)
    assert arr.shape == (1, 1, 28, 28)
    assert arr.dtype == np.float32


def test_validate_image_rejects_wrong_length():
    with pytest.raises(InputValidationError):
        validate_image([0.0] * 100)


def test_validate_image_rejects_out_of_range():
    bad = [0.0] * INPUT_DIM
    bad[0] = 10.0
    with pytest.raises(InputValidationError):
        validate_image(bad)


def test_validate_image_rejects_nan():
    bad = [0.0] * INPUT_DIM
    bad[0] = float("nan")
    with pytest.raises(InputValidationError):
        validate_image(bad)


def test_preprocess_raw_normalizes_pixels():
    raw = [0] * INPUT_DIM
    out = preprocess_raw(raw)
    assert out.shape == (1, 1, 28, 28)
    # 0/255 = 0 -> (0 - mean) / std
    assert out[0, 0, 0, 0] == pytest.approx((0.0 - 0.2860) / 0.3530, abs=1e-5)


def test_preprocess_raw_rejects_wrong_size():
    with pytest.raises(InputValidationError):
        preprocess_raw([0] * 10)
