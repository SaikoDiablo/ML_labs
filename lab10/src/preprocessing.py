import numpy as np

INPUT_DIM = 784
MEAN = 0.2860
STD = 0.3530
VALUE_MIN = -3.0
VALUE_MAX = 3.0


class InputValidationError(ValueError):
    pass


def validate_image(image):
    if not isinstance(image, (list, tuple)):
        raise InputValidationError("'image' must be a list of 784 floats")
    if len(image) != INPUT_DIM:
        raise InputValidationError(
            f"'image' must contain exactly {INPUT_DIM} values (28x28), got {len(image)}"
        )
    try:
        arr = np.asarray(image, dtype=np.float32)
    except (TypeError, ValueError):
        raise InputValidationError("'image' must contain only numeric values")
    if not np.all(np.isfinite(arr)):
        raise InputValidationError("'image' contains NaN or infinite values")
    if float(arr.min()) < VALUE_MIN or float(arr.max()) > VALUE_MAX:
        raise InputValidationError(
            f"'image' values must be in [{VALUE_MIN}, {VALUE_MAX}] after normalization; "
            f"got min={float(arr.min()):.3f}, max={float(arr.max()):.3f}"
        )
    return arr.reshape(1, 1, 28, 28)


def preprocess_raw(pixels):
    """Convert raw 0-255 Fashion-MNIST pixels into the normalized 28x28 tensor."""
    arr = np.asarray(pixels, dtype=np.float32)
    if arr.size != INPUT_DIM:
        raise InputValidationError(f"Expected {INPUT_DIM} raw pixels, got {arr.size}")
    arr = arr / 255.0
    arr = (arr - MEAN) / STD
    return arr.reshape(1, 1, 28, 28)
