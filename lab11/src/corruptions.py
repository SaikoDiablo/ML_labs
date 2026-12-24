import torch
from torchvision.transforms.functional import gaussian_blur

from data import normalize


def add_gaussian_noise(images, sigma, seed=42):
    """images are raw [0, 1] tensors."""
    if sigma == 0:
        return images.clone()
    generator = torch.Generator().manual_seed(seed)
    noise = torch.randn(images.shape, generator=generator)
    return (images + sigma * noise).clamp(0.0, 1.0)


def blur_images(images, radius):
    """Gaussian blur with kernel size 2*radius+1 and sigma=radius."""
    if radius == 0:
        return images.clone()
    kernel_size = 2 * int(radius) + 1
    return gaussian_blur(images, kernel_size=[kernel_size, kernel_size], sigma=[float(radius), float(radius)])


def change_brightness(images, factor):
    return (images * factor).clamp(0.0, 1.0)


def evaluate_accuracy(model, images, labels, batch_size=256):
    model.eval()
    correct = 0
    total = 0
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            batch = normalize(images[start:start + batch_size])
            logits = model(batch)
            preds = logits.argmax(dim=1)
            correct += (preds == labels[start:start + batch_size]).sum().item()
            total += len(batch)
    return correct / total


def evaluate_with_corruption(model, images, labels, corruption, value, seed=42, batch_size=256):
    if corruption == "clean":
        corrupted = images
    elif corruption == "noise":
        corrupted = add_gaussian_noise(images, value, seed=seed)
    elif corruption == "blur":
        corrupted = blur_images(images, value)
    elif corruption == "brightness":
        corrupted = change_brightness(images, value)
    else:
        raise ValueError(f"unknown corruption {corruption}")
    return evaluate_accuracy(model, corrupted, labels, batch_size=batch_size)
