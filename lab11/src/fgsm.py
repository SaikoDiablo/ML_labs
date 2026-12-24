import torch
import torch.nn.functional as F

from data import normalize


def fgsm_perturb(model, images_raw, labels, epsilon, batch_size=256):
    """Untargeted FGSM on raw [0, 1] images. Returns adversarial images clipped to [0, 1]."""
    model.eval()
    adversarial = []
    for start in range(0, len(images_raw), batch_size):
        x = images_raw[start:start + batch_size].clone().detach().requires_grad_(True)
        y = labels[start:start + batch_size]
        logits = model(normalize(x))
        loss = F.cross_entropy(logits, y)
        grad = torch.autograd.grad(loss, x)[0]
        x_adv = (x + epsilon * grad.sign()).clamp(0.0, 1.0)
        adversarial.append(x_adv.detach())
    return torch.cat(adversarial)


def accuracy(model, images_raw, labels, batch_size=256):
    model.eval()
    correct = 0
    with torch.inference_mode():
        for start in range(0, len(images_raw), batch_size):
            batch = normalize(images_raw[start:start + batch_size])
            logits = model(batch)
            correct += (logits.argmax(dim=1) == labels[start:start + batch_size]).sum().item()
    return correct / len(images_raw)
