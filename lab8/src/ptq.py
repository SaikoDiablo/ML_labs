import copy
import platform

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def get_quant_backend():
    # Intel/AMD -> fbgemm, Apple Silicon -> qnnpack; fall back to supported engine
    supported = list(getattr(torch.backends.quantized, "supported_engines", []))
    machine = platform.machine().lower()
    system = platform.system().lower()
    preferred = "qnnpack" if ("arm" in machine or "aarch64" in machine or (system == "darwin" and "arm" in machine)) else "fbgemm"
    if preferred in supported:
        return preferred
    for eng in ["fbgemm", "qnnpack"]:
        if eng in supported:
            return eng
    return supported[0] if supported else "none"


def apply_dynamic_quantization(model):
    """Task 2: Post-training dynamic quantization (typically quantizes Linear layers)."""
    model_cpu = copy.deepcopy(model).cpu().eval()
    qmodel = torch.ao.quantization.quantize_dynamic(
        model_cpu,
        {nn.Linear},
        dtype=torch.qint8
    )
    return qmodel


class StaticQuantWrapper(nn.Module):
    """Wrapper to add Quant/DeQuant stubs for static quantization eager/fx compatibility."""

    def __init__(self, model):
        super().__init__()
        self.quant = torch.ao.quantization.QuantStub()
        self.model = model
        self.dequant = torch.ao.quantization.DeQuantStub()

    def forward(self, x):
        x = self.quant(x)
        x = self.model(x)
        x = self.dequant(x)
        return x


def fuse_model_for_static(model):
    """Fuse Conv+ReLU and Linear+ReLU where possible (in-place on copy)."""
    m = copy.deepcopy(model).cpu().eval()
    # Fuse features: (Conv,ReLU), (Conv,ReLU)
    # Our OversizedCNN/StudentCNN use Sequential with [Conv,ReLU,Conv,ReLU,Pool,Conv,ReLU,Pool] / etc.
    # We'll fuse by index patterns.
    def fuse_seq(seq):
        # fuse adjacent Conv/Linear + ReLU
        children = list(seq.named_children())
        i = 0
        while i < len(children) - 1:
            name, mod = children[i]
            name2, mod2 = children[i + 1]
            if isinstance(mod, (nn.Conv2d, nn.Linear)) and isinstance(mod2, nn.ReLU):
                torch.ao.quantization.fuse_modules(seq, [str(name), str(name2)], inplace=True)
                children = list(seq.named_children())
            i += 1

    if hasattr(m, "features") and isinstance(m.features, nn.Sequential):
        fuse_seq(m.features)
    if hasattr(m, "classifier") and isinstance(m.classifier, nn.Sequential):
        fuse_seq(m.classifier)
    return m


def apply_static_quantization(model, calib_loader: DataLoader, backend=None):
    """Task 3: Static PTQ with calibration on representative subset."""
    backend = backend or get_quant_backend()
    torch.backends.quantized.engine = backend

    m = fuse_model_for_static(model)
    m = StaticQuantWrapper(m)
    m.qconfig = torch.ao.quantization.get_default_qconfig(backend)
    torch.ao.quantization.prepare(m, inplace=True)

    m.eval()
    with torch.inference_mode():
        for x, _ in calib_loader:
            m(x.cpu())
    torch.ao.quantization.convert(m, inplace=True)
    return m, backend
