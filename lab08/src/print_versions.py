import platform
import sys

packages = ["torch", "torchvision", "numpy", "pandas", "matplotlib", "onnx", "onnxruntime"]
print(f"Python: {sys.version}")
print(f"Platform: {platform.platform()}")
print()
for name in packages:
    try:
        mod = __import__(name)
        print(f"{name}=={getattr(mod, '__version__', 'unknown')}")
    except Exception as e:
        print(f"{name}: not installed ({e})")
try:
    import torch.backends.quantized
    print(f"quantized_engine={torch.backends.quantized.supported_engines}")
except Exception:
    pass
