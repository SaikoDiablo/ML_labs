import platform
import sys

packages = ["torch", "torchvision", "numpy", "matplotlib"]
print(f"Python: {sys.version}")
print(f"Platform: {platform.platform()}")
print()
for name in packages:
    try:
        mod = __import__(name)
        print(f"{name}=={getattr(mod, '__version__', 'unknown')}")
    except Exception as e:
        print(f"{name}: not installed ({e})")
