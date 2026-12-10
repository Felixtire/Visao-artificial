"""Regression: verify all core dependencies import cleanly."""
import importlib

MODULES = ["cv2", "numpy", "torch", "ultralytics", "psutil", "pytest"]


def test_core_dependencies_import():
    for module_name in MODULES:
        importlib.import_module(module_name)
