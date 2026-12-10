"""Regression: verify YOLO model weights are present."""
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[3]  # oculos-assistivos-mvp/
MODEL_WEIGHTS = ["yolo11n.pt", "yolov8n.pt"]


def test_model_weights_present():
    for name in MODEL_WEIGHTS:
        path = ROOT / name
        assert path.is_file(), f"Missing model weight: {path}"
