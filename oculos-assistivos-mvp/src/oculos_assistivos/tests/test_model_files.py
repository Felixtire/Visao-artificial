"""Regression: verify YOLO model weights are present when pre-downloaded."""
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[3]  # oculos-assistivos-mvp/
MODEL_WEIGHTS = ["yolo11n.pt", "yolov8n.pt"]


def test_model_weights_present():
    missing = [name for name in MODEL_WEIGHTS if not (ROOT / name).is_file()]
    if missing:
        pytest.skip(
            "Pesos do YOLO nao pre-baixados na raiz do projeto "
            f"(ausentes: {', '.join(missing)}). O ultralytics baixa-os sob demanda."
        )
    for name in MODEL_WEIGHTS:
        assert (ROOT / name).is_file(), f"Missing model weight: {ROOT / name}"
