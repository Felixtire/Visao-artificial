"""Regression: valida o resumo JSON do benchmark de FPS (scripts/semana1/benchmark_fps.py)."""
import json
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[3]  # oculos-assistivos-mvp/
LOG_DIR = ROOT / "data" / "logs"

EXPECTED_KEYS = [
    "benchmark_duration_s",
    "target_duration_s",
    "camera",
    "target_fps",
    "cuda_available",
    "fps_avg",
    "latency_avg_ms",
    "frames_captured",
    "timestamp",
]


def _latest_benchmark():
    files = sorted(LOG_DIR.glob("benchmark_*.json"))
    return files[-1] if files else None


def test_benchmark_summary_exists():
    assert LOG_DIR.is_dir(), "Diretorio data/logs nao existe"
    assert _latest_benchmark() is not None, "Nenhum benchmark_*.json encontrado em data/logs/"


def test_benchmark_summary_has_expected_keys():
    path = _latest_benchmark()
    if path is None:
        pytest.skip("Nenhum benchmark_*.json para validar")
    with open(path, encoding="utf-8") as f:
        summary = json.load(f)
    for key in EXPECTED_KEYS:
        assert key in summary, f"Chave ausente no benchmark: {key}"


def test_benchmark_summary_metrics_sane():
    path = _latest_benchmark()
    if path is None:
        pytest.skip("Nenhum benchmark_*.json para validar")
    with open(path, encoding="utf-8") as f:
        summary = json.load(f)
    frames = summary.get("frames_captured", 0)
    if frames > 0:
        assert summary["fps_avg"] > 0, "fps_avg deve ser positivo quando houver frames"
        assert summary["latency_avg_ms"] > 0, "latency_avg_ms deve ser positivo"
        assert summary["latency_avg_ms"] < 1000, "latencia media nao deve exceder 1s"
