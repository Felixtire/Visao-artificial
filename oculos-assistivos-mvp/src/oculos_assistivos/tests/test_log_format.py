"""Regression: validate existing CSV log schemas."""
import csv
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[3]  # oculos-assistivos-mvp/
LOG_DIR = ROOT / "data" / "logs"

CAPTURE_COLUMNS = [
    "frame_id",
    "timestamp_captura",
    "timestamp_exibicao",
    "latencia_ms",
    "fps_instante",
    "dropped",
]
DETECT_COLUMNS = [
    "frame_id",
    "timestamp",
    "class_id",
    "class_name",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
]


def _first_row(path: pathlib.Path) -> list[str]:
    with open(path, newline="", encoding="utf-8") as f:
        return next(csv.reader(f), [])


def test_capture_logs_have_expected_columns():
    for path in sorted(LOG_DIR.glob("capture_*.csv")):
        columns = _first_row(path)
        assert columns == CAPTURE_COLUMNS, f"{path.name}: unexpected columns {columns}"


def test_detect_logs_have_expected_columns():
    for path in sorted(LOG_DIR.glob("detect_*.csv")):
        columns = _first_row(path)
        assert columns == DETECT_COLUMNS, f"{path.name}: unexpected columns {columns}"
