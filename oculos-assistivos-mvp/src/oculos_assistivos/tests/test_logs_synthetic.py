"""Regression: valida schemas e valores de logs CSV com dados sinteticos (offline, sem camera)."""
import csv
import pathlib
import tempfile

import pytest

from oculos_assistivos.tests.test_log_format import (
    CAPTURE_COLUMNS,
    DETECT_COLUMNS,
    DEPTH_COLUMNS,
)


def _write_csv(path: pathlib.Path, columns: list[str], rows: list[list[str]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for row in rows:
            writer.writerow(row)


def test_synthetic_capture_columns():
    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / "capture_test.csv"
        _write_csv(
            path,
            CAPTURE_COLUMNS,
            [[0, "1.000000", "1.050000", "50.000", "15.00", 0]],
        )
        with open(path, newline="", encoding="utf-8") as f:
            cols = next(csv.reader(f))
        assert cols == CAPTURE_COLUMNS


def test_synthetic_detect_columns():
    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / "detect_test.csv"
        _write_csv(
            path,
            DETECT_COLUMNS,
            [[0, "1.000000", "0", "person", "0.85", "10.0", "20.0", "110.0", "120.0"]],
        )
        with open(path, newline="", encoding="utf-8") as f:
            cols = next(csv.reader(f))
        assert cols == DETECT_COLUMNS


def test_synthetic_depth_values_valid():
    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / "depth_test.csv"
        rows = [
            [0, "1.0", "30.0", "1.0", "5.0", "3.0"],
            [1, "2.0", "40.0", "2.0", "6.0", "4.0"],
            [2, "3.0", "35.0", "1.5", "5.5", "3.5"],
        ]
        _write_csv(path, DEPTH_COLUMNS, rows)
        with open(path, newline="", encoding="utf-8") as f:
            rows_read = list(csv.DictReader(f))
        assert rows_read, "log vazio"
        timestamps = [float(r["timestamp"]) for r in rows_read]
        assert timestamps == sorted(timestamps), "timestamps nao monotonicos"
        for i, r in enumerate(rows_read):
            ms = float(r["inferencia_ms"])
            dmin = float(r["depth_min"])
            dmax = float(r["depth_max"])
            dmean = float(r["depth_mean"])
            assert ms > 0, f"linha {i}: inferencia_ms<=0"
            assert dmin <= dmean <= dmax, f"linha {i}: min<=mean<=max violado"


def test_synthetic_depth_values_invalid_min_gt_mean():
    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / "depth_bad.csv"
        # depth_min > depth_mean -> invalido
        _write_csv(path, DEPTH_COLUMNS, [[0, "1.0", "30.0", "5.0", "6.0", "4.0"]])
        with open(path, newline="", encoding="utf-8") as f:
            rows_read = list(csv.DictReader(f))
        r = rows_read[0]
        assert not (
            float(r["depth_min"]) <= float(r["depth_mean"]) <= float(r["depth_max"])
        )
