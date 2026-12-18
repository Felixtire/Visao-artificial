"""Eventos estruturados emitidos pelo módulo espacial.

Contrato (espelha o PDF do plano — seção 13, "Contrato de evento recomendado"):
timestamp, source, type, confidence, position, severity, data.
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass, field, asdict
from typing import Any

VALID_SEVERITIES = ("info", "warning", "critical")
VALID_ZONES = ("left", "center", "right")


@dataclass
class SpatialEvent:
    """Evento espacial produzido a partir de detecção + profundidade."""

    frame_id: int
    timestamp: float
    source: str  # ex.: "yolo11n+midas_small"
    type: str  # ex.: "obstacle_detected"
    class_name: str
    confidence: float
    zone: str  # left | center | right
    distance_m: float  # estimativa (pode ser relativa se não calibrado)
    distance_is_metric: bool
    severity: str  # info | warning | critical
    track_id: int | None = None
    bbox_xyxy: tuple[float, float, float, float] | None = None
    data: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.zone not in VALID_ZONES:
            raise ValueError(f"zone inválida: {self.zone}")
        if self.severity not in VALID_SEVERITIES:
            raise ValueError(f"severity inválida: {self.severity}")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["bbox_xyxy"] = list(self.bbox_xyxy) if self.bbox_xyxy else None
        d["iso_time"] = datetime.datetime.fromtimestamp(self.timestamp).isoformat(
            timespec="milliseconds"
        )
        return d
