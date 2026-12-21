"""Camada espacial: estimativa de profundidade relativa, mapa 2.5D e alertas."""

from .alerts import (
    AlertConfig,
    AlertEngine,
    proximidade_relativa_pt,
    severity_for,
)
from .events import SpatialEvent
from .guidance import (
    FRASE_SEGURANCA_CAMINHO,
    descrever_caminho,
    ocupacao_zonas_caminho,
    proximidade_pt,
)
from .map2d5 import LocalMap2D5
from .obstacles import (
    DepthCalibrator,
    Detection,
    ObstacleObservation,
    bbox_center_depth,
    build_obstacle,
    horizontal_zone,
)
from .pipeline import FrameResult, SpatialPipeline
from .tracker import ObstacleTracker, Track, bbox_iou

__all__ = [
    "AlertConfig",
    "AlertEngine",
    "DepthCalibrator",
    "FRASE_SEGURANCA_CAMINHO",
    "Detection",
    "LocalMap2D5",
    "ObstacleObservation",
    "ObstacleTracker",
    "FrameResult",
    "SpatialEvent",
    "SpatialPipeline",
    "Track",
    "bbox_center_depth",
    "bbox_iou",
    "build_obstacle",
    "descrever_caminho",
    "horizontal_zone",
    "ocupacao_zonas_caminho",
    "proximidade_pt",
    "proximidade_relativa_pt",
    "severity_for",
]
