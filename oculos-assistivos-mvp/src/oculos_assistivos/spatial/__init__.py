"""Camada espacial: estimativa de profundidade relativa, mapa 2.5D e alertas."""

from .alerts import AlertConfig, AlertEngine, severity_for
from .events import SpatialEvent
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
    "horizontal_zone",
    "severity_for",
]
