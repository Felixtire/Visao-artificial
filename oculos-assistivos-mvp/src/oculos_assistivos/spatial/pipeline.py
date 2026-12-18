"""Pipeline espacial: detecções + profundidade -> eventos + alertas + mapa 2.5D.

Usado tanto pelo script ao vivo quanto pelo modo sintético/replay, para que a
lógica seja idêntica nos dois caminhos.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .alerts import AlertConfig, AlertEngine, severity_for
from .events import SpatialEvent
from .map2d5 import LocalMap2D5
from .obstacles import (
    DepthCalibrator,
    Detection,
    ObstacleObservation,
    build_obstacle,
)
from .tracker import ObstacleTracker


@dataclass
class FrameResult:
    frame_id: int
    timestamp: float
    obstacles: list[ObstacleObservation]
    track_ids: list[int]
    events: list[SpatialEvent]
    alerts: list[tuple[SpatialEvent, str]]
    map_summary: str


@dataclass
class SpatialPipeline:
    source: str = "yolo+midas"
    calibrator: DepthCalibrator = field(default_factory=DepthCalibrator)
    tracker: ObstacleTracker = field(default_factory=ObstacleTracker)
    alert_engine: AlertEngine = field(default_factory=AlertEngine)
    local_map: LocalMap2D5 = field(default_factory=LocalMap2D5)

    def __init__(
        self,
        source: str = "yolo+midas",
        calibrator: DepthCalibrator | None = None,
        alert_config: AlertConfig | None = None,
        iou_threshold: float = 0.3,
    ) -> None:
        self.source = source
        self.calibrator = calibrator or DepthCalibrator()
        self.tracker = ObstacleTracker(iou_threshold=iou_threshold)
        self.alert_engine = AlertEngine(alert_config)
        self.local_map = LocalMap2D5()

    def process_frame(
        self,
        frame_id: int,
        timestamp: float,
        detections: list[Detection],
        depth_map: np.ndarray,
        depth_min: float,
        depth_max: float,
        frame_width: int,
    ) -> FrameResult:
        obstacles = [
            build_obstacle(
                det, depth_map, depth_min, depth_max, frame_width, self.calibrator
            )
            for det in detections
        ]
        assigned = self.tracker.update(obstacles)
        track_ids = [tid for _, tid in assigned]
        self.local_map.update(assigned)

        events: list[SpatialEvent] = []
        alerts: list[tuple[SpatialEvent, str]] = []
        for obs, track_id in assigned:
            severity = severity_for(
                obs.distance_m, obs.rel_proximity, obs.distance_is_metric
            )
            track = next((t for t in self.tracker.tracks if t.track_id == track_id), None)
            approaching = bool(track.approaching) if track else False
            if severity is None:
                continue
            event = SpatialEvent(
                frame_id=frame_id,
                timestamp=timestamp,
                source=self.source,
                type="obstacle_approaching" if approaching else "obstacle_detected",
                class_name=obs.class_name,
                confidence=obs.confidence,
                zone=obs.zone,
                distance_m=round(obs.distance_m, 3),
                distance_is_metric=obs.distance_is_metric,
                severity=severity,
                track_id=track_id,
                bbox_xyxy=obs.bbox_xyxy,
                data={
                    "rel_proximity": round(obs.rel_proximity, 4),
                    "approaching": approaching,
                    "depth_raw": round(obs.depth_raw, 4),
                },
            )
            events.append(event)
            message = self.alert_engine.evaluate(event)
            if message:
                alerts.append((event, message))

        return FrameResult(
            frame_id=frame_id,
            timestamp=timestamp,
            obstacles=obstacles,
            track_ids=track_ids,
            events=events,
            alerts=alerts,
            map_summary=self.local_map.summary_pt(),
        )
