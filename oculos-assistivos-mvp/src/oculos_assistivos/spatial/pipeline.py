"""Pipeline espacial: detecções + profundidade -> eventos + alertas + mapa 2.5D.

Usado tanto pelo script ao vivo quanto pelo modo sintético/replay, para que a
lógica seja idêntica nos dois caminhos.

Aceita dois formatos de profundidade:
- `DepthFrame` do pacote `depth` (recomendado): quando métrico usa `depth_m`
  em metros aproximados (`distance_is_metric=True`); quando relativo converte
  com `para_mapa_inverso_legado()`;
- `np.ndarray` no formato legado (`depth_is_metric=False`) ou em metros na
  convenção canônica com `depth_is_metric=True`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..depth.base import DepthFrame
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

# Faixa de referência (m) usada só para normalizar `rel_proximity` no modo
# métrico quando o chamador não informa uma faixa própria.
_METRIC_REF_MIN_M = 0.3
_METRIC_REF_MAX_M = 8.0


@dataclass
class FrameResult:
    frame_id: int
    timestamp: float
    obstacles: list[ObstacleObservation]
    track_ids: list[int]
    events: list[SpatialEvent]
    alerts: list[tuple[SpatialEvent, str]]
    map_summary: str
    depth_is_metric: bool = False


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
        depth_map: np.ndarray | DepthFrame,
        depth_min: float = 0.0,
        depth_max: float = 1.0,
        frame_width: int | None = None,
        *,
        depth_is_metric: bool = False,
    ) -> FrameResult:
        if isinstance(depth_map, DepthFrame):
            df = depth_map
            if frame_width is None:
                frame_width = df.width
            if df.is_metric and df.depth_m is not None:
                depth_map = df.depth_m
                depth_is_metric = True
                depth_min, depth_max = _METRIC_REF_MIN_M, _METRIC_REF_MAX_M
            else:
                depth_map = df.para_mapa_inverso_legado()
                depth_is_metric = False
                depth_min, depth_max = 0.0, 1.0
        else:
            if frame_width is None:
                frame_width = int(np.asarray(depth_map).shape[1])
            if depth_is_metric and not (
                depth_max > 1.0 and (depth_max - depth_min) >= 1.0
            ):
                depth_min, depth_max = _METRIC_REF_MIN_M, _METRIC_REF_MAX_M
        width = int(frame_width or 1)

        obstacles = [
            build_obstacle(
                det,
                depth_map,
                depth_min,
                depth_max,
                width,
                self.calibrator,
                depth_is_metric=depth_is_metric,
            )
            for det in detections
        ]
        assigned = self.tracker.update(obstacles)
        # Mantém track_ids alinhado por índice com `obstacles` (a ordem de
        # `assigned` é matches primeiro, depois trilhas novas, podendo diferir
        # da ordem das detecções). O contador de pessoas depende desse alinhamento.
        trilha_por_obs = {id(obs): tid for obs, tid in assigned}
        track_ids = [trilha_por_obs[id(obs)] for obs in obstacles]
        self.local_map.update(assigned)

        events: list[SpatialEvent] = []
        alerts: list[tuple[SpatialEvent, str]] = []
        for obs, track_id in assigned:
            severity = severity_for(
                obs.distance_m, obs.rel_proximity, obs.distance_is_metric
            )
            track = next(
                (t for t in self.tracker.tracks if t.track_id == track_id), None
            )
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
                    "distance_is_metric": bool(obs.distance_is_metric),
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
            depth_is_metric=depth_is_metric,
        )
