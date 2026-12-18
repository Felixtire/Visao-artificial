"""Conversão de detecções + profundidade em obstáculos posicionados.

Premissas honestas:
- MiDaS entrega profundidade *inversa* relativa (valores maiores = mais perto),
  sem escala métrica. `calibrate` ajusta um fator k tal que distancia_m ≈ k / depth.
- Sem calibração, operamos em modo relativo: a zona (left/center/right) e a ordem
  de proximidade são confiáveis; o valor em metros é uma aproximação e
  `distance_is_metric=False`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Miolo da caixa usado para amostrar profundidade (ignora bordas/fundo)
CENTER_CROP = 0.5
# Fração da pilha usada como estimativa robusta (mediana dos pixels centrais)


@dataclass
class Detection:
    frame_id: int
    timestamp: float
    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass
class DepthSample:
    frame_id: int
    timestamp: float
    inferencia_ms: float
    depth_min: float
    depth_max: float
    depth_mean: float


@dataclass
class ObstacleObservation:
    frame_id: int
    timestamp: float
    class_name: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    zone: str  # left | center | right
    center_x_norm: float  # 0..1 na largura do frame
    depth_raw: float  # valor cru da mediana central (inverso: maior = perto)
    distance_m: float  # estimativa (métrica se calibrado, senão relativa)
    distance_is_metric: bool
    rel_proximity: float  # 0..1, 1 = muito perto (normalizado no frame)


def horizontal_zone(cx_norm: float) -> str:
    """Divide o frame em terços verticais: esquerda, centro, direita."""
    if cx_norm < 1.0 / 3.0:
        return "left"
    if cx_norm < 2.0 / 3.0:
        return "center"
    return "right"


def bbox_center_depth(depth_map: np.ndarray, det: Detection) -> float:
    """Mediana da profundidade no miolo da bounding box (robusto a outliers)."""
    h, w = depth_map.shape[:2]
    bw = det.x2 - det.x1
    bh = det.y2 - det.y1
    cx = (det.x1 + det.x2) / 2.0
    cy = (det.y1 + det.y2) / 2.0
    half_w = bw * CENTER_CROP / 2.0
    half_h = bh * CENTER_CROP / 2.0
    x0 = int(max(0, cx - half_w))
    x1 = int(min(w, cx + half_w))
    y0 = int(max(0, cy - half_h))
    y1 = int(min(h, cy + half_h))
    if x1 <= x0 or y1 <= y0:
        x0, x1 = int(max(0, det.x1)), int(min(w, det.x2))
        y0, y1 = int(max(0, det.y1)), int(min(h, det.y2))
    patch = depth_map[y0:y1, x0:x1]
    if patch.size == 0:
        return float(depth_map.mean())
    return float(np.median(patch))


def normalize_proximity(depth_value: float, depth_min: float, depth_max: float) -> float:
    """Converte profundidade inversa em proximidade 0..1 (1 = mais perto)."""
    span = depth_max - depth_min
    if span <= 1e-9:
        return 0.5
    return float(np.clip((depth_value - depth_min) / span, 0.0, 1.0))


class DepthCalibrator:
    """Calibração opcional profundidade-relativa -> metros.

    Ao medir um objeto a uma distância conhecida d (metros) com leitura crua r,
    guarda k = d * r, pois distancia ≈ k / depth. Sem calibração retorna
    distância relativa normalizada e `is_metric=False`.
    """

    def __init__(self, k: float | None = None) -> None:
        self.k = k

    @property
    def is_metric(self) -> bool:
        return self.k is not None and self.k > 0

    def calibrate(self, raw_depth: float, known_distance_m: float) -> None:
        if raw_depth <= 0:
            raise ValueError("raw_depth deve ser > 0")
        if known_distance_m <= 0:
            raise ValueError("known_distance_m deve ser > 0")
        self.k = known_distance_m * raw_depth

    def to_meters(self, raw_depth: float, proximity: float | None = None) -> float:
        if self.is_metric:
            return float(self.k / max(raw_depth, 1e-6))
        # Fallback relativo: mapeia proximidade 0..1 para 10 m..0.3 m (não métrico).
        prox = 0.5 if proximity is None else float(np.clip(proximity, 0.0, 1.0))
        return 0.3 + (1.0 - prox) * 9.7


def build_obstacle(
    det: Detection,
    depth_map: np.ndarray,
    depth_min: float,
    depth_max: float,
    frame_width: int,
    calibrator: DepthCalibrator | None = None,
) -> ObstacleObservation:
    cx = (det.x1 + det.x2) / 2.0
    cx_norm = float(np.clip(cx / max(frame_width, 1), 0.0, 1.0))
    raw = bbox_center_depth(depth_map, det)
    prox = normalize_proximity(raw, depth_min, depth_max)
    calib = calibrator or DepthCalibrator()
    return ObstacleObservation(
        frame_id=det.frame_id,
        timestamp=det.timestamp,
        class_name=det.class_name,
        confidence=det.confidence,
        bbox_xyxy=(det.x1, det.y1, det.x2, det.y2),
        zone=horizontal_zone(cx_norm),
        center_x_norm=cx_norm,
        depth_raw=raw,
        distance_m=calib.to_meters(raw, prox),
        distance_is_metric=calib.is_metric,
        rel_proximity=prox,
    )
