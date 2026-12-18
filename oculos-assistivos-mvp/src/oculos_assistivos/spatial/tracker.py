"""Rastreamento simples de obstáculos entre frames (IoU + proximidade).

Não é um tracker SORT completo; é o mínimo para estabilizar alertas e reduzir
duplicatas, que é o objetivo da Semana 4.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .obstacles import ObstacleObservation


def bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


@dataclass
class Track:
    track_id: int
    class_name: str
    bbox_xyxy: tuple[float, float, float, float]
    zone: str
    last_seen: float
    hits: int = 1
    misses: int = 0
    distance_m: float = 0.0
    rel_proximity: float = 0.0
    history: list[float] = field(default_factory=list)  # distance_m por frame

    @property
    def approaching(self) -> bool:
        """True se a distância caiu consistentemente nas últimas amostras."""
        if len(self.history) < 3:
            return False
        recent = self.history[-3:]
        return recent[0] > recent[1] > recent[2]


class ObstacleTracker:
    def __init__(self, iou_threshold: float = 0.3, max_misses: int = 5) -> None:
        self.iou_threshold = iou_threshold
        self.max_misses = max_misses
        self._tracks: dict[int, Track] = {}
        self._next_id = 1

    @property
    def tracks(self) -> list[Track]:
        return list(self._tracks.values())

    def update(self, observations: list[ObstacleObservation]) -> list[tuple[ObstacleObservation, int]]:
        """Associa observações a trilhas existentes; cria novas se necessário.

        Retorna lista de (observação, track_id).
        """
        unmatched_tracks = set(self._tracks)
        assigned: list[tuple[ObstacleObservation, int]] = []

        # Associa por IoU desc, mesma classe, guloso
        candidates: list[tuple[float, int, int]] = []
        obs_list = list(observations)
        for oi, obs in enumerate(obs_list):
            for tid in unmatched_tracks:
                tr = self._tracks[tid]
                if tr.class_name != obs.class_name:
                    continue
                iou = bbox_iou(tr.bbox_xyxy, obs.bbox_xyxy)
                if iou >= self.iou_threshold:
                    candidates.append((iou, oi, tid))
        candidates.sort(key=lambda c: c[0], reverse=True)

        used_obs: set[int] = set()
        used_tracks: set[int] = set()
        for iou, oi, tid in candidates:
            if oi in used_obs or tid in used_tracks:
                continue
            obs = obs_list[oi]
            tr = self._tracks[tid]
            tr.bbox_xyxy = obs.bbox_xyxy
            tr.zone = obs.zone
            tr.last_seen = obs.timestamp
            tr.hits += 1
            tr.misses = 0
            tr.distance_m = obs.distance_m
            tr.rel_proximity = obs.rel_proximity
            tr.history.append(obs.distance_m)
            tr.history = tr.history[-10:]
            assigned.append((obs, tid))
            used_obs.add(oi)
            used_tracks.add(tid)

        # Trilhas não associadas: incrementa misses e remove as expiradas
        for tid in list(self._tracks):
            if tid not in used_tracks:
                self._tracks[tid].misses += 1
                if self._tracks[tid].misses > self.max_misses:
                    del self._tracks[tid]

        # Observações sem trilha: cria nova
        for oi, obs in enumerate(obs_list):
            if oi in used_obs:
                continue
            tid = self._next_id
            self._next_id += 1
            self._tracks[tid] = Track(
                track_id=tid,
                class_name=obs.class_name,
                bbox_xyxy=obs.bbox_xyxy,
                zone=obs.zone,
                last_seen=obs.timestamp,
                distance_m=obs.distance_m,
                rel_proximity=obs.rel_proximity,
                history=[obs.distance_m],
            )
            assigned.append((obs, tid))

        return assigned
