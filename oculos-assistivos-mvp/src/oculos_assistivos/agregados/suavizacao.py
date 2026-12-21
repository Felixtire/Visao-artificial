"""Suavização temporal das detecções.

O YOLOE oscila alguns pixels entre frames; isso contamina a memória de
detecções e a descrição ("perto/mais ao fundo"). O suavizador mantém IDs
estáveis por classe/IoU e aplica EMA nas caixas. Quando o `supervision` está
instalado, usamos o `DetectionsSmoother` dele; senão, a EMA interna assume.
"""

from __future__ import annotations

import copy
import importlib.util
from dataclasses import dataclass, replace
from typing import Any

import numpy as np


@dataclass
class _Trilha:
    tracker_id: int
    classe: str
    xyxy: tuple[float, float, float, float]
    conf: float
    ultimo_frame: int
    hits: int = 1


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    uniao = area_a + area_b - inter
    return inter / uniao if uniao > 0 else 0.0


def _xyxy(det: Any) -> tuple[float, float, float, float]:
    return (float(det.x1), float(det.y1), float(det.x2), float(det.y2))


def _com_xyxy(det: Any, xyxy: tuple[float, float, float, float], conf: float) -> Any:
    """Copia a detecção trocando caixa/confiança, preservando a classe."""
    try:
        return replace(
            det,
            x1=xyxy[0], y1=xyxy[1], x2=xyxy[2], y2=xyxy[3], confidence=conf,
        )
    except Exception:
        novo = copy.copy(det)
        novo.x1, novo.y1, novo.x2, novo.y2 = xyxy
        novo.confidence = conf
        return novo


class SuavizadorDeteccoes:
    """EMA por trilha com associação por classe e IoU."""

    def __init__(
        self,
        *,
        alpha: float = 0.5,
        iou_min: float = 0.3,
        max_idle: int = 5,
        usar_supervision: bool = True,
    ) -> None:
        self.alpha = float(np.clip(alpha, 0.05, 0.95))
        self.iou_min = float(iou_min)
        self.max_idle = int(max_idle)
        self._trilhas: dict[int, _Trilha] = {}
        self._proximo_id = 1
        self._sv = None
        self._smoother = None
        if usar_supervision and importlib.util.find_spec("supervision") is not None:
            try:
                import supervision as sv

                self._sv = sv
                self._smoother = sv.DetectionsSmoother(length=5)
            except Exception:
                self._sv = None
                self._smoother = None

    @property
    def usando_supervision(self) -> bool:
        return self._smoother is not None

    def _associar(self, det: Any, frame_id: int) -> _Trilha | None:
        classe = str(getattr(det, "class_name", ""))
        caixa = _xyxy(det)
        melhor = None
        melhor_iou = self.iou_min
        for trilha in self._trilhas.values():
            if trilha.classe != classe:
                continue
            valor = _iou(caixa, trilha.xyxy)
            if valor >= melhor_iou:
                melhor = trilha
                melhor_iou = valor
        return melhor

    def _expirar(self, frame_id: int) -> None:
        for tid in list(self._trilhas):
            if frame_id - self._trilhas[tid].ultimo_frame > self.max_idle:
                del self._trilhas[tid]

    def suavizar(self, deteccoes: list[Any], frame_id: int | None = None) -> list[Any]:
        """Devolve novas detecções com caixas estabilizadas (não altera a entrada)."""
        if not deteccoes:
            if frame_id is not None:
                self._expirar(frame_id)
            return []
        fid = int(frame_id if frame_id is not None else 0)
        saida: list[Any] = []
        ids: list[int] = []

        for det in deteccoes:
            caixa = _xyxy(det)
            conf = float(getattr(det, "confidence", 0.0))
            trilha = self._associar(det, fid)
            if trilha is None:
                trilha = _Trilha(
                    tracker_id=self._proximo_id,
                    classe=str(getattr(det, "class_name", "")),
                    xyxy=caixa,
                    conf=conf,
                    ultimo_frame=fid,
                )
                self._proximo_id += 1
                self._trilhas[trilha.tracker_id] = trilha
                nova_caixa, nova_conf = caixa, conf
            else:
                a = self.alpha
                nova_caixa = tuple(
                    a * caixa[i] + (1.0 - a) * trilha.xyxy[i] for i in range(4)
                )
                nova_conf = a * conf + (1.0 - a) * trilha.conf
                trilha.xyxy = nova_caixa  # type: ignore[assignment]
                trilha.conf = nova_conf
                trilha.ultimo_frame = fid
                trilha.hits += 1
            saida.append(_com_xyxy(det, nova_caixa, nova_conf))
            ids.append(trilha.tracker_id)

        if self._smoother is not None and self._sv is not None:
            try:
                dets_sv = self._sv.Detections(
                    xyxy=np.asarray([_xyxy(d) for d in saida], dtype=np.float32),
                    confidence=np.asarray(
                        [float(getattr(d, "confidence", 0.0)) for d in saida],
                        dtype=np.float32,
                    ),
                    class_id=np.asarray(
                        [int(getattr(d, "class_id", 0)) for d in saida], dtype=int
                    ),
                    tracker_id=np.asarray(ids, dtype=int),
                )
                suave = self._smoother.update_with_detections(dets_sv)
                mapa = {}
                if suave.tracker_id is not None:
                    for i, tid in enumerate(suave.tracker_id.tolist()):
                        mapa[int(tid)] = (
                            tuple(float(v) for v in suave.xyxy[i]),
                            float(suave.confidence[i]),
                        )
                if mapa:
                    saida = [
                        _com_xyxy(d, *mapa[tid]) if tid in mapa else d
                        for d, tid in zip(saida, ids)
                    ]
            except Exception:
                # Se o smoother falhar, mantém a EMA interna (já aplicada).
                self._smoother = None

        self._expirar(fid)
        return saida
