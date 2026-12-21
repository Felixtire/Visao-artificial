"""Inferência fatiada para objetos pequenos/longes (estilo SAHI).

O SAHI é ótimo para achar maçaneta, degrau, guia ou pessoa ao longe, mas
recarrega o modelo por conta própria. Como o projeto já tem o YOLOE carregado,
esta implementação reutiliza o mesmo modelo e fatia o quadro com sobreposição,
mapeando as caixas de volta e aplicando NMS. Se o pacote `sahi` estiver
instalado, ele fica disponível para avaliação offline; o caminho de runtime é
o tiler interno.
"""

from __future__ import annotations

import importlib.util
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class DeteccaoFatiada:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int

    def to_dict(self) -> dict:
        return asdict(self)


def sahi_disponivel() -> bool:
    try:
        return importlib.util.find_spec("sahi") is not None
    except (ImportError, ValueError):
        return False


def _iou(a: DeteccaoFatiada, b: DeteccaoFatiada) -> float:
    x1 = max(a.x1, b.x1)
    y1 = max(a.y1, b.y1)
    x2 = min(a.x2, b.x2)
    y2 = min(a.y2, b.y2)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a.x2 - a.x1) * max(0.0, a.y2 - a.y1)
    area_b = max(0.0, b.x2 - b.x1) * max(0.0, b.y2 - b.y1)
    uniao = area_a + area_b - inter
    return inter / uniao if uniao > 0 else 0.0


def _nms(deteccoes: list[DeteccaoFatiada], iou_max: float = 0.5) -> list[DeteccaoFatiada]:
    ordenadas = sorted(deteccoes, key=lambda d: d.confidence, reverse=True)
    mantidas: list[DeteccaoFatiada] = []
    for det in ordenadas:
        if all(
            det.class_id != outra.class_id or _iou(det, outra) <= iou_max
            for outra in mantidas
        ):
            mantidas.append(det)
    return mantidas


def _caixas_do_resultado(resultado) -> list[tuple[float, float, float, float, float, int]]:
    caixas = getattr(resultado, "boxes", None)
    if caixas is None:
        return []
    try:
        xyxy = caixas.xyxy.detach().cpu().numpy()
        conf = caixas.conf.detach().cpu().numpy().reshape(-1)
        cls = caixas.cls.detach().cpu().numpy().reshape(-1)
    except Exception:
        return []
    saida = []
    for i in range(len(xyxy)):
        x1, y1, x2, y2 = [float(v) for v in xyxy[i][:4]]
        saida.append((x1, y1, x2, y2, float(conf[i]), int(cls[i])))
    return saida


def detectar_fatiado(
    modelo,
    frame: np.ndarray,
    *,
    conf: float = 0.3,
    imgsz: int = 640,
    tile: int = 640,
    overlap: float = 0.2,
    iou_max: float = 0.5,
    max_tiles: int = 9,
) -> list[DeteccaoFatiada]:
    """Roda o detector em tiles sobrepostos e devolve caixas em coordenadas do quadro."""
    if frame is None or frame.size == 0:
        return []
    altura, largura = frame.shape[:2]
    if max(altura, largura) <= tile:
        resultados = modelo(frame, conf=conf, imgsz=imgsz, verbose=False)
        if not isinstance(resultados, (list, tuple)):
            resultados = [resultados]
        return _nms(
            [
                DeteccaoFatiada(*caixa[:4], caixa[4], caixa[5])
                for r in resultados
                for caixa in _caixas_do_resultado(r)
            ],
            iou_max,
        )

    passo = max(1, int(round(tile * (1.0 - float(np.clip(overlap, 0.0, 0.8))))))
    posicoes_x = list(range(0, max(1, largura - tile + 1), passo))
    posicoes_y = list(range(0, max(1, altura - tile + 1), passo))
    if posicoes_x[-1] != largura - tile:
        posicoes_x.append(max(0, largura - tile))
    if posicoes_y[-1] != altura - tile:
        posicoes_y.append(max(0, altura - tile))
    pares = [(x, y) for y in posicoes_y for x in posicoes_x][: max(1, int(max_tiles))]

    todas: list[DeteccaoFatiada] = []
    for x, y in pares:
        recorte = frame[y : y + tile, x : x + tile]
        if recorte.size == 0:
            continue
        resultados = modelo(recorte, conf=conf, imgsz=imgsz, verbose=False)
        if not isinstance(resultados, (list, tuple)):
            resultados = [resultados]
        for r in resultados:
            for x1, y1, x2, y2, score, classe in _caixas_do_resultado(r):
                todas.append(
                    DeteccaoFatiada(
                        x1=max(0.0, x1 + x),
                        y1=max(0.0, y1 + y),
                        x2=min(float(largura), x2 + x),
                        y2=min(float(altura), y2 + y),
                        confidence=score,
                        class_id=classe,
                    )
                )
    return _nms(todas, iou_max)
