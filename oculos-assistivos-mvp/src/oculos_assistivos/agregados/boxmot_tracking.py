"""Tracking com ReID do BoxMOT (opcional).

O Ultralytics já traz ByteTrack/BoT-SORT embutidos; o diferencial do BoxMOT é o
ReID (OSNet etc.), que mantém o ID de uma pessoa/objeto após oclusão ou mudança
de ângulo. Licença AGPL-3.0: avalie antes de distribuir o projeto como fechado.
"""

from __future__ import annotations

import importlib.util
from dataclasses import asdict, dataclass

import numpy as np

_METODOS = {
    "botsort": "BoTSORT",
    "bytetrack": "ByteTrack",
    "ocsort": "OCSort",
    "strongsort": "StrongSORT",
    "deepocsort": "DeepOCSORT",
}


@dataclass(frozen=True)
class Trilha:
    tracker_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int

    def to_dict(self) -> dict:
        return asdict(self)


class RastreadorBoxMOT:
    """Wrapper lazy de um tracker do BoxMOT."""

    def __init__(self, *, metodo: str = "botsort", tracker=None, **kwargs) -> None:
        self.metodo = metodo
        self._tracker = tracker
        self._kwargs = kwargs
        self._erro: str | None = None

    @property
    def disponivel(self) -> bool:
        if self._tracker is not None:
            return True
        try:
            return importlib.util.find_spec("boxmot") is not None
        except (ImportError, ValueError):
            return False

    @property
    def erro(self) -> str | None:
        return self._erro

    def _carregar(self) -> None:
        if self._tracker is not None:
            return
        import boxmot  # type: ignore

        nome = _METODOS.get(self.metodo.casefold(), self.metodo)
        classe = getattr(boxmot, nome)
        self._tracker = classe(**self._kwargs)

    def atualizar(
        self,
        deteccoes: list,
        frame: np.ndarray,
    ) -> list[Trilha]:
        """Atualiza o tracker com detecções [x1,y1,x2,y2,conf,cls]."""
        if not deteccoes:
            return []
        try:
            self._carregar()
            if self._tracker is None:
                return []
            dados = np.asarray(
                [
                    [
                        float(d.x1), float(d.y1), float(d.x2), float(d.y2),
                        float(d.confidence), float(d.class_id),
                    ]
                    for d in deteccoes
                ],
                dtype=np.float32,
            )
            saida = self._tracker.update(dados, frame)
            if saida is None:
                return []
            saida = np.asarray(saida, dtype=float)
            if saida.ndim == 1:
                saida = saida.reshape(1, -1)
            trilhas: list[Trilha] = []
            for linha in saida:
                if linha.size < 7:
                    continue
                # BoxMOT: x1,y1,x2,y2,id,conf,cls[,idx]
                trilhas.append(
                    Trilha(
                        tracker_id=int(linha[4]),
                        x1=float(linha[0]),
                        y1=float(linha[1]),
                        x2=float(linha[2]),
                        y2=float(linha[3]),
                        confidence=float(linha[5]),
                        class_id=int(linha[6]),
                    )
                )
            return trilhas
        except Exception as exc:
            self._erro = f"{type(exc).__name__}: {exc}"
            return []
