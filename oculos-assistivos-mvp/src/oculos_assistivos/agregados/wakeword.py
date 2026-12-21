"""Palavra de ativação offline com openWakeWord (opcional).

Os modelos pré-treinados são em inglês (ex.: "hey jarvis"). Para "óculos" em
pt-BR é necessário treinar um modelo próprio (Colab oficial do openWakeWord,
com amostras sintetizadas pelo Piper). Este wrapper só faz a inferência.
"""

from __future__ import annotations

import importlib.util
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class DeteccaoAtivacao:
    palavra: str
    score: float
    ativa: bool
    disponivel: bool
    erro: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


class DetectorPalavraAtivacao:
    """Detector de wake word com frames de 80 ms a 16 kHz."""

    def __init__(
        self,
        *,
        modelo: str = "hey_jarvis",
        limiar: float = 0.5,
        frame_samples: int = 1280,
        model=None,
    ) -> None:
        self.modelo = modelo
        self.limiar = float(limiar)
        self.frame_samples = int(frame_samples)
        self._model = model
        self._erro: str | None = None

    @property
    def disponivel(self) -> bool:
        if self._model is not None:
            return True
        try:
            return importlib.util.find_spec("openwakeword") is not None
        except (ImportError, ValueError):
            return False

    @property
    def erro(self) -> str | None:
        return self._erro

    def _carregar(self) -> None:
        if self._model is not None:
            return
        from openwakeword.model import Model  # type: ignore

        self._model = Model(
            wakeword_models=[self.modelo],
            inference_framework="onnx",
        )

    def detectar(self, pcm: bytes) -> DeteccaoAtivacao:
        """Retorna o maior score entre os frames do trecho."""
        if not pcm:
            return DeteccaoAtivacao(self.modelo, 0.0, False, self.disponivel)
        try:
            self._carregar()
            if self._model is None:
                return DeteccaoAtivacao(self.modelo, 0.0, False, False, "modelo indisponível")
            amostras = np.frombuffer(pcm[: len(pcm) - (len(pcm) % 2)], dtype="<i2")
            scores: dict[str, float] = {}
            for inicio in range(0, len(amostras), self.frame_samples):
                frame = amostras[inicio : inicio + self.frame_samples]
                if frame.size < self.frame_samples:
                    frame = np.pad(frame, (0, self.frame_samples - frame.size))
                saida = self._model.predict(frame)
                for nome, valor in dict(saida).items():
                    scores[nome] = max(scores.get(nome, 0.0), float(valor))
            if not scores:
                return DeteccaoAtivacao(self.modelo, 0.0, False, True)
            palavra, score = max(scores.items(), key=lambda item: item[1])
            return DeteccaoAtivacao(palavra, round(score, 3), score >= self.limiar, True)
        except Exception as exc:
            self._erro = f"{type(exc).__name__}: {exc}"
            return DeteccaoAtivacao(self.modelo, 0.0, False, self.disponivel, self._erro)
