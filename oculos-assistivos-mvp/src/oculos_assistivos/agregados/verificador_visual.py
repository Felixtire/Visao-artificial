"""Verificação de afirmações visuais com CLIP/SigLIP (opcional).

Ideia: antes de o guia afirmar "a porta é marrom" ou "a camiseta é listrada",
recortar a região apontada pelo detector e comparar a imagem com a frase. Se a
similaridade for baixa, o guia deve dizer que não consegue confirmar o detalhe.

O modelo é carregado sob demanda (Transformers) e pode receber um `scorer`
externo para testes ou para outro backend.
"""

from __future__ import annotations

import importlib.util
from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class ResultadoVerificacao:
    frase: str
    score: float
    ok: bool
    disponivel: bool
    erro: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def recortar_regiao(
    frame: np.ndarray,
    bbox: tuple[float, float, float, float] | None,
    *,
    margem: float = 0.1,
) -> np.ndarray:
    """Recorta a bbox com margem, limitando aos limites do quadro."""
    if bbox is None:
        return frame
    altura, largura = frame.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox]
    mx = (x2 - x1) * margem
    my = (y2 - y1) * margem
    x1 = max(0, int(x1 - mx))
    y1 = max(0, int(y1 - my))
    x2 = min(largura, int(x2 + mx))
    y2 = min(altura, int(y2 + my))
    if x2 <= x1 or y2 <= y1:
        return frame
    return frame[y1:y2, x1:x2]


class VerificadorVisual:
    """Similaridade imagem-texto para checar atributos antes de falar."""

    def __init__(
        self,
        *,
        model_id: str = "google/siglip-base-patch16-224",
        device: str = "auto",
        limiar: float = 0.55,
        scorer: Callable[[np.ndarray, str], float] | None = None,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.limiar = float(limiar)
        self._scorer = scorer
        self._processor = None
        self._model = None
        self._torch = None
        self._erro: str | None = None

    @property
    def disponivel(self) -> bool:
        if self._scorer is not None or self._model is not None:
            return True
        try:
            return (
                importlib.util.find_spec("transformers") is not None
                and importlib.util.find_spec("torch") is not None
            )
        except (ImportError, ValueError):
            return False

    @property
    def erro(self) -> str | None:
        return self._erro

    def _carregar(self) -> None:
        if self._model is not None or self._scorer is not None:
            return
        import torch
        from transformers import AutoModel, AutoProcessor

        self._torch = torch
        self._processor = AutoProcessor.from_pretrained(self.model_id)
        self._model = AutoModel.from_pretrained(self.model_id)
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model.to(self.device)
        self._model.eval()

    def pontuar(self, frame: np.ndarray, frase: str) -> float:
        """Similaridade 0..1 entre a imagem e a frase."""
        if self._scorer is not None:
            return float(np.clip(self._scorer(frame, frase), 0.0, 1.0))
        try:
            from PIL import Image

            self._carregar()
            if self._model is None or self._processor is None or self._torch is None:
                return 0.0
            imagem = Image.fromarray(frame[:, :, ::-1])  # BGR -> RGB
            entradas = self._processor(
                text=[frase], images=imagem, return_tensors="pt", padding=True
            )
            entradas = {k: v.to(self.device) for k, v in entradas.items()}
            with self._torch.no_grad():
                saida = self._model(**entradas)
                logits = saida.logits_per_image.reshape(-1)[0]
                score = self._torch.sigmoid(logits).item()
            return float(np.clip(score, 0.0, 1.0))
        except Exception as exc:
            self._erro = f"{type(exc).__name__}: {exc}"
            return 0.0

    def verificar(
        self,
        frame: np.ndarray,
        frase: str,
        bbox: tuple[float, float, float, float] | None = None,
        *,
        limiar: float | None = None,
    ) -> ResultadoVerificacao:
        recorte = recortar_regiao(frame, bbox)
        score = self.pontuar(recorte, frase)
        limite = self.limiar if limiar is None else float(limiar)
        return ResultadoVerificacao(
            frase=frase,
            score=round(score, 3),
            ok=score >= limite,
            disponivel=self.disponivel,
            erro=self._erro,
        )

    def escolher(
        self,
        frame: np.ndarray,
        opcoes: list[str],
        bbox: tuple[float, float, float, float] | None = None,
    ) -> tuple[str | None, float]:
        """Escolhe a opção com maior similaridade (ex.: cor da porta)."""
        recorte = recortar_regiao(frame, bbox)
        melhor, melhor_score = None, -1.0
        for opcao in opcoes:
            score = self.pontuar(recorte, opcao)
            if score > melhor_score:
                melhor, melhor_score = opcao, score
        return melhor, round(max(0.0, melhor_score), 3)
