"""Verificação de locutor com SpeechBrain (opcional).

Caso de uso: reconhecer a voz de um acompanhante ou restringir comandos ao
dono dos óculos. É biometria: exige consentimento explícito e cuidado com
LGPD. Fica desligado por padrão.
"""

from __future__ import annotations

import importlib.util
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class ResultadoLocutor:
    score: float
    mesmo: bool
    disponivel: bool
    erro: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _pcm16_para_float32(pcm: bytes) -> np.ndarray:
    if len(pcm) % 2:
        pcm = pcm[:-1]
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0


class VerificadorLocutor:
    """Wrapper lazy de SpeakerRecognition (ECAPA-TDNN)."""

    def __init__(
        self,
        *,
        modelo: str = "speechbrain/spkrec-ecapa-voxceleb",
        limiar: float = 0.25,
        device: str = "auto",
        verificador=None,
    ) -> None:
        self.modelo = modelo
        self.limiar = float(limiar)
        self.device = device
        self._model = verificador
        self._erro: str | None = None

    @property
    def disponivel(self) -> bool:
        if self._model is not None:
            return True
        try:
            return importlib.util.find_spec("speechbrain") is not None
        except (ImportError, ValueError):
            return False

    @property
    def erro(self) -> str | None:
        return self._erro

    def _carregar(self) -> None:
        if self._model is not None:
            return
        from speechbrain.inference.speaker import SpeakerRecognition  # type: ignore

        self._model = SpeakerRecognition.from_hparams(
            source=self.modelo,
            savedir="modelos/speechbrain",
            run_opts={"device": self.device},
        )

    def _tensor(self, audio: bytes | np.ndarray):
        import torch

        if isinstance(audio, (bytes, bytearray, memoryview)):
            amostras = _pcm16_para_float32(bytes(audio))
        else:
            amostras = np.asarray(audio, dtype=np.float32).reshape(-1)
        return torch.from_numpy(amostras).reshape(1, -1)

    def comparar(self, audio_a: bytes | np.ndarray, audio_b: bytes | np.ndarray) -> ResultadoLocutor:
        """Compara duas amostras de voz e devolve score/mesmo locutor."""
        try:
            self._carregar()
            if self._model is None:
                return ResultadoLocutor(0.0, False, False, "modelo indisponível")
            score, _pred = self._model.verify_batch(self._tensor(audio_a), self._tensor(audio_b))
            valor = float(score.detach().cpu().reshape(-1)[0]) if hasattr(score, "detach") else float(score)
            return ResultadoLocutor(round(valor, 3), valor >= self.limiar, True, None)
        except Exception as exc:
            self._erro = f"{type(exc).__name__}: {exc}"
            return ResultadoLocutor(0.0, False, self.disponivel, self._erro)
