"""TTS local com Kokoro (opcional).

Alternativa ao Piper `pt_BR-faber-medium`: o Kokoro 82M tem vozes pt-BR
(`pf_dora`, `pm_alex`, `pm_santa`) e saída em 24 kHz. O Piper continua sendo o
padrão por ser mais leve; este módulo é para experimentar naturalidade.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ResultadoTTS:
    audio: np.ndarray
    sample_rate: int
    disponivel: bool
    erro: str | None = None


class SintetizadorKokoro:
    """Wrapper lazy do KPipeline (lang_code='p' = português do Brasil)."""

    def __init__(
        self,
        *,
        lang_code: str = "p",
        voz: str = "pf_dora",
        speed: float = 1.0,
        pipeline=None,
    ) -> None:
        self.lang_code = lang_code
        self.voz = voz
        self.speed = float(speed)
        self._pipe = pipeline
        self._erro: str | None = None

    @property
    def disponivel(self) -> bool:
        if self._pipe is not None:
            return True
        try:
            return importlib.util.find_spec("kokoro") is not None
        except (ImportError, ValueError):
            return False

    @property
    def erro(self) -> str | None:
        return self._erro

    def _carregar(self) -> None:
        if self._pipe is not None:
            return
        from kokoro import KPipeline  # type: ignore

        self._pipe = KPipeline(lang_code=self.lang_code)

    def sintetizar(self, texto: str) -> ResultadoTTS:
        """Sintetiza o texto e devolve float32 mono a 24 kHz."""
        if not (texto or "").strip():
            return ResultadoTTS(np.zeros(0, dtype=np.float32), 24000, self.disponivel)
        try:
            self._carregar()
            if self._pipe is None:
                return ResultadoTTS(np.zeros(0, dtype=np.float32), 24000, False, "pipeline indisponível")
            partes: list[np.ndarray] = []
            for _gs, _ps, audio in self._pipe(texto, voice=self.voz, speed=self.speed):
                if audio is None:
                    continue
                if hasattr(audio, "detach"):
                    audio = audio.detach().cpu().numpy()
                partes.append(np.asarray(audio, dtype=np.float32).reshape(-1))
            if not partes:
                return ResultadoTTS(np.zeros(0, dtype=np.float32), 24000, True, "sem áudio")
            return ResultadoTTS(np.concatenate(partes), 24000, True, None)
        except Exception as exc:
            self._erro = f"{type(exc).__name__}: {exc}"
            return ResultadoTTS(np.zeros(0, dtype=np.float32), 24000, self.disponivel, self._erro)


def para_pcm16(audio: np.ndarray) -> bytes:
    """Converte float32 (-1..1) em PCM16 little-endian."""
    return (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
