"""Palavra-chave com sherpa-onnx (opcional).

O sherpa-onnx faz KWS (keyword spotting) totalmente offline em CPU, útil para
ativar o guia sem depender de nuvem. Exige arquivos de modelo (tokens, encoder,
decoder, joiner) e um arquivo de keywords; sem eles o wrapper fica indisponível.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DeteccaoKWS:
    palavra: str | None
    disponivel: bool
    erro: str | None = None


class DetectorKWS:
    """Wrapper mínimo do KeywordSpotter do sherpa-onnx."""

    def __init__(
        self,
        *,
        tokens: str | None = None,
        encoder: str | None = None,
        decoder: str | None = None,
        joiner: str | None = None,
        keywords_file: str | None = None,
        num_threads: int = 1,
        spotter=None,
    ) -> None:
        self.tokens = tokens
        self.encoder = encoder
        self.decoder = decoder
        self.joiner = joiner
        self.keywords_file = keywords_file
        self.num_threads = int(num_threads)
        self._spotter = spotter
        self._erro: str | None = None

    @property
    def disponivel(self) -> bool:
        if self._spotter is not None:
            return True
        if not all((self.tokens, self.encoder, self.decoder, self.joiner, self.keywords_file)):
            return False
        try:
            return importlib.util.find_spec("sherpa_onnx") is not None
        except (ImportError, ValueError):
            return False

    @property
    def erro(self) -> str | None:
        return self._erro

    def _carregar(self) -> None:
        if self._spotter is not None:
            return
        import sherpa_onnx  # type: ignore

        self._spotter = sherpa_onnx.KeywordSpotter(
            tokens=self.tokens,
            encoder=self.encoder,
            decoder=self.decoder,
            joiner=self.joiner,
            keywords_file=self.keywords_file,
            num_threads=self.num_threads,
        )

    def detectar(self, pcm: bytes, sample_rate: int = 16000) -> DeteccaoKWS:
        """Alimenta o áudio e devolve a primeira palavra-chave detectada."""
        if not pcm:
            return DeteccaoKWS(None, self.disponivel)
        try:
            self._carregar()
            if self._spotter is None:
                return DeteccaoKWS(None, False, "spotter indisponível")
            amostras = np.frombuffer(
                pcm[: len(pcm) - (len(pcm) % 2)], dtype="<i2"
            ).astype(np.float32) / 32768.0
            stream = self._spotter.create_stream()
            stream.accept_waveform(sample_rate, amostras)
            while self._spotter.is_ready(stream):
                self._spotter.decode_stream(stream)
            resultado = self._spotter.get_result(stream)
            palavra = getattr(resultado, "keyword", None) or (
                resultado if isinstance(resultado, str) else None
            )
            return DeteccaoKWS(palavra, True)
        except Exception as exc:
            self._erro = f"{type(exc).__name__}: {exc}"
            return DeteccaoKWS(None, self.disponivel, self._erro)
