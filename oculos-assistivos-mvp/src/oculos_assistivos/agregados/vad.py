"""Detecção de fala (VAD) com Silero, com fallback de energia.

Uso principal no projeto: confirmar que o áudio do microfone contém fala antes
de gastar tempo no Whisper e evitar transcrições de ruído. O modo Silero roda
em CPU (~50 ms para 5 s de áudio) e não envia áudio para fora.

O fallback por energia existe para o projeto continuar funcionando sem a
biblioteca instalada; ele é deliberadamente conservador para não descartar fala
baixa.
"""

from __future__ import annotations

import importlib.util
import threading
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class ResultadoVAD:
    fala: bool
    probabilidade: float
    rms: float
    metodo: str
    disponivel: bool
    erro: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _pcm16_para_float32(pcm: bytes) -> np.ndarray:
    if not pcm:
        return np.zeros(0, dtype=np.float32)
    if len(pcm) % 2:
        pcm = pcm[:-1]
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0


class DetectorVAD:
    """VAD local com Silero (preferido) ou energia (fallback)."""

    def __init__(
        self,
        *,
        limiar: float = 0.5,
        energia_min: float = 0.008,
        sample_rate: int = 16000,
    ) -> None:
        self.limiar = float(limiar)
        self.energia_min = float(energia_min)
        self.sample_rate = int(sample_rate)
        self._model = None
        self._torch = None
        self._erro: str | None = None
        self._metodo = "energia"
        self._lock = threading.Lock()

    @property
    def disponivel(self) -> bool:
        try:
            return (
                importlib.util.find_spec("silero_vad") is not None
                and importlib.util.find_spec("torch") is not None
            )
        except (ImportError, ValueError):
            return False

    @property
    def metodo(self) -> str:
        return self._metodo

    @property
    def erro(self) -> str | None:
        return self._erro

    def _carregar_silero(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            try:
                import torch
                from silero_vad import load_silero_vad

                self._torch = torch
                self._model = load_silero_vad()
                self._metodo = "silero"
                self._erro = None
            except Exception as exc:
                self._erro = f"{type(exc).__name__}: {exc}"
                self._metodo = "energia"
                raise

    def aquecer(self) -> bool:
        """Carrega o Silero em segundo plano (pode levar alguns segundos)."""
        if not self.disponivel:
            return False
        try:
            self._carregar_silero()
            return True
        except Exception:
            return False

    def limpar(self) -> None:
        """Reseta o estado interno do Silero entre utterances."""
        modelo = self._model
        if modelo is not None and hasattr(modelo, "reset_states"):
            try:
                modelo.reset_states()
            except Exception:
                pass

    def _prob_silero(self, amostras: np.ndarray) -> float:
        if self._model is None or self._torch is None:
            raise RuntimeError("Silero não carregado")
        torch = self._torch
        tensor = torch.from_numpy(np.ascontiguousarray(amostras, dtype=np.float32))
        if tensor.numel() == 0:
            return 0.0
        janela = 512
        probabilidades: list[float] = []
        with self._lock:
            self.limpar()
            for inicio in range(0, tensor.numel(), janela):
                trecho = tensor[inicio : inicio + janela]
                if trecho.numel() < janela:
                    trecho = torch.nn.functional.pad(trecho, (0, janela - trecho.numel()))
                saida = self._model(trecho, self.sample_rate)
                probabilidades.append(float(saida.detach().reshape(-1)[0]))
        return max(probabilidades) if probabilidades else 0.0

    def probabilidade(self, audio: bytes | np.ndarray) -> float:
        """Probabilidade de fala (0..1); usa Silero ou energia."""
        if isinstance(audio, (bytes, bytearray, memoryview)):
            amostras = _pcm16_para_float32(bytes(audio))
        else:
            amostras = np.asarray(audio, dtype=np.float32).reshape(-1)
        if amostras.size == 0:
            return 0.0
        if self.disponivel:
            try:
                self._carregar_silero()
                return float(np.clip(self._prob_silero(amostras), 0.0, 1.0))
            except Exception:
                pass
        # Fallback: RMS normalizado. 0,05 de RMS já é fala razoavelmente forte.
        rms = float(np.sqrt(np.mean(np.square(amostras))))
        return float(np.clip(rms / 0.05, 0.0, 1.0))

    def avaliar(self, audio: bytes | np.ndarray, *, limiar: float | None = None) -> ResultadoVAD:
        """Avalia um trecho completo e devolve fala/probabilidade/metadados."""
        if isinstance(audio, (bytes, bytearray, memoryview)):
            amostras = _pcm16_para_float32(bytes(audio))
        else:
            amostras = np.asarray(audio, dtype=np.float32).reshape(-1)
        rms = float(np.sqrt(np.mean(np.square(amostras)))) if amostras.size else 0.0
        prob = self.probabilidade(amostras)
        limite = self.limiar if limiar is None else float(limiar)
        fala = prob >= limite
        # No fallback, exige também energia mínima para não marcar ruído baixo.
        if self._metodo != "silero":
            fala = fala and rms >= self.energia_min
        return ResultadoVAD(
            fala=bool(fala),
            probabilidade=round(float(prob), 3),
            rms=round(rms, 4),
            metodo=self._metodo,
            disponivel=self.disponivel,
            erro=self._erro,
        )
