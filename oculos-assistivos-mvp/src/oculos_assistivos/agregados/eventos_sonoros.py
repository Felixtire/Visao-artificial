"""Eventos sonoros de perigo com PANNs/YAMNet (opcional).

A câmera não vê buzina, sirene, freio ou alarme. Este módulo classifica sons
do AudioSet e devolve um alerta curto em pt-BR. Microfone mono **não** fornece
direção: a mensagem nunca diz "à esquerda/direita".
"""

from __future__ import annotations

import importlib.util
from dataclasses import asdict, dataclass

import numpy as np

# Rótulos do AudioSet que interessam para segurança e seu nome falado.
PERIGOS: dict[str, tuple[str, str]] = {
    "siren": ("sirene", "alto"),
    "police car siren": ("sirene de polícia", "alto"),
    "ambulance siren": ("sirene de ambulância", "alto"),
    "fire engine siren": ("sirene de bombeiro", "alto"),
    "car horn": ("buzina", "alto"),
    "vehicle horn": ("buzina", "alto"),
    "truck horn": ("buzina de caminhão", "alto"),
    "horn": ("buzina", "alto"),
    "brake": ("freio", "medio"),
    "tire squeal": ("derrapagem", "alto"),
    "alarm": ("alarme", "alto"),
    "smoke detector": ("alarme de fumaça", "alto"),
    "fire alarm": ("alarme de incêndio", "alto"),
    "glass": ("vidro quebrando", "alto"),
    "shatter": ("vidro quebrando", "alto"),
    "dog": ("cachorro", "baixo"),
    "bark": ("latido", "baixo"),
    "doorbell": ("campainha", "baixo"),
    "footsteps": ("passos", "baixo"),
    "gunshot": ("tiro", "alto"),
    "explosion": ("explosão", "alto"),
}


@dataclass(frozen=True)
class EventoSonoro:
    rotulo: str
    nome_pt: str
    score: float
    perigo: str

    def to_dict(self) -> dict:
        return asdict(self)


def mapear_evento(rotulo: str, score: float) -> EventoSonoro:
    """Traduz um rótulo do AudioSet; rótulos desconhecidos ficam genéricos."""
    chave = (rotulo or "").strip().casefold()
    nome, perigo = PERIGOS.get(chave, (rotulo or "som", "baixo"))
    return EventoSonoro(rotulo=rotulo, nome_pt=nome, score=round(float(score), 3), perigo=perigo)


class ClassificadorEventosSonoros:
    """Wrapper lazy do PANNs (panns_inference.AudioTagging)."""

    def __init__(self, *, device: str = "auto", modelo=None, rotulos=None) -> None:
        self.device = device
        self._model = modelo
        self._rotulos = rotulos
        self._erro: str | None = None

    @property
    def disponivel(self) -> bool:
        if self._model is not None:
            return True
        try:
            return importlib.util.find_spec("panns_inference") is not None
        except (ImportError, ValueError):
            return False

    @property
    def erro(self) -> str | None:
        return self._erro

    def _carregar(self) -> None:
        if self._model is not None:
            return
        from panns_inference import AudioTagging  # type: ignore

        self._model = AudioTagging(checkpoint_path=None, device=self.device)
        self._rotulos = list(getattr(self._model, "labels", []))

    def _para_32k(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        if sample_rate == 32000:
            return audio.astype(np.float32, copy=False)
        import torch
        import torchaudio

        tensor = torch.from_numpy(audio.astype(np.float32)).reshape(1, -1)
        return (
            torchaudio.functional.resample(tensor, sample_rate, 32000)
            .reshape(-1)
            .cpu()
            .numpy()
        )

    def classificar(
        self,
        audio: bytes | np.ndarray,
        *,
        sample_rate: int = 16000,
        top_k: int = 5,
        score_min: float = 0.15,
    ) -> list[EventoSonoro]:
        """Classifica um trecho de áudio e devolve os eventos mais prováveis."""
        if isinstance(audio, (bytes, bytearray, memoryview)):
            pcm = bytes(audio)
            if len(pcm) % 2:
                pcm = pcm[:-1]
            amostras = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        else:
            amostras = np.asarray(audio, dtype=np.float32).reshape(-1)
        if amostras.size == 0:
            return []
        try:
            self._carregar()
            if self._model is None or self._rotulos is None:
                return []
            wav = self._para_32k(amostras, sample_rate)
            saida, _ = self._model.inference(wav[None, :])
            scores = np.asarray(saida, dtype=float).reshape(-1)
            indices = np.argsort(scores)[::-1][: max(1, int(top_k))]
            eventos = [
                mapear_evento(self._rotulos[int(i)], float(scores[int(i)]))
                for i in indices
                if float(scores[int(i)]) >= score_min
            ]
            return eventos
        except Exception as exc:
            self._erro = f"{type(exc).__name__}: {exc}"
            return []


def descrever_eventos_pt(eventos: list[EventoSonoro]) -> str | None:
    """Frase curta e honesta sobre o som; nunca atribui direção."""
    if not eventos:
        return None
    principais = [e for e in eventos[:3] if e.perigo != "baixo"] or eventos[:2]
    if not principais:
        return None
    nomes = ", ".join(e.nome_pt for e in principais)
    return (
        f"Som identificado por estimativa: {nomes}. "
        "O microfone não informa a direção; não afirme de que lado vem."
    )
