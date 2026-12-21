"""Status das tecnologias agregadas, sem importar bibliotecas pesadas."""

from __future__ import annotations

import importlib.util

from . import config
from .denoise import backend_denoise


def _spec(nome: str) -> bool:
    try:
        return importlib.util.find_spec(nome) is not None
    except (ImportError, ValueError):
        return False


def status_agregados() -> dict:
    """Mapa de disponibilidade/ativação para o endpoint /status."""
    backend_dn = backend_denoise()
    return {
        "qualidade": {
            "disponivel": True,
            "ativo": config.qualidade_ativa(),
            "descricao": "gate de nitidez/iluminação antes do VLM",
        },
        "ocr": {
            "disponivel": _spec("rapidocr_onnxruntime") or _spec("rapidocr"),
            "ativo": config.ocr_ativo(),
            "descricao": "RapidOCR local para 'leia isso'",
        },
        "vad": {
            "disponivel": _spec("silero_vad") and _spec("torch"),
            "ativo": config.vad_ativo(),
            "descricao": "Silero VAD antes do Whisper",
        },
        "denoise": {
            "disponivel": backend_dn != "nenhum",
            "ativo": config.denoise_ativo(),
            "backend": backend_dn,
            "descricao": (
                "Supressão de ruído e foco na voz (RNNoise/noisereduce/DeepFilterNet) "
                "antes do VAD/ASR"
            ),
        },
        "suavizacao": {
            "disponivel": _spec("supervision"),
            "ativo": config.smooth_ativo(),
            "descricao": "EMA/supervision nas caixas do YOLOE",
        },
        "eventos_sonoros": {
            "disponivel": _spec("panns_inference"),
            "ativo": config.flag(config.EVENTOS_SONOROS, False),
            "descricao": "PANNs/YAMNet para buzina, sirene, alarme",
        },
        "wakeword": {
            "disponivel": _spec("openwakeword"),
            "ativo": config.flag(config.WAKEWORD, False),
            "descricao": "openWakeWord offline (pt-BR exige treino)",
        },
        "verificador_visual": {
            "disponivel": _spec("transformers") and _spec("torch"),
            "ativo": config.flag(config.VERIFICADOR_VISUAL, False),
            "descricao": "CLIP/SigLIP para checar atributos antes de falar",
        },
        "sahi": {
            "disponivel": _spec("sahi"),
            "ativo": config.flag(config.SAHI, False),
            "descricao": "tiling para objetos pequenos/longes",
        },
        "boxmot": {
            "disponivel": _spec("boxmot"),
            "ativo": config.flag(config.BOXMOT, False),
            "descricao": "tracking com ReID (AGPL-3.0)",
        },
        "locutor": {
            "disponivel": _spec("speechbrain"),
            "ativo": config.flag(config.LOCUTOR, False),
            "descricao": "SpeechBrain para verificar locutor (LGPD)",
        },
        "kokoro": {
            "disponivel": _spec("kokoro"),
            "ativo": config.flag(config.TTS_KOKORO, False),
            "descricao": "TTS Kokoro pt-BR (alternativa ao Piper)",
        },
        "sherpa": {
            "disponivel": _spec("sherpa_onnx"),
            "ativo": config.flag(config.SHERPA, False),
            "descricao": "KWS offline com sherpa-onnx",
        },
    }
