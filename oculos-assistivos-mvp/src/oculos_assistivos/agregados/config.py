"""Flags de ativação dos módulos agregados (visão e áudio).

Todos os módulos são opcionais: quando a biblioteca não está instalada ou a
flag está desligada, o back-end continua funcionando com o pipeline original.
"""

from __future__ import annotations

import os

_VERDADEIROS = {"1", "true", "sim", "yes", "on", "ligado"}


def flag(nome: str, padrao: bool = False) -> bool:
    """Lê uma flag booleana de ambiente, com padrão explícito."""
    valor = os.environ.get(nome)
    if valor is None:
        return padrao
    return valor.strip().lower() in _VERDADEIROS


# Nomes centralizados para não espalhar strings pelo código.
QUALIDADE = "OCULOS_QUALIDADE"
OCR = "OCULOS_OCR"
VAD = "OCULOS_VAD"
DENOISE = "OCULOS_DENOISE"
SMOOTH = "OCULOS_SMOOTH"
BARGE_IN = "OCULOS_BARGE_IN"
EVENTOS_SONOROS = "OCULOS_EVENTOS_SONOROS"
WAKEWORD = "OCULOS_WAKEWORD"
VERIFICADOR_VISUAL = "OCULOS_VERIFICADOR_VISUAL"
SAHI = "OCULOS_SAHI"
BOXMOT = "OCULOS_BOXMOT"
LOCUTOR = "OCULOS_LOCUTOR"
TTS_KOKORO = "OCULOS_TTS_KOKORO"
SHERPA = "OCULOS_SHERPA"


def qualidade_ativa() -> bool:
    return flag(QUALIDADE, True)


def ocr_ativo() -> bool:
    return flag(OCR, True)


def vad_ativo() -> bool:
    return flag(VAD, True)


def denoise_ativo() -> bool:
    # Ativo por padrão: microfone com supressão de ruído/foco na voz antes do VAD/ASR.
    return flag(DENOISE, True)


def smooth_ativo() -> bool:
    return flag(SMOOTH, True)


def barge_in_ativo() -> bool:
    return flag(BARGE_IN, False)
