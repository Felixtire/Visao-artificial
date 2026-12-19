"""Orquestrador do guia de voz em tempo real.

Conecta o pipeline espacial (captura + YOLO + MiDaS + mapa 2.5D + alertas)
com o NVIDIA Nemotron Voice Agent, para que o assistente responda por voz em
português do Brasil como um guia, descrevendo o que a câmera detecta.

Fluxo:
  1. process_frame_result() recebe um FrameResult do SpatialPipeline
  2. Para cada alerta (warning/critical), monta um resumo textual em português
  3. Envia o texto para o Nemotron via Realtime Gateway (WS /v1/realtime)
  4. O Nemotron responde falando como guia em pt-BR
  5. Cooldown entre alertas evita saturar o agente de voz
  6. Se o Nemotron falhar, usa TTS local como fallback
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Callable, Optional

from oculos_assistivos.spatial import AlertConfig, AlertEngine, SpatialPipeline
from oculos_assistivos.spatial.alerts import build_message
from oculos_assistivos.voice.nemotron_client import NemotronRealtimeClient

logger = logging.getLogger("oculos_assistivos.voice.guia_pipeline")


class GuiaPipeline:
    """Orquestra detecção espacial -> envio de texto -> resposta de voz do Nemotron."""

    def __init__(
        self,
        nemotron: Optional[NemotronRealtimeClient],
        alert_cooldown_s: float = 2.0,
        on_alert_spoken: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.nemotron = nemotron
        self.alert_cooldown_s = alert_cooldown_s
        self.on_alert_spoken = on_alert_spoken
        self._last_alert_time: float = 0.0
        self._alert_engine = AlertEngine(AlertConfig())

    def should_speak_alert(self, event_timestamp: float) -> bool:
        """Retorna True se o cooldown de alerta já expirou."""
        return (event_timestamp - self._last_alert_time) >= self.alert_cooldown_s

    async def process_frame_result(self, frame_result) -> None:
        """Processa o resultado de um frame e envia alertas para o Nemotron."""
        if not frame_result.alerts:
            return

        # Pega o alerta mais severo (critical > warning > info) deste frame
        severity_order = {"critical": 0, "warning": 1, "info": 2}
        alerts_sorted = sorted(
            frame_result.alerts,
            key=lambda item: severity_order.get(item[0].severity, 99),
        )
        event, message = alerts_sorted[0]

        now = time.perf_counter()
        if not self.should_speak_alert(now):
            return

        # Monta o texto para enviar ao Nemotron (contexto de guia)
        texto_guia = self._montar_texto_guia(event, message)

        logger.info("Enviando alerta para o Nemotron: %s", texto_guia)
        try:
            await self.nemotron.send_user_text(texto_guia)
            self._last_alert_time = now
            if self.on_alert_spoken:
                self.on_alert_spoken(message)
        except Exception as exc:  # falha de rede/Nemotron não deve travar o pipeline
            logger.warning("Falha ao enviar alerta ao Nemotron: %s", exc)
            if self.on_alert_spoken:
                self.on_alert_spoken(message)

    def _montar_texto_guia(self, event, message: str) -> str:
        """Constrói o texto enviado ao Nemotron, com contexto de guia."""
        zona = {
            "left": "à esquerda",
            "center": "à frente",
            "right": "à direita",
        }.get(event.zone, event.zone)
        if event.distance_is_metric:
            distancia = f"cerca de {event.distance_m:.1f} metros"
        else:
            distancia = "relativamente próximo"
        return (
            f"Guia: {message}. "
            f"Objeto: {event.class_name}. Zona: {zona}. Distância: {distancia}. "
            f"Confiança: {event.confidence:.0%}."
        )


def falar_localmente(texto: str) -> None:
    """Fala o texto via TTS local (best-effort, falha silenciosa).

    Usado como fallback quando o Nemotron não está disponível.
    """
    try:
        import pyttsx3

        engine = pyttsx3.init()
        engine.say(texto)
        engine.runAndWait()
        engine.stop()
    except Exception:
        try:
            import json as _json
            import platform
            import subprocess

            if platform.system() == "Windows":
                ps = (
                    "Add-Type -AssemblyName System.Speech; "
                    f"(New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak({_json.dumps(texto)})"
                )
                subprocess.Popen(
                    ["powershell", "-NoProfile", "-Command", ps],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
        except Exception:
            pass
