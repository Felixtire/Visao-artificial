"""Pacote de voz dos óculos assistivos.

Integra o pipeline espacial (captura + YOLO + MiDaS + mapa 2.5D + alertas)
com o NVIDIA Nemotron Voice Agent, para que o assistente responda por voz em
português do Brasil como um guia em tempo real.

O assistente de voz é o NVIDIA Nemotron Voice Agent (repositório clonado em
C:/Users/warli/Desktop/AI-Workspace/nemotron-voice-agent), acessado pelo
módulo nemotron_agente.
"""

from .guia_pipeline import GuiaPipeline, falar_localmente
from .nemotron_agente import NemotronAgenteVoz
from .nemotron_client import NemotronRealtimeClient

__version__ = "0.1.0"

__all__ = [
    "GuiaPipeline",
    "falar_localmente",
    "NemotronAgenteVoz",
    "NemotronRealtimeClient",
]
