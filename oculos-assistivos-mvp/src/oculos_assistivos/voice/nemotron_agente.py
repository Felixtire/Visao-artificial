"""Integração oficial com o NVIDIA Nemotron Voice Agent (repositório clonado).

Este módulo é a ponte entre o projeto Óculos Assistivos e o repositório
Nemotron Voice Agent clonado em:

    C:/Users/warli/Desktop/AI-Workspace/nemotron-voice-agent

O Nemotron roda como serviço independente (container Docker na porta 7860),
conforme exigido pelo plano de execução (não fundir ambientes Docker).
Este módulo encapsula a conexão com ele e expõe o assistente como a camada
de voz do projeto óculos.
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
from typing import Optional

from oculos_assistivos.voice.nemotron_client import NemotronRealtimeClient, _limpar_texto_para_tts

logger = logging.getLogger("oculos_assistivos.voice.nemotron_agente")

# Caminho do repositório Nemotron Voice Agent clonado (não é copiado para cá;
# apenas referenciado para deixar claro qual assistente está em uso).
NEMOTRON_REPO_PATH = "C:/Users/warli/Desktop/AI-Workspace/nemotron-voice-agent"


class NemotronAgenteVoz:
    """Assistente de voz baseado no NVIDIA Nemotron Voice Agent.

    Espelha o repositório clonado e expõe uma API simples para o projeto
    óculos: conectar, falar (guia em português do Brasil), trocar voz e
    desconectar.

    Usa um event loop dedicado em thread separada para que o WebSocket do
    Nemotron permaneça aberto entre chamadas (não fecha o loop a cada
    asyncio.run()).
    """

    def __init__(
        self,
        base_url: str = "wss://localhost:7860/v1",
        pipeline_mode: str = "generic-assistant",
        prompt_key: str = "guiado_ptbr",
        voice_id: str = "Magpie-Multilingual.pt-BR.Female",
        tts_language: str = "pt-BR",
        max_output_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> None:
        self.repo_path = NEMOTRON_REPO_PATH
        self.pipeline_mode = pipeline_mode
        self.prompt_key = prompt_key
        self.voice_id = voice_id
        self.tts_language = tts_language
        self.base_url = base_url
        if max_output_tokens is None:
            try:
                max_output_tokens = int(
                    os.environ.get("OCULOS_NEMOTRON_MAX_TOKENS", "120")
                )
            except (TypeError, ValueError):
                max_output_tokens = 120
        if temperature is None:
            try:
                temperature = float(
                    os.environ.get("OCULOS_NEMOTRON_TEMPERATURE", "0.2")
                )
            except (TypeError, ValueError):
                temperature = 0.2
        self.max_output_tokens = max(1, int(max_output_tokens))
        self.temperature = float(temperature)
        self._cliente: Optional[NemotronRealtimeClient] = None
        self._event_cb = None
        self.conectado = False
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._loop_thread: Optional[threading.Thread] = None
        self._loop_ready = threading.Event()

    def _iniciar_loop_dedicado(self) -> None:
        """Cria e roda um event loop em thread dedicada."""
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        self._loop_ready.set()
        self._loop.run_forever()

    def _garantir_loop(self) -> None:
        """Garante que o loop dedicado esteja rodando."""
        if self._loop is None or self._loop.is_closed():
            self._loop_ready = threading.Event()
            self._loop_thread = threading.Thread(
                target=self._iniciar_loop_dedicado, daemon=True
            )
            self._loop_thread.start()
            self._loop_ready.wait(timeout=5)

    def _executar_async(self, coro, timeout_s: float = 25.0):
        """Executa uma corotina no loop dedicado."""
        self._garantir_loop()
        if self._loop is None or self._loop.is_closed():
            raise RuntimeError("Event loop dedicado não está disponível")
        futuro = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return futuro.result(timeout=timeout_s)

    def conectar(self) -> bool:
        """Conecta ao Nemotron Voice Agent (container na porta 7860)."""
        if self.conectado and self._cliente is not None:
            return True
        try:
            self._cliente = NemotronRealtimeClient(
                base_url=self.base_url,
                pipeline_mode=self.pipeline_mode,
                prompt_key=self.prompt_key,
                voice_id=self.voice_id,
                tts_language=self.tts_language,
                max_output_tokens=self.max_output_tokens,
                temperature=self.temperature,
            )
            # Registra o callback ANTES de conectar, para não perder a saudação
            # inicial (welcome) nem os primeiros deltas de áudio.
            self._cliente.event_cb = self._event_cb
            self._executar_async(self._cliente.connect(timeout_s=30.0), timeout_s=110.0)
            self.voice_id = self._cliente.voice_id
            self.conectado = True
            logger.info(
                "Nemotron Agente de Voz conectado (repositório: %s, voz: %s)",
                self.repo_path,
                self.voice_id,
            )
            return True
        except Exception as exc:  # falha de rede/Nemotron não deve travar o projeto
            logger.warning("Falha ao conectar Nemotron: %s", exc)
            self.conectado = False
            self._cliente = None
            return False

    def falar(self, texto: str, voice_id: Optional[str] = None) -> bool:
        """Envia texto para o Nemotron falar como guia (aguarda a resposta terminar)."""
        if not self.conectado or not self._cliente:
            logger.warning("Nemotron não conectado; não foi possível falar.")
            return False
        try:
            # Limpa o texto para o TTS não ler markdown, asteriscos ou barras.
            texto_limpo = _limpar_texto_para_tts(texto)
            if not texto_limpo:
                logger.warning("Texto vazio após limpeza; não enviando ao Nemotron.")
                return False
            self._executar_async(
                self._cliente.send_user_text(texto_limpo, voice_id=voice_id),
                timeout_s=170.0,
            )
            logger.info("Nemotron falou: %s", texto_limpo[:80])
            return True
        except Exception as exc:
            logger.warning("Falha ao falar via Nemotron: %s", exc)
            return False

    def set_event_callback(self, cb) -> None:
        """Define o callback que recebe TODOS os eventos do Nemotron (áudio, transcrições).

        Pode ser chamado antes de :meth:`conectar`; o callback fica guardado e é
        aplicado ao cliente assim que ele é criado.
        """
        self._event_cb = cb
        if self._cliente is not None:
            self._cliente.event_cb = cb

    def enviar_audio(self, pcm_b64: str) -> bool:
        """Encaminha um chunk PCM16 base64 (16 kHz mono) para o VAD do servidor."""
        if not self.conectado or not self._cliente:
            return False
        try:
            self._executar_async(self._cliente.send_audio_chunk(pcm_b64), timeout_s=5.0)
            return True
        except Exception as exc:
            logger.warning("Falha ao enviar áudio: %s", exc)
            return False

    def interromper(self) -> bool:
        """Cancela a resposta em andamento (barge-in)."""
        if not self.conectado or not self._cliente:
            return False
        try:
            self._executar_async(self._cliente.cancel_response(), timeout_s=5.0)
            return True
        except Exception as exc:
            logger.warning("Falha ao cancelar resposta: %s", exc)
            return False

    def trocar_voz(self, voice_id: str) -> bool:
        """Troca a voz do assistente (ex.: Aria para voz mais natural).

        Retorna False quando a sessão está usando voz local fixa (fallback Piper).
        """
        if not self.conectado or not self._cliente:
            return False
        try:
            ok = self._executar_async(
                self._cliente.set_voice(voice_id),
                timeout_s=20.0,
            )
            if ok:
                self.voice_id = voice_id
                logger.info("Voz do Nemotron trocada para %s", voice_id)
            return bool(ok)
        except Exception as exc:
            logger.warning("Falha ao trocar voz: %s", exc)
            return False

    def desconectar(self) -> None:
        """Desconecta do Nemotron e encerra o loop dedicado."""
        if self._cliente:
            try:
                self._executar_async(self._cliente.close(), timeout_s=10.0)
            except Exception as exc:  # falha ao fechar não deve travar
                logger.warning("Falha ao fechar Nemotron: %s", exc)
        self._cliente = None
        self.conectado = False
        loop = self._loop
        thread = self._loop_thread
        if loop is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(loop.stop)
            except Exception:
                pass
            if thread is not None and thread is not threading.current_thread():
                thread.join(timeout=3.0)
            try:
                loop.close()
            except Exception:
                pass
        self._loop = None
        self._loop_thread = None
        logger.info("Nemotron Agente de Voz desconectado.")

    def esta_conectado(self) -> bool:
        cliente = self._cliente
        return bool(
            self.conectado
            and cliente is not None
            and getattr(cliente, "_connected", True)
        )
