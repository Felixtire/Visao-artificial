"""Cliente WebSocket para o NVIDIA Nemotron Voice Agent (Realtime Gateway).

Conecta em ``WS /v1/realtime`` no servidor local (localhost:7860) e permite:
- configurar a sessão com o prompt de guia em português do Brasil;
- enviar um item de conversa com texto (evento espacial dos óculos);
- solicitar uma resposta falada do Nemotron (response.create);
- receber eventos de áudio PCM16 (base64) e transcrições de volta.

Usa stdlib + ``websockets``. Uma única corrotina (``listen()``) lê do WebSocket
e distribui os eventos: o callback ``event_cb`` recebe todos os eventos crus
(incluindo ``response.output_audio.delta``) e os futuros internos controlam o
handshake e o fim de cada resposta.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import ssl
import unicodedata
from typing import Any, Callable, Optional

try:
    import websockets
    from websockets.exceptions import ConnectionClosed
except ImportError as exc:  # pragma: no cover - dependência instalada via pyproject
    raise ImportError(
        "websockets não está instalado. Rode: pip install websockets"
    ) from exc

logger = logging.getLogger("oculos_assistivos.voice.nemotron_client")


def _limpar_texto_para_tts(texto: str) -> str:
    """Remove caracteres que o TTS pode ler literalmente ou que causam 'contra barra'.

    - Tira markdown: asteriscos, underscores, crases, backticks, hífens de lista.
    - Tira barras isoladas e caracteres de escape.
    - Remove emojis e símbolos não faláveis.
    - Colapsa espaços em branco.
    """
    if not texto:
        return ""
    t = texto
    # Remove markdown e símbolos de formatação
    t = re.sub(r"[\*`_~#>|\\-]+", " ", t)
    # Remove colchetes e parênteses de link markdown [texto](url)
    t = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", t)
    # Remove emojis / símbolos fora do alfabeto latino básico e pontuação comum
    t = "".join(
        ch for ch in t
        if unicodedata.category(ch) not in ("So", "Sk", "Sm", "Sc", "Sk")
        or ch in ".,!?;:()áêôãõàçÁÊÔÃÕÀÇ"
    )
    # Colapsa espaços
    t = re.sub(r"\s+", " ", t).strip()
    return t


class NemotronError(RuntimeError):
    """Erro retornado pelo Nemotron Voice Agent (evento ``error`` do gateway)."""

    def __init__(self, mensagem: str, codigo: Optional[str] = None) -> None:
        super().__init__(mensagem)
        self.codigo = codigo


class NemotronRealtimeClient:
    """Cliente para o Realtime Gateway do Nemotron Voice Agent."""

    def __init__(
        self,
        base_url: str = "wss://localhost:7860/v1",
        pipeline_mode: str = "generic-assistant",
        prompt_key: str = "guiado_ptbr",
        voice_id: str = "Magpie-Multilingual.pt-BR.Female",
        tts_language: str = "pt-BR",
        verify_ssl: bool = False,
        input_rate: int = 16000,
        output_rate: int = 24000,
        max_output_tokens: int = 120,
        temperature: float = 0.2,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.ws_url = f"{self.base_url}/realtime"
        self.pipeline_mode = pipeline_mode
        self.prompt_key = prompt_key
        self.voice_id = voice_id
        self.tts_language = tts_language
        self.verify_ssl = verify_ssl
        self.input_rate = input_rate
        self.output_rate = output_rate
        # Limita o tamanho da resposta falada e reduz divagação do LLM.
        self.max_output_tokens = max_output_tokens
        self.temperature = temperature
        # SSL desabilitado por padrão: o Nemotron local usa certificado
        # auto-assinado em /app/.certs. Em produção, usar certificado válido
        # e verify_ssl=True.
        self._ws: Optional[Any] = None
        self._connected = False
        self._listen_task: Optional[asyncio.Task] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None

        # Callback síncrono invocado para TODAS as mensagens recebidas
        self.event_cb: Optional[Callable[[dict], None]] = None

        # Estado de sessão / handshake
        self._session_created_evt: Optional[asyncio.Event] = None
        self._session_updated_evt: Optional[asyncio.Event] = None
        self._handshake_result: Optional[dict] = None
        self._welcome_evt: Optional[asyncio.Event] = None
        self._welcome_done = False
        self._pending_response: Optional[asyncio.Future] = None
        self._request_lock: Optional[asyncio.Lock] = None
        self._last_error: Optional[dict] = None
        # True quando a sessão aceita uma voz local (ex.: Piper) em vez das
        # vozes Magpie da nuvem; nesse caso trocas de voz são ignoradas.
        self.voice_local = False
        self._troca_voz_evt: Optional[asyncio.Event] = None

    # ------------------------------------------------------------------
    # Conexão / handshake
    # ------------------------------------------------------------------
    async def connect(self, timeout_s: float = 30.0) -> None:
        """Abre a WebSocket, envia ``session.update`` e aguarda ``session.updated``.

        O gateway Realtime só inicia o pipeline (ASR -> LLM -> TTS) depois de
        aceitar o ``session.update`` e responder ``session.updated``. Eventos de
        erro de readiness (ex.: ``services_not_ready``) chegam como ``error`` e
        são propagados como :class:`NemotronError`.

        Após o handshake, o pipeline envia sozinho a saudação inicial (welcome);
        não enviamos ``response.create`` aqui, pois o servidor rejeita respostas
        antes do primeiro turno do assistente.
        """
        self._loop = asyncio.get_running_loop()
        self._session_created_evt = asyncio.Event()
        self._session_updated_evt = asyncio.Event()
        self._welcome_evt = asyncio.Event()
        self._request_lock = asyncio.Lock()
        self._handshake_result = None
        self._welcome_done = False
        self._pending_response = None
        self._last_error = None

        logger.info("Conectando ao Nemotron em %s", self.ws_url)
        ssl_context = None if self.verify_ssl else ssl.SSLContext()
        if ssl_context is not None:
            ssl_context.check_hostname = False
            ssl_context.verify_mode = ssl.CERT_NONE
        try:
            self._ws = await asyncio.wait_for(
                websockets.connect(self.ws_url, ssl=ssl_context, max_size=None),
                timeout=timeout_s,
            )
        except Exception:
            self._connected = False
            self._ws = None
            raise
        self._connected = True
        logger.info("WebSocket conectado; aguardando session.created")

        # Única corrotina que chama ws.recv(): distribui eventos e futuros.
        self._listen_task = asyncio.create_task(self.listen())

        await asyncio.wait_for(self._session_created_evt.wait(), timeout=timeout_s)
        logger.info("session.created recebido; enviando session.update")

        await self._enviar_session_update()

        handshake_timeout = max(90.0, timeout_s)
        try:
            await asyncio.wait_for(self._session_updated_evt.wait(), timeout=handshake_timeout)
        except asyncio.TimeoutError as exc:
            await self.close()
            raise TimeoutError(
                "Timeout aguardando session.updated do Nemotron "
                f"({handshake_timeout:.0f}s)"
            ) from exc

        resultado = self._handshake_result or {}
        if resultado.get("type") == "error":
            erro = self._extrair_erro(resultado)
            await self.close()
            raise NemotronError(
                f"Nemotron recusou a sessão: {erro}",
                codigo=self._codigo_erro(resultado),
            )

        sessao = resultado.get("session") or {}
        voz_resolvida = sessao.get("voice")
        if not voz_resolvida:
            audio_out = (sessao.get("audio") or {}).get("output") or {}
            voz_resolvida = audio_out.get("voice")
        if isinstance(voz_resolvida, str) and voz_resolvida:
            if voz_resolvida != self.voice_id:
                logger.info(
                    "Voz resolvida pelo servidor: %s (solicitada: %s)",
                    voz_resolvida,
                    self.voice_id,
                )
            self.voice_id = voz_resolvida
            self.voice_local = not voz_resolvida.startswith("Magpie-")
        logger.info(
            "Sessão aceita pelo Nemotron (prompt=%s, voz=%s, local=%s)",
            self.prompt_key,
            self.voice_id,
            self.voice_local,
        )

    async def _enviar_session_update(self) -> None:
        """Envia ``session.update`` no formato do Realtime Gateway (pt-BR)."""
        session = {
            "type": "realtime",
            # Respostas curtas: o gateway repassa max_tokens/temperature ao LLM.
            "max_output_tokens": self.max_output_tokens,
            "temperature": self.temperature,
            # Sem "instructions": usamos o prompt catalogado no servidor
            # (prompts.yaml -> guiado_ptbr), sem sobrescrever com texto inline.
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": self.input_rate},
                    "turn_detection": {"type": "server_vad"},
                },
                "output": {
                    "format": {"type": "audio/pcm", "rate": self.output_rate},
                    "voice": self.voice_id,
                },
            },
            "nvidia": {
                "pipeline_mode": self.pipeline_mode,
                "prompt_key": self.prompt_key,
                "tts_language_code": self.tts_language,
            },
        }
        if not self._ws:
            raise RuntimeError("WebSocket não está disponível para session.update.")
        payload = {"type": "session.update", "session": session}
        logger.debug("Enviando session.update: %s", payload)
        await self._ws.send(json.dumps(payload))

    # ------------------------------------------------------------------
    # Envio de texto / pedido de resposta
    # ------------------------------------------------------------------
    async def aguardar_welcome(self, timeout_s: float = 30.0) -> bool:
        """Aguarda o primeiro ``response.done`` (saudação inicial do pipeline)."""
        if self._welcome_done:
            return True
        if self._welcome_evt is None:
            return False
        try:
            await asyncio.wait_for(self._welcome_evt.wait(), timeout=timeout_s)
            return True
        except asyncio.TimeoutError:
            return False

    async def send_user_text(self, text: str, voice_id: Optional[str] = None) -> None:
        """Envia um texto como se fosse o usuário falando, e solicita resposta.

        Se ``voice_id`` for fornecido e a voz atual não for local (fallback),
        troca a voz da sessão antes de falar.

        O Nemotron rejeita texto do cliente antes da 1ª resposta do assistente
        (welcome). Aguardamos esse turno inicial quando necessário.
        """
        if not self._connected or not self._ws or self._loop is None:
            raise RuntimeError("Cliente não conectado ao Nemotron")

        texto_limpo = _limpar_texto_para_tts(text)
        if not texto_limpo:
            logger.warning("Texto vazio após limpeza; não enviando ao Nemotron.")
            return

        lock = self._request_lock or asyncio.Lock()
        async with lock:
            if not self._welcome_done:
                logger.info("Aguardando saudação inicial (welcome) do Nemotron...")
                ok = await self.aguardar_welcome(timeout_s=30.0)
                if not ok:
                    if self._last_error:
                        raise NemotronError(
                            f"Nemotron não enviou a saudação inicial: {self._extrair_erro(self._last_error)}",
                            codigo=self._codigo_erro(self._last_error),
                        )
                    raise TimeoutError(
                        "Nemotron não enviou a saudação inicial (welcome) em 30s; "
                        "verifique os logs do contêiner."
                    )

            # Troca de voz (apenas para vozes de catálogo/NVCF; voz local é fixa)
            if voice_id and voice_id != self.voice_id:
                if self.voice_local:
                    logger.info(
                        "Voz local do fallback (%s) é fixa; ignorando troca para %s",
                        self.voice_id,
                        voice_id,
                    )
                else:
                    await self._trocar_voz(voice_id)

            logger.info("Enviando texto para o Nemotron: %s", texto_limpo)

            # conversation.item.create (texto do usuário)
            item = {
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": texto_limpo}],
                },
            }
            futura: asyncio.Future = self._loop.create_future()
            self._pending_response = futura
            try:
                await self._ws.send(json.dumps(item))
                await self._ws.send(json.dumps({"type": "response.create", "response": {}}))
                await asyncio.wait_for(asyncio.shield(futura), timeout=120.0)
            except asyncio.TimeoutError as exc:
                logger.warning("Timeout aguardando response.done do Nemotron")
                await self.cancel_response()
                raise TimeoutError("Timeout aguardando response.done do Nemotron") from exc
            finally:
                if self._pending_response is futura:
                    self._pending_response = None
                if not futura.done():
                    futura.cancel()

    async def set_voice(self, voice_id: str) -> bool:
        """Troca a voz da sessão ao vivo; retorna False se a voz for local (fixa)."""
        if not self._connected or not self._ws:
            raise RuntimeError("Cliente não conectado ao Nemotron")
        if not voice_id or voice_id == self.voice_id:
            return True
        if self.voice_local:
            logger.info(
                "Voz local do fallback (%s) é fixa; ignorando troca para %s",
                self.voice_id,
                voice_id,
            )
            return False
        await self._trocar_voz(voice_id)
        return self.voice_id == voice_id

    async def _trocar_voz(self, voice_id: str) -> None:
        """Troca a voz da sessão após o handshake (live session.update)."""
        logger.info("Trocando voz para %s", voice_id)
        patch = {
            "type": "realtime",
            "voice": voice_id,
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": self.input_rate},
                    "turn_detection": {"type": "server_vad"},
                },
                "output": {
                    "format": {"type": "audio/pcm", "rate": self.output_rate},
                    "voice": voice_id,
                },
            },
        }
        evt = asyncio.Event()
        self._troca_voz_evt = evt
        await self._ws.send(json.dumps({"type": "session.update", "session": patch}))
        try:
            await asyncio.wait_for(evt.wait(), timeout=15.0)
        except asyncio.TimeoutError:
            logger.warning("Timeout aguardando session.updated após troca de voz")
        else:
            self.voice_id = voice_id

    # ------------------------------------------------------------------
    # Leitura do WebSocket
    # ------------------------------------------------------------------
    async def listen(self) -> None:
        """Única corrotina que chama ws.recv(). Distribui eventos e futuros."""
        if not self._connected:
            raise RuntimeError("Cliente não conectado ao Nemotron")
        try:
            while self._connected:
                try:
                    raw = await self._ws.recv()
                except ConnectionClosed:
                    logger.warning("WebSocket fechado pelo servidor")
                    break
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    if self._connected:
                        logger.error("Erro ao ler WebSocket: %s", exc)
                    break

                # Mensagens binárias não fazem parte do protocolo JSON.
                if isinstance(raw, (bytes, bytearray)):
                    continue

                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if not isinstance(msg, dict):
                    continue

                self._despachar(msg)
        finally:
            self._finalizar_conexao()

    def _despachar(self, msg: dict) -> None:
        """Processa um evento do Nemotron e notifica o callback externo."""
        if self.event_cb is not None:
            try:
                self.event_cb(msg)
            except Exception as exc:
                logger.warning("event_cb falhou: %s", exc)

        t = msg.get("type")
        if t == "session.created":
            if self._session_created_evt is not None:
                self._session_created_evt.set()
        elif t == "session.updated":
            if self._troca_voz_evt is not None:
                self._troca_voz_evt.set()
                self._troca_voz_evt = None
            if self._session_updated_evt is not None and not self._session_updated_evt.is_set():
                self._handshake_result = msg
                self._session_updated_evt.set()
        elif t == "error":
            self._last_error = msg
            erro = msg.get("error", msg)
            codigo = self._codigo_erro(msg)
            logger.error("Erro do Nemotron [%s]: %s", codigo or "-", erro)
            if self._session_updated_evt is not None and not self._session_updated_evt.is_set():
                self._handshake_result = msg
                self._session_updated_evt.set()
            futura = self._pending_response
            if futura is not None and not futura.done():
                texto = self._extrair_erro(msg)
                futura.set_exception(NemotronError(texto, codigo=codigo))
                self._pending_response = None
        elif t in ("response.done", "response.cancelled"):
            # O gateway normalmente envia response.done mesmo após
            # response.cancel; tratar também response.cancelled evita manter
            # send_user_text esperando até o timeout se o evento vier isolado.
            self._welcome_done = True
            if self._welcome_evt is not None:
                self._welcome_evt.set()
            futura = self._pending_response
            if futura is not None and not futura.done():
                futura.set_result(msg)
                self._pending_response = None

    def _finalizar_conexao(self) -> None:
        self._connected = False
        if self._session_created_evt is not None:
            self._session_created_evt.set()
        if self._session_updated_evt is not None and not self._session_updated_evt.is_set():
            self._handshake_result = {
                "type": "error",
                "error": {"message": "Conexão encerrada antes do session.updated", "code": "connection_closed"},
            }
            self._session_updated_evt.set()
        futura = self._pending_response
        if futura is not None and not futura.done():
            futura.set_exception(RuntimeError("Conexão com o Nemotron encerrada"))
            self._pending_response = None

    @staticmethod
    def _codigo_erro(msg: dict) -> Optional[str]:
        erro = msg.get("error")
        if isinstance(erro, dict):
            codigo = erro.get("code")
            return str(codigo) if codigo else None
        return None

    @staticmethod
    def _extrair_erro(msg: dict) -> str:
        erro = msg.get("error", msg)
        if isinstance(erro, dict):
            return str(erro.get("message") or erro)
        return str(erro)

    # ------------------------------------------------------------------
    # Áudio de entrada / controle
    # ------------------------------------------------------------------
    async def send_audio_chunk(self, pcm_b64: str) -> None:
        """Envia um pedaço de PCM16 base64 para o buffer de entrada (VAD do servidor)."""
        if not self._connected or not self._ws:
            raise RuntimeError("Cliente não conectado ao Nemotron")
        await self._ws.send(json.dumps({
            "type": "input_audio_buffer.append",
            "audio": pcm_b64,
        }))

    async def clear_audio_buffer(self) -> None:
        if not self._connected or not self._ws:
            return
        try:
            await self._ws.send(json.dumps({"type": "input_audio_buffer.clear"}))
        except Exception:
            pass

    async def cancel_response(self) -> None:
        if not self._connected or not self._ws:
            return
        try:
            await self._ws.send(json.dumps({"type": "response.cancel"}))
        except Exception:
            pass

    async def close(self) -> None:
        """Fecha a WebSocket e encerra a corrotina de leitura."""
        self._connected = False
        task = self._listen_task
        if task is not None and not task.done() and task is not asyncio.current_task():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        self._listen_task = None
        if self._ws is not None:
            try:
                await self._ws.close()
            except Exception:
                pass
            logger.info("WebSocket fechado")
            self._ws = None
