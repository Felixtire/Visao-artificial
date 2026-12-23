"""VLM local opcional (via Ollama) para visão detalhada sob demanda.

O detector aberto (YOLOE) roda em tempo real a cada quadro. Este módulo é
acionado apenas quando o usuário faz uma pergunta visual: envia o quadro atual
da câmera dos óculos para um VLM local servido pelo Ollama e devolve uma
descrição curta em pt-BR. O texto é anexado ao contexto enviado ao Nemotron
Voice Agent — o agente de voz continua sendo o mesmo.

Configuração por variáveis de ambiente (opcionais):
    OCULOS_OLLAMA_URL      padrão http://127.0.0.1:11434
    OCULOS_VLM_MODEL       padrão lfm3-vl:2b
    OCULOS_VLM_TIMEOUT_S   padrão 15
    OCULOS_VLM_MAX_TOKENS  padrão 64
    OCULOS_VLM_NUM_CTX     padrão 4096 (mesmo valor no aquecimento e nas
                           perguntas, para o Ollama não recarregar o modelo)
    OCULOS_VLM_NUM_GPU     padrão 0 (CPU; o caminho CUDA do Ollama para
                           codificação de imagem está lento neste ambiente)
    OCULOS_VLM_KEEP_ALIVE  padrão 5m (libera a RAM do modelo após inatividade)
"""

from __future__ import annotations

import base64
import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.request
from typing import Optional

logger = logging.getLogger("vlm_visual")

OLLAMA_URL_PADRAO = "http://127.0.0.1:11434"
VLM_MODEL_PADRAO = "lfm3-vl:2b"

_PROMPT_SISTEMA = (
    "Você é o módulo de visão dos óculos assistivos de uma pessoa cega ou com baixa visão. "
    "Olhe a imagem atual da câmera e responda à pergunta do usuário em português do Brasil, "
    "em no máximo duas frases curtas e objetivas. "
    "Descreva somente o que estiver nítido e claramente visível na imagem atual. "
    "Não adivinhe e não complete a cena com suposições: se não tiver certeza do que é um "
    "objeto, uma cor, uma roupa ou um texto, diga brevemente que não dá para identificar "
    "com segurança. "
    "Se o objeto ou detalhe perguntado não aparecer na imagem, diga brevemente que não aparece; "
    "não presuma objetos fora do enquadramento. "
    "Nunca afirme que o caminho está livre ou que é seguro atravessar. "
    "Não diga que você é um modelo de linguagem ou assistente virtual; fale apenas do que a câmera mostra."
)


def _abrir_sem_proxy(req: urllib.request.Request, timeout: float):
    """Abre uma requisição HTTP local sem passar por proxy do sistema."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return opener.open(req, timeout=timeout)


def _limpar_resposta(texto: str) -> str:
    texto = (texto or "").strip()
    texto = re.sub(r"<think>.*?</think>", "", texto, flags=re.S | re.I).strip()
    texto = re.sub(r"\s+", " ", texto)
    return texto.strip()


class VLMVisual:
    """Cliente mínimo do endpoint local do Ollama para perguntas visuais."""

    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout_s: Optional[float] = None,
    ) -> None:
        self.model = model or os.environ.get("OCULOS_VLM_MODEL", VLM_MODEL_PADRAO)
        self.base_url = (base_url or os.environ.get("OCULOS_OLLAMA_URL", OLLAMA_URL_PADRAO)).rstrip("/")
        self.timeout_s = timeout_s or float(os.environ.get("OCULOS_VLM_TIMEOUT_S", "15"))
        self.max_tokens = int(os.environ.get("OCULOS_VLM_MAX_TOKENS", "64"))
        self.num_ctx = int(os.environ.get("OCULOS_VLM_NUM_CTX", "4096"))
        self.num_gpu = int(os.environ.get("OCULOS_VLM_NUM_GPU", "0"))
        self.keep_alive = os.environ.get("OCULOS_VLM_KEEP_ALIVE", "5m")
        self._lock = threading.Lock()
        self._disponivel_cache: Optional[bool] = None
        self._disponivel_ts = 0.0

    def _modelo_instalado(self) -> bool:
        agora = time.monotonic()
        with self._lock:
            if self._disponivel_cache is not None and (agora - self._disponivel_ts) < 20.0:
                return self._disponivel_cache
        disponivel = False
        try:
            req = urllib.request.Request(
                f"{self.base_url}/api/tags", headers={"Accept": "application/json"}
            )
            with _abrir_sem_proxy(req, timeout=2.0) as resp:
                dados = json.loads(resp.read().decode("utf-8", errors="ignore"))
            nomes: set[str] = set()
            for item in dados.get("models", []) or []:
                for chave in ("name", "model"):
                    valor = item.get(chave)
                    if valor:
                        nomes.add(str(valor))
            disponivel = (
                self.model in nomes
                or f"{self.model}:latest" in nomes
                or any(n.startswith(f"{self.model}:") for n in nomes)
            )
        except Exception:
            disponivel = False
        with self._lock:
            self._disponivel_cache = disponivel
            self._disponivel_ts = agora
        return disponivel

    def disponivel(self) -> bool:
        return self._modelo_instalado()

    def aquecer(self) -> bool:
        """Carrega o modelo no Ollama em segundo plano (evita atraso na 1ª pergunta)."""
        if not self._modelo_instalado():
            return False
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": "ok"}],
            "stream": False,
            "think": False,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": 0,
                "num_predict": 1,
                "num_ctx": self.num_ctx,
                "num_gpu": self.num_gpu,
            },
        }
        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        try:
            with _abrir_sem_proxy(req, timeout=self.timeout_s) as resp:
                resp.read()
            return True
        except Exception as exc:
            logger.warning("Falha ao pré-aquecer VLM: %s", exc)
            return False

    def descrever(self, imagem_jpeg: bytes, pergunta: str) -> Optional[str]:
        """Descreve a imagem respondendo à pergunta; retorna None se indisponível."""
        if not imagem_jpeg or not pergunta or not pergunta.strip():
            return None
        if not self._modelo_instalado():
            return None

        b64 = base64.b64encode(imagem_jpeg).decode("ascii")
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": f"{_PROMPT_SISTEMA}\n\nPergunta do usuário: {pergunta.strip()}",
                    "images": [b64],
                }
            ],
            "stream": False,
            "think": False,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": 0.0,
                "num_predict": self.max_tokens,
                "num_ctx": self.num_ctx,
                "num_gpu": self.num_gpu,
            },
        }
        dados = json.dumps(payload).encode("utf-8")
        for tentativa in range(2):
            req = urllib.request.Request(
                f"{self.base_url}/api/chat",
                data=dados,
                headers={"Content-Type": "application/json", "Accept": "application/json"},
                method="POST",
            )
            try:
                with _abrir_sem_proxy(req, timeout=self.timeout_s) as resp:
                    bruto = resp.read().decode("utf-8", errors="ignore")
                corpo = json.loads(bruto)
                conteudo = _limpar_resposta((corpo.get("message") or {}).get("content", ""))
                if conteudo:
                    return conteudo
                return None
            except urllib.error.HTTPError as exc:
                detalhe = ""
                try:
                    detalhe = exc.read().decode("utf-8", errors="ignore")[:200]
                except Exception:
                    pass
                # Alguns modelos não aceitam o parâmetro "think": tenta sem ele.
                if exc.code == 400 and tentativa == 0 and "think" in payload:
                    payload.pop("think", None)
                    dados = json.dumps(payload).encode("utf-8")
                    continue
                logger.warning("VLM HTTP %s: %s", exc.code, detalhe)
                return None
            except Exception as exc:
                logger.warning("VLM indisponível (%s): %s", type(exc).__name__, exc)
                with self._lock:
                    self._disponivel_cache = False
                    self._disponivel_ts = time.monotonic()
                return None
        return None
