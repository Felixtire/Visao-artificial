"""Transcrição local de fala em pt-BR com faster-whisper.

Substitui o reconhecimento do navegador (Web Speech API), que às vezes troca
ou perde palavras em português. O áudio PCM16 16 kHz chega do navegador pelo
WebSocket /ws/mic do back-end e é transcrito localmente (sem enviar áudio
para serviços externos).

Configuração por variáveis de ambiente:
    OCULOS_ASR_MODEL    modelo faster-whisper (padrão: "small")
    OCULOS_ASR_DEVICE   "auto" | "cuda" | "cpu" (padrão: "auto")
    OCULOS_ASR_COMPUTE  tipo de cálculo (padrão: int8_float16 na GPU, int8 na CPU)
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

logger = logging.getLogger("asr_local")

# Vocabulário do domínio: ajuda o Whisper a acertar palavras dos comandos
# típicos dos óculos assistivos (em pt-BR, sem acentos para não enviesar).
PROMPT_DOMINIO = (
    "Perguntas em português do Brasil para óculos assistivos de pessoas cegas "
    "ou com baixa visão: caminho, obstáculo, cadeira, mesa, cama, porta, degrau, "
    "escada, rampa, guie, me ajude a chegar, para onde eu vou, o que tem na minha "
    "frente, qual a cor da camiseta, o que está escrito, câmera."
)

# Mantém as referências dos diretórios de DLL adicionados (os.add_dll_directory
# remove o diretório quando o objeto é coletado).
_DLL_HANDLES: list = []


def _preparar_dlls_windows() -> None:
    """No Windows, expõe as DLLs do torch/ctranslate2 (cuBLAS/cuDNN).

    O ctranslate2 precisa carregar cublas64_12.dll e cudnn; no venv elas ficam
    em torch/lib e ctranslate2. Sem isso a transcrição em CUDA falha com
    "Library cublas64_12.dll is not found or cannot be loaded".
    """
    if os.name != "nt":
        return
    site = Path(sys.prefix) / "Lib" / "site-packages"
    candidatos = [site / "torch" / "lib", site / "ctranslate2"]
    for pasta in candidatos:
        if not pasta.is_dir():
            continue
        try:
            _DLL_HANDLES.append(os.add_dll_directory(str(pasta)))
        except Exception:
            pass
        atual = os.environ.get("PATH", "")
        if str(pasta) not in atual.split(os.pathsep):
            os.environ["PATH"] = str(pasta) + os.pathsep + atual


def pcm16_para_float32(pcm: bytes) -> np.ndarray:
    """Converte PCM16 little-endian mono em float32 normalizado (-1..1)."""
    if not pcm:
        return np.zeros(0, dtype=np.float32)
    if len(pcm) % 2:
        pcm = pcm[:-1]
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0


class TranscritorLocal:
    """Carrega o faster-whisper sob demanda e transcreve áudio 16 kHz."""

    def __init__(self) -> None:
        self.model_name = os.environ.get("OCULOS_ASR_MODEL", "small")
        self.device_pref = os.environ.get("OCULOS_ASR_DEVICE", "auto").lower()
        self._model = None
        self._device: str | None = None
        self._compute: str | None = None
        self._erro: str | None = None
        self._lock = threading.Lock()       # serializa transcrições/carga
        self._load_lock = threading.Lock()  # evita carregar duas vezes
        self._aquecendo = False

    # ------------------------------------------------------------------
    # Estado
    # ------------------------------------------------------------------
    @property
    def pronto(self) -> bool:
        return self._model is not None

    @property
    def carregando(self) -> bool:
        return self._aquecendo and self._model is None

    @property
    def erro(self) -> str | None:
        return self._erro

    @property
    def info(self) -> dict:
        return {
            "modelo": self.model_name,
            "dispositivo": self._device,
            "calculo": self._compute,
            "pronto": self.pronto,
        }

    # ------------------------------------------------------------------
    # Carga
    # ------------------------------------------------------------------
    def _carregar(self) -> bool:
        if self._model is not None:
            return True
        with self._load_lock:
            if self._model is not None:
                return True
            self._aquecendo = True
            self._erro = None
            t0 = time.perf_counter()
            try:
                _preparar_dlls_windows()
                from faster_whisper import WhisperModel

                tentativas: list[tuple[str, str]] = []
                compute_env = os.environ.get("OCULOS_ASR_COMPUTE")
                if self.device_pref in ("auto", "cuda"):
                    cuda_ok = False
                    try:
                        import ctranslate2

                        cuda_ok = ctranslate2.get_cuda_device_count() > 0
                    except Exception:
                        cuda_ok = False
                    if cuda_ok:
                        tentativas.append(("cuda", compute_env or "int8_float16"))
                if self.device_pref in ("auto", "cpu") or not tentativas:
                    tentativas.append(("cpu", compute_env or "int8"))

                ultimo_erro: Exception | None = None
                for device, compute in tentativas:
                    try:
                        self._model = WhisperModel(
                            self.model_name, device=device, compute_type=compute
                        )
                        self._device = device
                        self._compute = compute
                        # Executa uma inferência curta para aquecer os kernels
                        # CUDA/oneDNN; sem isso a primeira fala real leva ~6 s
                        # a mais mesmo com o modelo já carregado.
                        try:
                            for _ in self._model.transcribe(
                                np.zeros(8000, dtype=np.float32),
                                language="pt",
                                beam_size=1,
                                vad_filter=False,
                            ):
                                pass
                        except Exception as exc:
                            logger.debug("Warmup do ASR falhou: %s", exc)
                        logger.info(
                            "ASR local pronto: faster-whisper %s em %s (%s) em %.1fs",
                            self.model_name, device, compute,
                            time.perf_counter() - t0,
                        )
                        return True
                    except Exception as exc:
                        ultimo_erro = exc
                        logger.warning(
                            "ASR local falhou em %s/%s: %s", device, compute, exc
                        )
                raise RuntimeError(str(ultimo_erro) if ultimo_erro else "sem dispositivo")
            except Exception as exc:
                self._erro = f"{type(exc).__name__}: {exc}"
                logger.error("ASR local indisponível: %s", self._erro)
                return False
            finally:
                self._aquecendo = False

    def aquecer(self) -> bool:
        """Carrega o modelo em segundo plano (idempotente)."""
        if self._model is not None:
            return True
        self._aquecendo = True
        return self._carregar()

    # ------------------------------------------------------------------
    # Transcrição
    # ------------------------------------------------------------------
    def transcrever(
        self,
        audio: bytes | np.ndarray,
        sample_rate: int = 16000,
        language: str = "pt",
    ) -> str:
        """Transcreve áudio PCM16 (bytes) ou float32 mono e devolve o texto."""
        if isinstance(audio, (bytes, bytearray, memoryview)):
            amostras = pcm16_para_float32(bytes(audio))
        else:
            amostras = np.asarray(audio, dtype=np.float32).reshape(-1)
        duracao = len(amostras) / float(sample_rate)
        if duracao < 0.25 or not np.any(np.abs(amostras) > 1e-4):
            return ""
        with self._lock:
            if not self._carregar():
                raise RuntimeError(self._erro or "ASR local indisponível")
            segmentos, _info = self._model.transcribe(
                amostras,
                language=language,
                beam_size=5,
                vad_filter=True,
                condition_on_previous_text=False,
                initial_prompt=PROMPT_DOMINIO,
            )
            texto = " ".join(s.text.strip() for s in segmentos if s.text).strip()
        return " ".join(texto.split())
