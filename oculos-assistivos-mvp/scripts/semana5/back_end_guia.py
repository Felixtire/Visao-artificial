"""Back-end do Centro de Comando — Óculos Assistivos + Nemotron Voice Agent.

Servidor FastAPI que roda localmente no host Windows e:

1. Abre a câmera com pop-up de permissão e janela ao vivo (regras GEMINI.md)
2. Roda YOLOE (detecção aberta) + fonte de profundidade local (Depth Anything
   V2 Small, com fallback MiDaS) e, sob demanda em perguntas visuais, consulta
   um VLM local (Ollama) para detalhes como cores, roupas e textos
3. Gera eventos espaciais (mapa 2.5D + alertas) e registra os alertas em log
4. Usa o Nemotron Voice Agent (WSS localhost:7860) como guia falado em pt-BR:
   o agente fala quando o usuário pede (apresentação, microfone ou texto) e,
   enquanto há destino ativo ou pedido recente de orientação de caminho,
   envia atualizações proativas curtas quando a cena muda; alertas isolados
   da câmera continuam apenas registrados em log (não disparam voz sozinhos)
5. Repassa o áudio PCM (response.output_audio.delta) e as transcrições para o
   navegador via WebSocket /ws, onde o HTML toca a voz com Web Audio API
6. Expõe endpoints HTTP para o HTML (centro de comando):
   - GET  /status        — status dos módulos
   - GET  /video_feed    — stream MJPEG da câmera com detecções overlay
   - POST /conectar      — conectar ao Nemotron
   - POST /desconectar   — desconectar do Nemotron
   - POST /falar         — enviar texto para o Nemotron falar (guia)
   - POST /apresentacao  — pedir ao guia a apresentação inicial
   - GET  /alertas       — alertas recentes
   - GET  /logs          — logs do sistema
   - POST /configurar-camera — iniciar câmera + YOLO + profundidade
   - POST /parar-camera  — parar câmera
   - WS   /ws            — áudio/transcrições/eventos do guia em tempo real
   - WS   /ws/mic        — microfone do navegador (PCM16 16 kHz) com supressão de ruído/foco na voz, VAD Silero e faster-whisper local (pt-BR)

Execução:
    python scripts/semana5/back_end_guia.py
Abra então: scripts/semana5/centro_comando.html no navegador.
"""

from __future__ import annotations

import asyncio
import base64
import csv
import datetime
import logging
import os
import re
import threading
import time
import traceback
import unicodedata
from collections import deque
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel
import uvicorn

from oculos_assistivos.capture import require_camera_permission
from oculos_assistivos.depth import (
    CameraIntrinsics,
    DepthFrame,
    MotionAnalyzer,
    TemporalDepthFilter,
    analisar_geometria,
    converter_para_metrico,
    criar_depth_source,
    estimar_escala_relativa,
    resolver_nome_modelo,
)
from oculos_assistivos.spatial import (
    AlertConfig,
    DepthCalibrator,
    Detection,
    SpatialPipeline,
    descrever_caminho,
    ocupacao_zonas_caminho,
    proximidade_pt,
)
from oculos_assistivos.spatial.alerts import class_pt, zone_pt
from oculos_assistivos.voice.asr_local import TranscritorLocal
from oculos_assistivos.voice.nemotron_agente import NemotronAgenteVoz
from oculos_assistivos.voice.vlm_visual import VLMVisual
from oculos_assistivos.agregados import (
    DetectorVAD,
    LeitorOCR,
    SupressorRuido,
    SuavizadorDeteccoes,
    avaliar_qualidade,
    descrever_qualidade_pt,
    status_agregados,
)
from oculos_assistivos.agregados.config import (
    denoise_ativo,
    ocr_ativo,
    smooth_ativo,
    vad_ativo,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("back_end_guia")


def _configurar_threads_inferencia() -> int:
    """Limita threads do PyTorch/OpenMP para não travar captura e vídeo.

    O padrão do PyTorch (10 threads OpenMP em espera ativa) ocupava quase
    todos os núcleos e derrubava o loop ao vivo para ~5 FPS. Com 2 threads e
    espera passiva a CPU fica livre para o leitor da câmera e o stream MJPEG.
    Pode ser ajustado por OCULOS_TORCH_THREADS.
    """
    try:
        n = int(os.environ.get("OCULOS_TORCH_THREADS", "2"))
    except (TypeError, ValueError):
        n = 2
    n = max(1, min(n, max(1, os.cpu_count() or 2)))
    for var, val in (
        ("OMP_WAIT_POLICY", "PASSIVE"),
        ("KMP_BLOCKTIME", "0"),
        ("OMP_NUM_THREADS", str(n)),
        ("MKL_NUM_THREADS", str(n)),
        ("OPENBLAS_NUM_THREADS", str(n)),
    ):
        os.environ.setdefault(var, val)
    return n


_THREADS_INFERENCIA_PADRAO = _configurar_threads_inferencia()

app = FastAPI(title="Centro de Comando — Óculos Assistivos")

@app.on_event("startup")
async def _capturar_loop():
    global http_loop
    http_loop = asyncio.get_running_loop()
    _iniciar_thread_proatividade()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Permite file:// (origin null) e localhost
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================
# Event loop dedicado em thread separada (para chamadas assíncronas ao Nemotron)
# ============================================================
_loop: Optional[asyncio.AbstractEventLoop] = None
http_loop: Optional[asyncio.AbstractEventLoop] = None
_loop_thread: Optional[threading.Thread] = None
_loop_ready = threading.Event()

def _iniciar_loop_dedicado():
    """Cria e roda um event loop em thread dedicada, para que
    asyncio.run_coroutine_threadsafe funcione do FastAPI (síncrono)."""
    global _loop
    _loop = asyncio.new_event_loop()
    asyncio.set_event_loop(_loop)
    _loop_ready.set()
    _loop.run_forever()

_loop_thread = threading.Thread(target=_iniciar_loop_dedicado, daemon=True)
_loop_thread.start()
_loop_ready.wait(timeout=5)

def executar_async(coro, timeout_s: float = 20.0):
    """Executa uma corotina no loop dedicado e aguarda o resultado."""
    if _loop is None or _loop.is_closed():
        raise RuntimeError("Event loop dedicado não está disponível")
    futuro = asyncio.run_coroutine_threadsafe(coro, _loop)
    return futuro.result(timeout=timeout_s)

# ============================================================
# Estado global
# ============================================================
class Estado:
    def __init__(self) -> None:
        self.camera_ativa = False
        self.camera_fonte: int | str | None = None
        self.camera_rotacao: int = 0
        # Controle de fala: serializa pedidos do usuário e atualizações
        # proativas para nunca sobrepor duas respostas do Nemotron.
        self.fala_lock = threading.Lock()
        self.nemotron_conectado = False
        self.voz_falando = False
        self.captura_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self.agente: Optional[NemotronAgenteVoz] = None
        self.guia = None
        self.alertas_recentes: deque = deque(maxlen=50)
        self.logs: deque = deque(maxlen=100)
        self.frame_atual: Optional[np.ndarray] = None
        self.frame_limpo: Optional[np.ndarray] = None
        self.frame_limpo_ts: float = 0.0
        # Stream fluido: o leitor publica o quadro bruto mais recente e o
        # processamento de IA roda em paralelo, anexando as últimas caixas.
        self.preview_lock = threading.Lock()
        self.preview_versao: int = 0
        self.frame_camera: Optional[np.ndarray] = None
        self.frame_camera_seq: int = 0
        self.frame_camera_ts: float = 0.0
        self.camera_fps: float = 0.0
        self.fps_ia: float = 0.0
        self.frame_camera_sessao: int = 0
        self.tempos_ms: dict = {}
        self.ultimas_anotacoes: list = []
        self.ultimo_resumo_mapa: str = ""
        self.ultimo_alerta_preview: Optional[str] = None
        self._novo_frame_event = threading.Event()
        # Memória do destino pedido ("chegar na porta") e últimas detecções
        # estáveis para orientar passo a passo sem inventar localização.
        self.ultimos_obstaculos: list = []
        self.destino_ativo: Optional[dict] = None
        self.destino_ativo_ts: float = 0.0
        self.guia_destino: Optional[str] = None
        # Modo de orientação de caminho (pedido sem destino explícito) e
        # controle das atualizações proativas curtas enquanto o guia acompanha.
        self.orientacao_ativa_ts: float = 0.0
        self.ultima_orientacao_proativa: str = ""
        self.proatividade_em_andamento: bool = False
        self.proatividade_candidata: str = ""
        self.proatividade_candidata_desde: float = 0.0
        self.ultima_fala_usuario_ts: float = 0.0
        self.ultimo_audio_mic_ts: float = 0.0
        self.mic_em_transcricao: int = 0
        self.ultima_fala_guia_ts: float = 0.0
        self.ultimo_alerta: Optional[str] = None
        self.descricao_camera: Optional[str] = None
        self.orientacao_caminho: Optional[str] = None
        self.camera_frame_ts: float = 0.0
        self.depth_status: dict = {}
        self.motion_status: dict = {}
        self.depth_visual: Optional[np.ndarray] = None
        self.vlm = VLMVisual()
        self.asr = TranscritorLocal()
        self.ocr = LeitorOCR()
        self.vad = DetectorVAD()
        self.denoiser = SupressorRuido()
        self.qualidade_status = None
        self.vad_prewarm_iniciado = False
        self.vlm_prewarm_iniciado = False
        self.ws_clients: set[asyncio.Queue] = set()

estado = Estado()

def broadcast_evento(msg: dict) -> None:
    """Envia uma mensagem JSON para todos os WebSockets conectados."""
    loop = http_loop
    if loop is None:
        return

    def _put() -> None:
        for q in list(estado.ws_clients):
            try:
                if q.full():
                    q.get_nowait()  # descarta o mais antigo (ex.: áudio atrasado)
                q.put_nowait(msg)
            except Exception:
                pass

    try:
        loop.call_soon_threadsafe(_put)
    except Exception:
        pass

def log(texto: str, tipo: str = "info") -> None:
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    estado.logs.append(f"[{ts}] {texto}")
    logger.info(texto)

def adicionar_alerta(mensagem: str) -> None:
    """Registra alerta apenas no log — não dispara TTS automaticamente.

    A voz do guia responde a pedidos do usuário (apresentação, pergunta,
    destino ou modo de orientação de caminho); alertas isolados não
    interrompem nem falam sozinhos.
    """
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    estado.alertas_recentes.append(f"[{ts}] {mensagem}")
    estado.ultimo_alerta = mensagem
    logger.info("[ALERTA] %s", mensagem)


# Memória temporal das detecções: evita que objetos reconhecidos em alguns
# frames (ex.: cadeira) sumam da descrição por oscilação do YOLO, mas exige
# mais confirmações e expira rápido para não manter objetos-fantasma.
DETECAO_TTL_S = 1.5
DETECAO_MIN_HITS = 3
MAX_OBJETOS_DESCRICAO = 6
MAX_PESSOAS_DETALHADAS = 5


def _eh_pessoa(obs) -> bool:
    return str(getattr(obs, "class_name", "")).lower() == "person"


def _chave_memoria_deteccao(obs, track_id=None):
    """Pessoas são memorizadas por track_id para contar cada uma separadamente.

    As demais classes continuam indexadas pela classe (guarda a ocorrência
    mais próxima), evitando repetir o mesmo objeto na descrição.
    """
    classe = str(getattr(obs, "class_name", ""))
    if _eh_pessoa(obs) and track_id is not None:
        try:
            return ("person", int(track_id))
        except (TypeError, ValueError):
            pass
    return ("class", classe)


def _atualizar_memoria_deteccoes(
    memoria: dict,
    obstaculos,
    frame_id: int,
    agora: float,
    *,
    ttl_s: float = DETECAO_TTL_S,
    min_hits: int = DETECAO_MIN_HITS,
    track_ids=None,
) -> list:
    """Registra as detecções do frame e devolve os objetos estáveis recentes.

    Pessoas usam o track_id (quando disponível) como chave, para que várias
    pessoas no mesmo quadro não sejam colapsadas em uma só e a contagem
    aproximada seja possível. As demais classes seguem indexadas pela classe,
    guardando a ocorrência mais próxima. O objeto só entra na descrição depois
    de `min_hits` frames distintos e desaparece após `ttl_s`.
    """
    ids = list(track_ids) if track_ids is not None else []
    if len(ids) == len(obstaculos):
        pares = list(zip(obstaculos, ids))
    else:
        pares = [(o, None) for o in obstaculos]
    for o, track_id in pares:
        chave = _chave_memoria_deteccao(o, track_id)
        reg = memoria.get(chave)
        if reg is None:
            memoria[chave] = {
                "obs": o,
                "first_seen": agora,
                "last_seen": agora,
                "hits": 1,
                "last_frame": frame_id,
            }
            continue
        reg["last_seen"] = agora
        if reg["last_frame"] == frame_id:
            # Mesma chave repetida no frame: mantém a detecção mais próxima.
            atual = reg["obs"]
            if (o.distance_m, -o.confidence) < (atual.distance_m, -atual.confidence):
                reg["obs"] = o
        else:
            # Frame novo: substitui pela observação atual (zona/proximidade frescas).
            reg["obs"] = o
            reg["last_frame"] = frame_id
            reg["hits"] += 1

    # Descarta objetos que não são vistos há mais de ttl_s
    for chave in list(memoria):
        if agora - memoria[chave]["last_seen"] > ttl_s:
            del memoria[chave]

    return [
        reg["obs"]
        for reg in memoria.values()
        if reg["hits"] >= min_hits
        and (agora - reg["last_seen"]) <= ttl_s
    ]


def _pessoas_detectadas(obstaculos) -> list:
    """Pessoas estáveis detectadas, ordenadas da aparentemente mais perto."""
    pessoas = [o for o in (obstaculos or []) if _eh_pessoa(o)]
    return sorted(
        pessoas,
        key=lambda o: (float(o.distance_m), -float(getattr(o, "confidence", 0.0))),
    )


def _descrever_pessoas(pessoas) -> str:
    """Linha curta de presença/quantidade aproximada de pessoas para o guia."""
    pessoas = list(pessoas or [])
    if not pessoas:
        return (
            "Pessoas detectadas agora: nenhuma (contagem aproximada da detecção "
            "automática; pode não reconhecer alguém fora do enquadramento, "
            "distante, parcialmente oculto ou com pouca luz)."
        )
    n = len(pessoas)
    itens = []
    for o in pessoas[:MAX_PESSOAS_DETALHADAS]:
        local = f"{zone_pt(o.zone)}, {_proximidade_pt(o)}"
        itens.append(f"1 {local}" if n > 1 else local)
    restantes = n - MAX_PESSOAS_DETALHADAS
    if restantes > 0:
        itens.append(
            f"e mais {restantes} pessoa" + ("" if restantes == 1 else "s")
        )
    rotulo = "1 pessoa" if n == 1 else f"{n} pessoas"
    return (
        f"Pessoas detectadas agora: {rotulo} (contagem aproximada da detecção "
        f"automática; {', '.join(itens)})."
    )


def _descrever_cena(obstaculos) -> str:
    """Monta uma frase curta em pt-BR com pessoas e objetos vistos pela câmera.

    Pessoas vêm em linha própria com contagem aproximada (sem prometer
    ausência). Ordena os demais objetos do aparentemente mais perto para o mais
    ao fundo e usa vocabulário falado (tradução de classes, zonas e proximidade
    relativa/metros). O detector não observa cores, roupas nem textos; isso é
    declarado no contexto montado por `_montar_texto_com_contexto`.
    """
    obstaculos = list(obstaculos or [])
    pessoas = _pessoas_detectadas(obstaculos)
    outros = [o for o in obstaculos if not _eh_pessoa(o)]
    linha_pessoas = _descrever_pessoas(pessoas)
    if not outros:
        return (
            f"Câmera ativa. {linha_pessoas} "
            "Nenhum outro objeto reconhecido neste instante."
        )
    ordenados = sorted(outros, key=lambda o: float(o.distance_m))
    partes = [
        f"{class_pt(o.class_name)} {zone_pt(o.zone)}, {_proximidade_pt(o)}"
        for o in ordenados[:MAX_OBJETOS_DESCRICAO]
    ]
    return (
        f"Câmera ativa. {linha_pessoas} Outros objetos detectados "
        "(detecção automática aproximada, do aparentemente mais perto para o "
        "mais ao fundo): " + "; ".join(partes) + "."
    )


def _proximidade_pt(o) -> str:
    """Descreve a proximidade de um obstáculo sem inventar metros sem escala."""
    return proximidade_pt(o)


def _ocupacao_zonas_caminho(
    depth_ref, obstaculos
) -> tuple[dict[str, float], dict[str, float]]:
    """Heurística de ocupação por terço do quadro (delegada a spatial.guidance)."""
    return ocupacao_zonas_caminho(depth_ref, obstaculos)


def _descrever_caminho(depth_ref, obstaculos, geometria=None) -> str:
    """Orientação aproximada de caminho (delegada a spatial.guidance).

    Aceita `DepthFrame` (relativo ou métrico) ou mapa legado; nunca afirma que
    o caminho está desimpedido e sempre encerra com a frase de segurança.
    """
    return descrever_caminho(depth_ref, obstaculos, geometria=geometria)


def _resumo_profundidade_movimento_contexto() -> list[str]:
    """Linhas curtas de profundidade/geometria/movimento para o contexto do guia."""
    linhas: list[str] = []
    depth = estado.depth_status or {}
    if depth:
        modelo = depth.get("modelo", "modelo local")
        if depth.get("is_metric"):
            linhas.append(
                "Profundidade: estimativa métrica aproximada ativa "
                f"(modelo {modelo}; distâncias em metros aproximados, não exatas)."
            )
        else:
            linhas.append(
                "Profundidade: estimativa relativa aproximada ativa "
                f"(modelo {modelo}; sem metros exatos)."
            )
        geo = depth.get("geometry")
        if isinstance(geo, dict):
            partes = []
            if geo.get("floor_detectado"):
                altura = geo.get("camera_height_m")
                if isinstance(altura, (int, float)):
                    partes.append(
                        f"chão detectado (altura de câmera estimada ~{altura:.1f} m)"
                    )
                else:
                    partes.append("chão detectado")
            else:
                partes.append("chão não detectado (altura de câmera assumida)")
            degrau = geo.get("degrau") or {}
            if isinstance(degrau, dict) and degrau.get("detectado"):
                try:
                    dist_deg = float(degrau.get("distancia_m", 0.0))
                except (TypeError, ValueError):
                    dist_deg = 0.0
                partes.append(
                    f"possível degrau/desnível experimental a ~{dist_deg:.1f} m"
                )
            linhas.append("Geometria 3D aproximada: " + "; ".join(partes) + ".")
    mov = estado.motion_status or {}
    if mov:
        if mov.get("approaching"):
            detalhe = []
            vel = mov.get("approach_speed_mps")
            if isinstance(vel, (int, float)):
                detalhe.append(f"velocidade de aproximação ~{float(vel):.2f} m/s")
            elif isinstance(mov.get("approach_rate_rel_s"), (int, float)):
                detalhe.append("variação relativa de proximidade detectada")
            linhas.append(
                "Movimento pela câmera: aproximação detectada"
                + (f" ({'; '.join(detalhe)})" if detalhe else "")
                + " — pista aproximada, não é certeza."
            )
        else:
            linhas.append(
                "Movimento pela câmera: sem indício de aproximação no momento."
            )
    return linhas


def _resolver_depth_every(valor) -> int:
    """Intervalo de inferência de profundidade (1 = todo frame; padrão 2)."""
    bruto = valor if valor is not None else os.environ.get("OCULOS_DEPTH_EVERY", "2")
    try:
        n = int(bruto)
    except (TypeError, ValueError):
        n = 2
    return max(1, min(6, n))


def _resolver_fov_camera(valor) -> float:
    """FOV horizontal em graus (config explícita ou OCULOS_CAMERA_FOV_H)."""
    bruto = (
        valor
        if valor is not None
        else os.environ.get("OCULOS_CAMERA_FOV_H", "65.0")
    )
    try:
        fov = float(bruto)
    except (TypeError, ValueError):
        fov = 65.0
    return fov if 10.0 <= fov < 170.0 else 65.0


def _autoescala_habilitada(valor: bool) -> bool:
    if valor:
        return True
    env = os.environ.get("OCULOS_AUTOESCALA_RELATIVA", "").strip().lower()
    return env in ("1", "true", "sim", "yes", "on")


def _gerar_visual_profundidade(
    depth_frame: DepthFrame, largura: int = 320, altura: int = 240
) -> np.ndarray:
    """Mini-mapa colorido de profundidade (claro/quente = perto, escuro = longe)."""
    rel = np.clip(np.asarray(depth_frame.depth_rel, dtype=np.float32), 0.0, 1.0)
    perto = (1.0 - rel) * 255.0
    pequeno = cv2.resize(perto, (int(largura), int(altura)), interpolation=cv2.INTER_AREA)
    cor = cv2.applyColorMap(
        np.clip(pequeno, 0.0, 255.0).astype(np.uint8), cv2.COLORMAP_INFERNO
    )
    if depth_frame.is_metric and depth_frame.depth_m is not None:
        mediana = float(np.median(depth_frame.depth_m))
        rotulo = f"Metrico aprox. (mediana ~{mediana:.1f} m)"
    else:
        rotulo = "Relativo (sem escala metrica)"
    cv2.putText(
        cor, rotulo, (8, int(altura) - 22), cv2.FONT_HERSHEY_SIMPLEX,
        0.42, (255, 255, 255), 1, cv2.LINE_AA,
    )
    cv2.putText(
        cor, "perto=claro | longe=escuro", (8, int(altura) - 6),
        cv2.FONT_HERSHEY_SIMPLEX, 0.36, (220, 220, 220), 1, cv2.LINE_AA,
    )
    return cor


# ============================================================
# Detecção aberta (YOLOE) e VLM local sob demanda
# ============================================================
_RAIZ_PROJETO = Path(__file__).resolve().parents[2]

# Vocabulário aberto pedido ao YOLOE-26 (em inglês, como o encoder de texto
# foi treinado). A tradução para pt-BR fica em spatial.alerts.class_pt.
CLASSES_OCULOS = [
    "person", "dog", "cat", "chair", "wheelchair", "couch", "bed",
    "dining table", "desk", "door", "stairs", "ramp", "railing", "cane",
    "bottle", "cup", "bowl", "backpack", "handbag", "suitcase", "umbrella",
    "car", "bus", "truck", "motorcycle", "bicycle", "bench", "traffic light",
    "stop sign", "traffic cone", "tv", "laptop", "cell phone", "book", "box",
    "trash can", "potted plant", "toilet", "sink", "refrigerator", "clock",
]
YOLOE_PROMPT_NPZ = "yoloe_classes_oculos.npz"
YOLO_FALLBACK = "yolo11m.pt"


def _eh_modelo_yoloe(nome: str) -> bool:
    base = Path(nome).name.lower()
    return "yoloe" in base and not base.endswith("-pf.pt")


def _carregar_detector(nome: str, classes: Optional[list[str]] = None):
    """Carrega YOLOE (vocabulário aberto) ou o YOLO padrão (fallback)."""
    from ultralytics import YOLO, YOLOE

    if not _eh_modelo_yoloe(nome):
        return YOLO(nome), Path(nome).name

    caminho = str(_RAIZ_PROJETO / nome) if (_RAIZ_PROJETO / nome).is_file() else nome
    modelo = YOLOE(caminho)
    usa_padrao = not classes or list(classes) == list(CLASSES_OCULOS)
    classes_efetivas = list(CLASSES_OCULOS) if usa_padrao else list(classes)
    npz = _RAIZ_PROJETO / YOLOE_PROMPT_NPZ
    if usa_padrao and npz.is_file():
        # Carrega as embeddings de texto prontas (evita ~14 s de set_classes).
        modelo.load_prompt_embeddings(str(npz))
    else:
        modelo.set_classes(classes_efetivas)
        if usa_padrao:
            try:
                modelo.save_prompt_embeddings(str(npz))
            except Exception as exc:
                logger.warning("Não foi possível salvar embeddings do YOLOE: %s", exc)
    return modelo, Path(caminho).name


_TERMOS_VISUAIS = (
    "camera", "imagem", "foto", "vendo", "consegue ver", "pode ver", "esta vendo",
    "o que tem", "o que ha", "o que e isso", "o que sao", "tem algo", "tem algum",
    "tem uma", "tem um", "descreva", "descreve", "descricao", "ambiente", "cena",
    "ao meu redor", "minha frente", "na frente", "a minha frente", "a esquerda",
    "a direita", "atras de mim", "perto de mim", "longe", "perto", "ao lado",
    "cor", "cores", "roupa", "camisa", "camiseta", "calca", "sapato", "tenis",
    "leia", "ler", "texto", "placa", "letreiro", "rotulo", "sinal", "tela",
    "cadeira", "mesa", "porta", "janela", "parede", "chao", "piso", "degrau",
    "escada", "rampa", "obstaculo", "buraco", "lixeira", "caixa", "garrafa",
    "copo", "pessoa", "pessoas", "gente", "alguem", "quem", "sozinho",
    "sozinha", "acompanhante", "acompanhantes", "multidao", "homem",
    "mulher", "crianca", "rosto", "rostos", "aparencia", "detalhe", "detalhes",
    "visual", "visuais", "cabelo", "cabelos", "olhos", "expressao", "sorriso",
    "barba", "iluminacao", "luminosidade", "luz", "escuro", "escura", "claro",
    "clara", "vindo", "olhando", "enxergando", "enxerga", "identifica",
    "identificar", "cachorro", "gato", "carro", "onibus", "bicicleta", "moto",
    "faixa", "semaforo", "quantos", "quantas", "onde esta", "onde fica",
    "onde tem",
)
_TERMOS_VISUAIS_RE = re.compile(
    r"\b(?:"
    + "|".join(re.escape(t) for t in sorted(_TERMOS_VISUAIS, key=len, reverse=True))
    + r")\b"
)


def _normalizar_texto(texto: str) -> str:
    texto = unicodedata.normalize("NFKD", texto or "")
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    texto = re.sub(r"[^a-z0-9\s]", " ", texto.lower())
    return re.sub(r"\s+", " ", texto).strip()


# ============================================================
# Orientação até um destino pedido ("preciso chegar na porta")
# ============================================================
_DESTINO_TTL_S = 180.0

_ALIASES_DESTINO_EXTRA: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("porta", "porta", ("door",)),
    ("portao", "portão", ("door",)),
    ("saida", "saída", ("door",)),
    ("entrada", "entrada", ("door",)),
    ("banheiro", "banheiro", ("toilet",)),
    ("mesa", "mesa", ("dining table", "desk")),
    ("tv", "televisão", ("tv",)),
)


def _montar_destinos_conhecidos() -> dict[str, tuple[str, tuple[str, ...]]]:
    """Mapa (texto normalizado -> rótulo pt-BR, classes do detector)."""
    mapa: dict[str, tuple[str, tuple[str, ...]]] = {}
    for chave, rotulo, classes in _ALIASES_DESTINO_EXTRA:
        mapa[chave] = (rotulo, tuple(classes))
    for classe in CLASSES_OCULOS:
        rotulo = class_pt(classe)
        chave = _normalizar_texto(rotulo)
        if chave and chave not in mapa:
            mapa[chave] = (rotulo, (classe,))
        chave_en = _normalizar_texto(classe)
        if chave_en and chave_en not in mapa:
            mapa[chave_en] = (rotulo, (classe,))
    for chave in list(mapa):
        if not chave.endswith("s"):
            mapa.setdefault(chave + "s", mapa[chave])
    return mapa


_DESTINOS_CONHECIDOS = _montar_destinos_conhecidos()
_DESTINO_RE = re.compile(
    r"\b(?:"
    + "|".join(
        re.escape(chave)
        for chave in sorted(_DESTINOS_CONHECIDOS, key=len, reverse=True)
    )
    + r")\b"
)

_INTENCAO_DESTINO_RE = re.compile(
    r"\b(?:"
    r"chegar|chego|chegue|chegando|"
    r"ir para|ir ate|ir pra|ir na|ir no|ir ao|"
    r"vou para|vou ate|vou pra|vou na|vou no|vou ao|"
    r"vamos para|vamos ate|vamos pra|vamos na|vamos no|vamos ao|"
    r"quero ir|preciso ir|quero chegar|preciso chegar|"
    r"levar|leve|leva|guiar|guie|me guia|me leve|me leva|"
    r"me acompanhe|me acompanha|"
    r"dirigir|dirija|encaminhar|encaminhe|"
    r"caminho|para onde|onde fica|onde esta|onde e|"
    r"como chego|como vou|como faco para chegar|"
    r"cade|kade|"
    r"me ajude a andar|me ajuda a andar|me ajude a chegar|me ajuda a chegar|"
    r"preciso andar|quero andar|preciso caminhar|quero caminhar|"
    r"quero encontrar|preciso encontrar|quero achar|preciso achar|"
    r"quero passar|preciso passar|"
    r"estou indo para|to indo para|destino"
    r")\b"
)

_CONTINUACAO_DESTINO_RE = re.compile(
    r"^(?:e agora(?: o que (?:eu )?faco| o que faco)?|e depois|e ai|e entao|"
    r"continue|continua|siga|segue|proximo passo|qual o proximo passo|"
    r"para onde(?: eu)?(?: vou| ir)?(?: agora)?|qual o caminho|"
    r"me guie|me guia|me guie agora|como sigo|como continuo|"
    r"me ajude|me ajuda|"
    r"o que (?:eu )?faco agora|fala|fale|pode falar|me diz|me diga|"
    r"tem algo no caminho|tem obstaculo|tem algum obstaculo|"
    r"posso seguir|e a porta|e agora matt|e agora mate|guia)$"
)

_FIM_DESTINO_RE = re.compile(
    r"^(?:cheguei|ja cheguei|acabei|terminei|chega|pare|para|pode parar|"
    r"parar|cancelar|cancela|esquece|esquecer|esquece isso|desisti|"
    r"nao quero mais|acabou|pronto)"
    r"(?:\s+(?:aqui|isso|ja|obrigado|obrigada|por favor|de chegar|"
    r"na porta|o destino))?$"
)


def detectar_destino_pedido(
    texto: str, ativo: Optional[dict] = None
) -> Optional[dict]:
    """Detecta pedido de destino ou continuação (ex.: "chegar na porta").

    Retorna:
    - ``{"chave", "rotulo", "classes"}`` quando há destino novo ou continuação
      de um destino ativo;
    - ``{"limpar": True}`` quando a pessoa encerra o trajeto ("cheguei",
      "pare", "cancelar");
    - ``None`` quando a fala não pede orientação por destino.
    """
    norm = _normalizar_texto(texto)
    if not norm:
        return None
    if _FIM_DESTINO_RE.match(norm):
        return {"limpar": True}

    ativo_valido = (
        dict(ativo)
        if isinstance(ativo, dict)
        and ativo.get("rotulo")
        and ativo.get("classes") is not None
        else None
    )
    achado = _DESTINO_RE.search(norm)
    tem_intencao = bool(_INTENCAO_DESTINO_RE.search(norm))
    continuacao = bool(_CONTINUACAO_DESTINO_RE.match(norm))

    if achado is not None:
        if not (tem_intencao or continuacao):
            return None
        rotulo, classes = _DESTINOS_CONHECIDOS[achado.group(0)]
        return {
            "chave": achado.group(0),
            "rotulo": rotulo,
            "classes": list(classes),
        }

    if (continuacao or tem_intencao) and ativo_valido is not None:
        return ativo_valido
    return None


def descrever_destino(destino: Optional[dict], obstaculos) -> Optional[str]:
    """Frase de condução até o destino usando só o que a câmera observou.

    Quando o destino não aparece na lista estável de obstáculos, declara isso
    e orienta a procurar girando devagar, sem inventar direção. Quando aparece,
    informa zona e proximidade aproximadas, cita obstáculos na mesma direção e
    sugere um próximo passo gradual com bengala/cão-guia.
    """
    if not isinstance(destino, dict) or not destino.get("rotulo"):
        return None
    rotulo = str(destino.get("rotulo"))
    classes = {str(c) for c in (destino.get("classes") or [])}
    obstaculos = list(obstaculos or [])
    encontrados = [
        o for o in obstaculos if str(getattr(o, "class_name", "")) in classes
    ]
    if not encontrados:
        return (
            f"Destino pedido: {rotulo}. A câmera não identificou esse destino na "
            "imagem atual (pode estar fora do enquadramento ou não ter sido "
            "reconhecido). Próximo passo aproximado: oriente a girar devagar o "
            "corpo e a câmera para um lado e para o outro, com passos curtos e "
            "bengala ou cão-guia, e perguntar de novo; se a orientação de caminho "
            "indicar uma direção com mais espaço aparente, ela pode ser mencionada "
            "como pista aproximada."
        )
    alvo = min(
        encontrados,
        key=lambda o: (float(o.distance_m), -float(getattr(o, "confidence", 0.0))),
    )
    zona = str(getattr(alvo, "zone", "center"))
    zona_txt = zone_pt(zona)
    partes = [
        f"Destino pedido: {rotulo}.",
        f"Destino encontrado pela câmera: {rotulo}, {zona_txt}, "
        f"{proximidade_pt(alvo)}.",
    ]
    mesma_zona = sorted(
        (o for o in obstaculos if getattr(o, "zone", None) == zona and o is not alvo),
        key=lambda o: float(o.distance_m),
    )
    if mesma_zona:
        itens = [
            f"{class_pt(o.class_name)} ({proximidade_pt(o)})"
            for o in mesma_zona[:2]
        ]
        partes.append(
            f"Também na mesma direção ({zona_txt}): " + "; ".join(itens) + "."
        )
    if zona == "left":
        acao = "gire devagar o corpo para a esquerda e avance em passos curtos"
    elif zona == "right":
        acao = "gire devagar o corpo para a direita e avance em passos curtos"
    else:
        acao = "avance em passos curtos na direção da frente"
    partes.append(
        f"Próximo passo aproximado: {acao}, confirmando cada passo com a bengala "
        "ou cão-guia; depois peça nova orientação."
    )
    return " ".join(partes)


def _obter_destino_ativo(agora: Optional[float] = None) -> Optional[dict]:
    """Retorna o destino pedido se ainda estiver dentro do tempo de validade."""
    destino = estado.destino_ativo
    if not isinstance(destino, dict) or not destino.get("rotulo"):
        return None
    ts = float(getattr(estado, "destino_ativo_ts", 0.0) or 0.0)
    if ((time.time() if agora is None else agora) - ts) > _DESTINO_TTL_S:
        return None
    return destino


_REGRA_CONDUCAO_DESTINO = (
    "Condução a destino: quando o usuário pedir para chegar, ir ou ser guiado "
    "até um destino, responda em até 2 frases curtas (até 30 palavras) usando "
    "somente a 'Orientação para o destino' e a 'Orientação aproximada de "
    "caminho'. Se o "
    "destino foi encontrado, diga onde está (zona e proximidade) e dê o próximo "
    "passo prático e gradual indicado, citando obstáculos na mesma direção. Se "
    "não foi encontrado, diga que não o identificou na imagem atual, não invente "
    "sua localização e oriente a girar devagar o corpo e a câmera para os lados "
    "e perguntar de novo, mencionando a direção com mais espaço aparente apenas "
    "como pista aproximada. Sempre deixe claro que é aproximado e use bengala ou "
    "cão-guia; nunca diga que o caminho está livre, é seguro, que pode seguir ou "
    "atravessar."
)

# ============================================================
# Orientação de caminho proativa e formato das respostas
# ============================================================
_ORIENTACAO_ATIVA_TTL_S = 120.0
_PROATIVIDADE_COOLDOWN_S = 10.0
_PROATIVIDADE_ESPERA_USUARIO_S = 2.0
_PROATIVIDADE_ESPERA_MIC_S = 1.2
_PROATIVIDADE_CAMERA_FRESCA_S = 5.0
_PROATIVIDADE_ESTABILIDADE_S = 1.5
_PROATIVIDADE_POLL_S = 0.5
_ZONAS_ORIENTACAO = ("left", "center", "right")

_PEDIDO_ORIENTACAO_CAMINHO_RE = re.compile(
    r"\b(?:para onde|qual (?:e )?o caminho|me guie|me guia|me oriente|"
    r"me orienta|como sigo|como continuo|tem algo no caminho|"
    r"tem algum obstaculo|tem obstaculo|o que tem no caminho|"
    r"o que tem (?:aqui )?(?:na |a )?(?:minha |nossa )?frente|posso seguir|"
    r"qual (?:e )?a direcao|me mostre o caminho|caminho|passagem)\b"
)

_CONTINUACAO_CAMINHO_RE = re.compile(
    r"^(?:e agora(?: o que (?:eu )?faco)?|e depois|e ai|e entao|"
    r"continue|continua|siga|segue|proximo passo|qual o proximo passo|"
    r"me guie|me guia|me ajude|me ajuda|o que (?:eu )?faco agora|"
    r"pode falar|fala|fale)$"
)

_TERMOS_DESCRICAO_DETALHADA_RE = re.compile(
    r"\b(?:descreva|descreve|descrever|descricao|detalhe|detalhes|"
    r"detalhado|detalhada|detalhar|detalha|liste|listar|relacione|"
    r"enumere|o que (?:voce|vc) (?:esta|ta) vendo|o que tem no ambiente|"
    r"o que tem ao redor|o que ha no ambiente|visao geral)\b"
)


def _orientacao_ativa(agora: Optional[float] = None) -> bool:
    """True com destino ativo ou pedido recente de orientação de caminho."""
    agora = time.time() if agora is None else float(agora)
    if _obter_destino_ativo(agora) is not None:
        return True
    ts = float(getattr(estado, "orientacao_ativa_ts", 0.0) or 0.0)
    return ts > 0.0 and (agora - ts) <= _ORIENTACAO_ATIVA_TTL_S


def _resetar_proatividade() -> None:
    """Esquece a última orientação falada e qualquer candidata pendente."""
    estado.ultima_orientacao_proativa = ""
    estado.proatividade_candidata = ""
    estado.proatividade_candidata_desde = 0.0


def _limpar_orientacao_ativa() -> None:
    estado.orientacao_ativa_ts = 0.0
    _resetar_proatividade()


def _eh_pedido_orientacao_caminho(
    texto: str, agora: Optional[float] = None
) -> bool:
    """Detecta pedido de orientação de caminho sem destino específico."""
    norm = _normalizar_texto(texto)
    if not norm or _FIM_DESTINO_RE.match(norm):
        return False
    if _PEDIDO_ORIENTACAO_CAMINHO_RE.search(norm):
        return True
    return bool(
        _CONTINUACAO_CAMINHO_RE.match(norm) and _orientacao_ativa(agora)
    )


def _pedido_descricao_detalhada(texto: str) -> bool:
    """True quando o usuário pede descrição/detalhes explicitamente."""
    norm = _normalizar_texto(texto)
    return bool(norm and _TERMOS_DESCRICAO_DETALHADA_RE.search(norm))


def _distancia_ordenacao(o) -> float:
    try:
        return float(getattr(o, "distance_m", 99.0))
    except (TypeError, ValueError):
        return 99.0


def _bucket_proximidade_orientacao(o) -> str:
    """Faixa grosseira de proximidade para detectar mudança material."""
    if getattr(o, "distance_is_metric", False):
        d = _distancia_ordenacao(o)
        if d <= 1.0:
            return "ate1m"
        if d <= 2.0:
            return "1a2m"
        if d <= 3.5:
            return "2a3_5m"
        return "acima3_5m"
    try:
        rel = float(getattr(o, "rel_proximity", 0.0))
    except (TypeError, ValueError):
        rel = 0.0
    if rel >= 0.75:
        return "rel_muito_perto"
    if rel >= 0.45:
        return "rel_perto"
    if rel >= 0.20:
        return "rel_medio"
    return "rel_fundo"


def _assinatura_orientacao_atual(agora: Optional[float] = None) -> str:
    """Resumo estável da orientação atual para detectar mudança material.

    Inclui a direção com mais espaço aparente, o estado do destino ativo e o
    objeto mais próximo por zona, em faixas de proximidade — não usa a frase
    inteira (que contém distâncias métricas variáveis) para evitar repetição.
    """
    agora = time.time() if agora is None else float(agora)
    if not estado.camera_ativa:
        return ""
    orient = str(estado.orientacao_caminho or "").strip()
    guia_destino = str(estado.guia_destino or "").strip()
    destino = _obter_destino_ativo(agora)
    if not orient and not guia_destino and destino is None:
        return ""

    partes: list[str] = []
    match_direcao = re.search(
        r"mais espaço aparente (à esquerda|à frente|à direita)", orient
    )
    if match_direcao:
        partes.append("direcao=" + match_direcao.group(1))
    elif "não identifica uma direção" in orient:
        partes.append("direcao=indefinida")
    elif orient:
        partes.append("direcao=presente")
    else:
        partes.append("direcao=sem_orientacao")

    obstaculos = list(estado.ultimos_obstaculos or [])
    if destino is not None:
        rotulo = str(destino.get("rotulo") or "destino")
        classes = {str(c) for c in (destino.get("classes") or [])}
        encontrados = [
            o for o in obstaculos
            if str(getattr(o, "class_name", "")) in classes
        ]
        if encontrados:
            alvo = min(
                encontrados,
                key=lambda o: (
                    _distancia_ordenacao(o),
                    -float(getattr(o, "confidence", 0.0) or 0.0),
                ),
            )
            partes.append(
                f"destino={rotulo}:{getattr(alvo, 'zone', '?')}:"
                f"{_bucket_proximidade_orientacao(alvo)}"
            )
        else:
            partes.append(f"destino={rotulo}:ausente")

    por_zona: dict[str, tuple] = {}
    for o in obstaculos:
        zona = str(getattr(o, "zone", ""))
        if zona not in _ZONAS_ORIENTACAO:
            continue
        chave = (
            _distancia_ordenacao(o),
            str(getattr(o, "class_name", "")),
            _bucket_proximidade_orientacao(o),
        )
        if zona not in por_zona or chave < por_zona[zona]:
            por_zona[zona] = chave
    for zona in _ZONAS_ORIENTACAO:
        if zona in por_zona:
            _, classe, bucket = por_zona[zona]
            partes.append(f"{zona}={classe}:{bucket}")
        else:
            partes.append(f"{zona}=vazio")
    return "|".join(partes)


def _montar_instrucao_proativa(agora: Optional[float] = None) -> Optional[str]:
    """Mensagem curta que pede ao guia uma atualização proativa de caminho."""
    agora = time.time() if agora is None else float(agora)
    orient = str(estado.orientacao_caminho or "").strip()
    destino = _obter_destino_ativo(agora)
    if not orient and destino is None:
        return None
    if destino is not None:
        rotulo = str(destino.get("rotulo") or "destino")
        return (
            f"Atualização automática de caminho para o destino {rotulo}. "
            "Responda agora em uma única frase curta, em português do Brasil, "
            "com no máximo 18 palavras, usando somente o contexto atual: diga "
            f"se a câmera encontrou {rotulo} e, se encontrou, informe a zona e "
            "a proximidade aproximadas e o próximo passo gradual com bengala "
            "ou cão-guia; se não encontrou, diga que não identificou agora e "
            "sugira girar devagar o corpo e a câmera, sem inventar direção. "
            "Não faça perguntas, não se reapresente, não descreva outros "
            "detalhes e nunca diga que o caminho está livre, é seguro ou que "
            "pode seguir ou atravessar."
        )
    return (
        "Atualização automática de orientação de caminho. Responda agora em "
        "uma única frase curta, em português do Brasil, com no máximo 18 "
        "palavras, usando somente o contexto atual: diga qual direção a câmera "
        "indica como tendo mais espaço aparente (ou que não identifica uma "
        "direção) e, se houver, cite o obstáculo mais próximo na direção da "
        "frente; deixe claro que é aproximado e use bengala ou cão-guia. Não "
        "faça perguntas, não se reapresente, não descreva o ambiente em "
        "detalhes e nunca diga que o caminho está livre, é seguro ou que pode "
        "seguir ou atravessar."
    )


def _pode_falar_proativamente(agora: float) -> bool:
    """Verifica todas as condições para uma atualização proativa de caminho."""
    if getattr(estado, "proatividade_em_andamento", False):
        return False
    if int(getattr(estado, "mic_em_transcricao", 0) or 0) > 0:
        return False
    if not estado.camera_ativa:
        return False
    if not estado.nemotron_conectado or not _agente_vivo(estado.agente):
        return False
    if not _orientacao_ativa(agora):
        return False
    if not (
        estado.orientacao_caminho
        or estado.guia_destino
        or _obter_destino_ativo(agora) is not None
    ):
        return False
    frame_ts = float(getattr(estado, "camera_frame_ts", 0.0) or 0.0)
    if frame_ts <= 0.0 or (agora - frame_ts) > _PROATIVIDADE_CAMERA_FRESCA_S:
        return False
    if estado.voz_falando:
        return False
    if (agora - float(getattr(estado, "ultima_fala_usuario_ts", 0.0) or 0.0)) < _PROATIVIDADE_ESPERA_USUARIO_S:
        return False
    if (agora - float(getattr(estado, "ultimo_audio_mic_ts", 0.0) or 0.0)) < _PROATIVIDADE_ESPERA_MIC_S:
        return False
    if (agora - float(getattr(estado, "ultima_fala_guia_ts", 0.0) or 0.0)) < _PROATIVIDADE_COOLDOWN_S:
        return False
    return True


def _candidato_proativo_estavel(assinatura: str, agora: float) -> bool:
    """Aceita a mudança só depois que ela persiste por alguns ciclos.

    Atualiza a candidata mesmo enquanto a fala está bloqueada (cooldown, voz
    ativa, microfone), para que uma mudança real já esteja confirmada quando
    o bloqueio terminar. Uma oscilação passageira do detector é descartada.
    """
    if not assinatura:
        estado.proatividade_candidata = ""
        estado.proatividade_candidata_desde = 0.0
        return False
    if assinatura == (estado.ultima_orientacao_proativa or ""):
        estado.proatividade_candidata = ""
        estado.proatividade_candidata_desde = 0.0
        return False
    if assinatura != (estado.proatividade_candidata or ""):
        estado.proatividade_candidata = assinatura
        estado.proatividade_candidata_desde = agora
        return False
    desde = float(getattr(estado, "proatividade_candidata_desde", 0.0) or 0.0)
    return (agora - desde) >= _PROATIVIDADE_ESTABILIDADE_S


def _tentar_atualizacao_proativa(agora: Optional[float] = None) -> bool:
    """Fala uma atualização curta quando o caminho muda de forma material.

    Serializa com /falar por ``estado.fala_lock`` e nunca interrompe o usuário.
    Retorna True somente quando uma fala proativa foi enviada com sucesso.
    """
    agora = time.time() if agora is None else float(agora)
    if not estado.camera_ativa or not _orientacao_ativa(agora):
        estado.proatividade_candidata = ""
        estado.proatividade_candidata_desde = 0.0
        return False
    assinatura = _assinatura_orientacao_atual(agora)
    if not _candidato_proativo_estavel(assinatura, agora):
        return False
    if not _pode_falar_proativamente(agora):
        return False
    if not estado.fala_lock.acquire(blocking=False):
        return False
    try:
        if not _pode_falar_proativamente(agora):
            return False
        assinatura = _assinatura_orientacao_atual(agora)
        if not _candidato_proativo_estavel(assinatura, agora):
            return False
        instrucao = _montar_instrucao_proativa(agora)
        if not instrucao:
            return False
        agente = estado.agente
        if agente is None:
            return False
        estado.proatividade_em_andamento = True
        ok = False
        try:
            ok = bool(
                agente.falar(
                    _montar_texto_com_contexto(
                        instrucao, formato_proativo=True
                    )
                )
            )
        except Exception as exc:
            log(f"Falha na atualização proativa de caminho: {exc}", "erro")
        finally:
            estado.proatividade_em_andamento = False
            estado.ultima_fala_guia_ts = time.time()
        if ok:
            estado.ultima_orientacao_proativa = assinatura
            estado.proatividade_candidata = ""
            estado.proatividade_candidata_desde = 0.0
            log("Atualização proativa de caminho enviada ao guia", "voz")
            return True
        log("Nemotron não falou na atualização proativa de caminho", "voz")
        return False
    finally:
        estado.fala_lock.release()


_proatividade_thread: Optional[threading.Thread] = None


def _loop_proatividade() -> None:
    """Thread de fundo: acompanha o caminho e fala só quando há mudança."""
    while True:
        time.sleep(_PROATIVIDADE_POLL_S)
        try:
            _tentar_atualizacao_proativa()
        except Exception as exc:
            logger.warning("Erro no loop de proatividade do guia: %s", exc)


def _iniciar_thread_proatividade() -> None:
    global _proatividade_thread
    if _proatividade_thread is not None and _proatividade_thread.is_alive():
        return
    _proatividade_thread = threading.Thread(
        target=_loop_proatividade, daemon=True, name="proatividade-guia"
    )
    _proatividade_thread.start()


def _pergunta_visual(texto: str) -> bool:
    """Heurística: a pergunta pede informação que só a imagem responde?"""
    return bool(_TERMOS_VISUAIS_RE.search(_normalizar_texto(texto)))


_TERMOS_LEITURA_RE = re.compile(
    r"\b(?:leia|ler|leitura|escrito|escrita|texto|textos|placa|placas|"
    r"letreiro|letreiros|rotulo|rotulos|sinal|sinais)\b"
)


def _pedido_leitura(texto: str) -> bool:
    """Heurística: o usuário pediu para ler o que está escrito?"""
    return bool(_TERMOS_LEITURA_RE.search(_normalizar_texto(texto)))


def _consultar_vlm(
    pergunta: str, qualidade=None
) -> Optional[str]:
    """Envia o quadro atual ao VLM local; retorna None se não houver imagem/VLM.

    Antes de gastar a inferência, mede a qualidade do quadro. Se estiver
    desfocado/escuro/estourado, não pede descrição: o guia recebe a instrução
    de não afirmar detalhes finos em vez de receber uma descrição inventada.
    """
    if not estado.camera_ativa or estado.frame_limpo is None:
        return None
    if (time.time() - estado.frame_limpo_ts) > 5.0:
        return None
    frame = estado.frame_limpo
    if qualidade is None:
        qualidade = avaliar_qualidade(frame)
    estado.qualidade_status = qualidade
    if not qualidade.ok:
        log(
            "VLM ignorado: qualidade insuficiente "
            f"({qualidade.motivo}): {qualidade.mensagem_pt}",
            "vlm",
        )
        return None
    h, w = frame.shape[:2]
    if max(h, w) > 448:
        escala = 448.0 / max(h, w)
        frame = cv2.resize(
            frame, (int(w * escala), int(h * escala)), interpolation=cv2.INTER_AREA
        )
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not ok:
        return None
    t0 = time.perf_counter()
    descricao = estado.vlm.descrever(buf.tobytes(), pergunta)
    dt = time.perf_counter() - t0
    if descricao:
        log(f"VLM {estado.vlm.model} ({dt:.1f}s): {descricao[:140]}", "vlm")
    else:
        log(
            f"VLM indisponível ou sem resposta ({dt:.1f}s); usando apenas o detector.",
            "vlm",
        )
    return descricao


_REGRA_CONTEXTO_ATUAL = (
    "Use somente as informações deste contexto atual e, se houver, do bloco "
    "VLM do pedido atual. Ignore objetos, cores, roupas, textos ou detalhes "
    "visuais citados em respostas anteriores que não apareçam aqui."
)

_REGRA_FORA_DO_EIXO = (
    "Este pedido não é sobre a câmera, o ambiente, orientação de caminho nem "
    "leitura de texto. Responda curto e direto apenas ao pedido do usuário, "
    "em português do Brasil. Não mencione câmera, objetos, pessoas, roupas, "
    "cores, caminho ou qualquer informação do histórico da conversa; não "
    "repita nem parafraseie a frase do usuário antes de responder. Ignore "
    "respostas anteriores sobre a câmera."
)

# Âncoras fortes de cena: se aparecerem, o pedido é tratado como visual/mesmo
# que alguma expressão de conversa geral também combine (ex.: "me conta uma
# piada sobre a cadeira" continua sendo tratado dentro do eixo da câmera).
_ANCORAS_CENA_RE = re.compile(
    r"\b(?:camera|imagem|foto|vendo|esta vendo|consegue ver|pode ver|"
    r"minha frente|na frente|a minha frente|ao meu redor|a minha esquerda|"
    r"a minha direita|a esquerda|a direita|atras de mim|perto de mim|aqui|"
    r"ambiente|cena|descreva|descreve|descricao|detalhe|detalhes|detalhado|"
    r"detalhada|leia|ler|escrito|escrita|placa|placas|letreiro|rotulo|"
    r"caminho|para onde|me guie|me guia|me leve|me leva|obstaculo|"
    r"obstaculos|degrau|degraus|buraco|buracos|pessoa|pessoas|alguem|"
    r"sozinho|sozinha|cadeira|cadeiras|mesa|mesas|porta|portas|janela|"
    r"janelas|parede|paredes|chao|piso|escada|escadas|rampa|rampas|"
    r"lixeira|caixa|garrafa|copo|cor|cores|roupa|roupas|camisa|camisas|"
    r"camiseta|camisetas|calca|sapato|tenis|cabelo|cabelos|rosto|rostos|"
    r"expressao|iluminacao|luz|escuro|escura|claro|clara|carro|carros|"
    r"onibus|bicicleta|bicicletas|moto|faixa|semaforo|quantas pessoas|"
    r"quantos objetos|o que tem|o que ha)\b"
)
# Pedidos claramente de conhecimento geral/conversa, fora do eixo da câmera.
# Só valem quando não há âncora forte de cena (ver acima).
_TERMOS_CONVERSA_GERAL_RE = re.compile(
    r"\b(?:"
    r"piada|piadas|"
    r"que horas|que dia (?:e )?hoje|que data (?:e )?hoje|"
    r"qual (?:e )?a capital|"
    r"quem (?:descobriu|inventou|criou|escreveu|pintou|fundou)|"
    r"quanto (?:e|vale|fica|sao|custa|da)|"
    r"calcule|calcula|resultado de|raiz quadrada|tabuada|"
    r"quantos anos (?:voce|vc) tem|"
    r"quantos (?:planetas|continentes|ossos|dias|meses|minutos|segundos)|"
    r"traduz(?:a|ir)?|traducao|o que significa|qual (?:e )?o significado|"
    r"qual (?:e )?o seu nome|quem (?:e )?voce|"
    r"o que (?:voce|vc) (?:e|faz|pode fazer|sabe fazer)|"
    r"(?:conte|conta|fale|fala|diga|diz) (?:uma |um )?"
    r"(?:historia|curiosidade|fato)"
    r")\b"
)


def _pedido_fora_do_eixo(
    texto: str, agora: Optional[float] = None
) -> bool:
    """True quando o pedido não depende da câmera nem do trajeto.

    Usado para montar um contexto mínimo e impedir que o LLM puxe objetos,
    pessoas ou detalhes do contexto da câmera/histórico em pedidos de
    conhecimento geral, piadas, hora, cálculo ou bate-papo.
    """
    norm = _normalizar_texto(texto)
    if not norm:
        return False
    if _ANCORAS_CENA_RE.search(norm):
        return False
    if _TERMOS_CONVERSA_GERAL_RE.search(norm):
        return True
    if (
        _pergunta_visual(texto)
        or _pedido_leitura(texto)
        or _pedido_descricao_detalhada(texto)
    ):
        return False
    if _eh_pedido_orientacao_caminho(texto, agora):
        return False
    try:
        destino = detectar_destino_pedido(texto, _obter_destino_ativo(agora))
    except Exception:
        destino = None
    if isinstance(destino, dict) and destino.get("rotulo"):
        return False
    if _orientacao_ativa(agora) and (
        _CONTINUACAO_DESTINO_RE.match(norm)
        or _CONTINUACAO_CAMINHO_RE.match(norm)
    ):
        return False
    if _INTENCAO_DESTINO_RE.search(norm):
        return False
    return True


def _montar_texto_com_contexto(
    pergunta: str,
    descricao_vlm: Optional[str] = None,
    *,
    texto_ocr: Optional[str] = None,
    qualidade=None,
    formato_proativo: bool = False,
    formato_resposta: bool = True,
) -> str:
    """Anexa ao pedido do usuário o contexto atual da câmera dos óculos.

    É esse texto que o Nemotron (LLM) recebe. O bloco de contexto fica apenas
    entre o back-end e o LLM; o navegador mostra somente a fala do usuário e a
    resposta do guia. Campos negativos explícitos ("não observados") e a regra
    anti-histórico impedem que cores, roupas e objetos de respostas anteriores
    sejam reaproveitados como se fossem da cena atual.
    """
    agora = time.time()
    if not formato_proativo and _pedido_fora_do_eixo(pergunta, agora):
        linhas = [
            "Contexto atual da câmera dos óculos: NÃO usar neste pedido.",
            f"- Regra: {_REGRA_FORA_DO_EIXO}",
        ]
        if formato_resposta:
            linhas.append(
                "- Formato: responda curto, em até 2 frases curtas (até 25 "
                "palavras); não descreva a câmera nem o ambiente."
            )
        return "\n".join(linhas) + f"\n\nPedido do usuário: {pergunta}"
    linhas = ["Contexto atual da câmera dos óculos:"]
    if not estado.camera_ativa or estado.descricao_camera is None:
        linhas.append(
            "- Status: câmera desativada no momento; nada observado."
        )
    elif (agora - estado.camera_frame_ts) > 5.0:
        linhas.append(
            "- Status: câmera ativa, mas sem imagens novas nos últimos "
            "segundos; nada observado neste instante."
        )
    else:
        linhas.append("- Status: câmera ativa.")
        linhas.append(f"- {estado.descricao_camera}")
        linhas.append(
            "- Informações do ambiente disponíveis pela câmera: presença e "
            "quantidade aproximada de pessoas, outros objetos detectados por "
            "direção e proximidade aproximadas, qualidade/luminosidade da "
            "imagem, profundidade, geometria 3D aproximada, movimento/"
            "aproximação e orientação de caminho; não há sensores de "
            "temperatura, som, cheiro ou gás."
        )
        linhas.extend(
            f"- {linha}" for linha in _resumo_profundidade_movimento_contexto()
        )
        if estado.orientacao_caminho:
            linhas.append(
                "- Orientação aproximada de caminho pela câmera: "
                f"{estado.orientacao_caminho}"
            )
        destino = _obter_destino_ativo(agora)
        if destino is not None:
            guia_destino = estado.guia_destino or descrever_destino(
                destino, getattr(estado, "ultimos_obstaculos", []) or []
            )
            linhas.append(f"- Pedido de destino ativo: {destino['rotulo']}.")
            if guia_destino:
                linhas.append(f"- Orientação para o destino: {guia_destino}")
            linhas.append(f"- Regra: {_REGRA_CONDUCAO_DESTINO}")
    if descricao_vlm:
        linhas.append(
            "- Cores, roupas, textos, expressões e aparência: use somente o "
            "bloco \"Descrição visual detalhada da câmera (VLM)\" abaixo, "
            "que descreve a imagem atual."
        )
    elif texto_ocr:
        linhas.append(
            "- Cores, roupas, expressões e aparência: não observados neste "
            "pedido (sem bloco VLM). Textos: use somente o OCR determinístico "
            "abaixo."
        )
    else:
        linhas.append(
            "- Cores, roupas, textos, expressões e aparência: não observados "
            "neste pedido (sem bloco VLM). Não invente nem reaproveite esses "
            "detalhes de respostas anteriores."
        )
    if qualidade is not None:
        linhas.append(f"- {descrever_qualidade_pt(qualidade)}")
    if texto_ocr is not None:
        if texto_ocr.strip():
            linhas.append(
                "- Texto lido pela câmera (OCR determinístico): " + texto_ocr
            )
            linhas.append(
                "- Regra: use exatamente o texto do OCR; não invente outras "
                "palavras, números ou placas."
            )
        else:
            linhas.append(
                "- Texto lido pela câmera (OCR): nenhum texto legível encontrado."
            )
    linhas.append(f"- Regra: {_REGRA_CONTEXTO_ATUAL}")
    if formato_proativo:
        linhas.append(
            "- Formato desta atualização proativa (prevalece sobre o formato "
            "padrão): responda em uma única frase curta (até 18 palavras), sem "
            "perguntas, sem se reapresentar e sem descrição detalhada do "
            "ambiente; use somente o contexto atual."
        )
    elif formato_resposta and _pedido_descricao_detalhada(pergunta):
        linhas.append(
            "- Formato: o usuário pediu descrição ou detalhes; pode responder "
            "em até 3 frases curtas (até 50 palavras), listando pessoas e "
            "objetos do contexto atual, sem inventar."
        )
    elif formato_resposta:
        linhas.append(
            "- Formato: responda curto, em até 2 frases curtas (até 25 "
            "palavras); só descreva o ambiente em detalhes, liste objetos/"
            "pessoas ou amplie detalhes visuais se o usuário pedir descrição "
            "ou detalhes explicitamente."
        )
    texto = "\n".join(linhas) + f"\n\nPedido do usuário: {pergunta}"
    if descricao_vlm:
        texto += (
            "\n\nDescrição visual detalhada da câmera (VLM): "
            f"{descricao_vlm}"
        )
    return texto

# ============================================================
# Modelos de requisição
# ============================================================
class ComandoFalar(BaseModel):
    texto: str
    voice_id: Optional[str] = None

class RotacaoCamera(BaseModel):
    # Graus no sentido horário: 0, 90, 180 ou 270.
    rotacao: int | str = 0

class ApresentacaoReq(BaseModel):
    voice_id: Optional[str] = None

class ConfigCamera(BaseModel):
    # Índice de webcam (0, 1...) ou URL de celular (http(s)://, rtsp://, rtmp://).
    camera: int | str = 0
    # Graus no sentido horário: 0, 90, 180 ou 270 (corrige celular em pé/deitado).
    camera_rotacao: int | str = 0
    yolo_model: str = "yoloe-26s-seg.pt"
    depth_model: Optional[str] = None
    midas_model: Optional[str] = None  # compatibilidade com clientes antigos
    depth_device: Optional[str] = None
    depth_every: Optional[int] = None  # 1 = todo frame; padrão 2; env OCULOS_DEPTH_EVERY
    camera_fov_h: Optional[float] = None  # graus; env OCULOS_CAMERA_FOV_H
    autoescala_relativa: bool = False  # opcional p/ modelos relativos (scale.py)
    conf: float = 0.30
    imgsz: int = 640
    classes: Optional[list[str]] = None

_CAMERA_INDICE_MAX = 16
_CAMERA_ESQUEMAS_URL = ("http://", "https://", "rtsp://", "rtmp://")


def normalizar_fonte_camera(valor: int | str | None) -> int | str:
    """Valida índice de webcam ou URL de stream de celular (IP Webcam/RTSP)."""
    if valor is None:
        return 0
    if isinstance(valor, bool):
        raise ValueError("Fonte de câmera inválida.")
    if isinstance(valor, int):
        if 0 <= valor <= _CAMERA_INDICE_MAX:
            return valor
        raise ValueError(
            f"Índice de câmera fora da faixa (0 a {_CAMERA_INDICE_MAX})."
        )
    texto = str(valor).strip()
    if not texto:
        return 0
    if texto.isascii() and texto.isdigit():
        indice = int(texto)
        if 0 <= indice <= _CAMERA_INDICE_MAX:
            return indice
        raise ValueError(
            f"Índice de câmera fora da faixa (0 a {_CAMERA_INDICE_MAX})."
        )
    if texto.lower().startswith(_CAMERA_ESQUEMAS_URL):
        return texto
    raise ValueError(
        "Fonte de câmera inválida. Use um índice (ex.: 0, 1) ou uma URL "
        "http(s)://, rtsp:// ou rtmp:// (ex.: http://192.168.0.10:8080/video)."
    )


_CAMERA_ROTACOES_VALIDAS = (0, 90, 180, 270)


def normalizar_rotacao_camera(valor: int | str | None) -> int:
    """Valida rotação da câmera em graus no sentido horário (0/90/180/270)."""
    if valor is None:
        return 0
    if isinstance(valor, bool):
        raise ValueError(
            "Rotação de câmera inválida. Use 0, 90, 180 ou 270 graus."
        )
    try:
        rotacao = int(str(valor).strip())
    except (TypeError, ValueError):
        raise ValueError(
            "Rotação de câmera inválida. Use 0, 90, 180 ou 270 graus."
        ) from None
    if rotacao not in _CAMERA_ROTACOES_VALIDAS:
        raise ValueError(
            "Rotação de câmera inválida. Use 0, 90, 180 ou 270 graus."
        )
    return rotacao


def aplicar_rotacao_camera(frame, rotacao: int):
    """Gira o frame antes de detecção, profundidade, OCR e VLM."""
    if rotacao == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if rotacao == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if rotacao == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


def _abrir_captura_camera(fonte: int | str):
    """Abre webcam local (DirectShow) ou stream de celular (URL via FFmpeg)."""
    if isinstance(fonte, int):
        cap = cv2.VideoCapture(fonte, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
        cap.release()
        cap = cv2.VideoCapture(fonte)
        return cap if cap.isOpened() else None
    for backend in (getattr(cv2, "CAP_FFMPEG", 1900), cv2.CAP_ANY):
        try:
            cap = cv2.VideoCapture(fonte, backend)
        except Exception:
            continue
        if cap.isOpened():
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
            return cap
        cap.release()
    return None

def _compor_preview(
    frame,
    anotacoes=None,
    fps: float = 0.0,
    resumo: str = "",
    alerta: Optional[str] = None,
):
    """Desenha caixas/legendas e FPS sobre uma cópia do quadro bruto."""
    if frame is None:
        return None
    saida = frame.copy()
    h, w = saida.shape[:2]
    for item in anotacoes or []:
        try:
            x1, y1, x2, y2, rotulo = item
            x1 = max(0, min(w - 1, int(x1)))
            y1 = max(0, min(h - 1, int(y1)))
            x2 = max(0, min(w - 1, int(x2)))
            y2 = max(0, min(h - 1, int(y2)))
        except (TypeError, ValueError):
            continue
        if x2 <= x1 or y2 <= y1:
            continue
        cv2.rectangle(saida, (x1, y1), (x2, y2), (0, 220, 0), 1, cv2.LINE_AA)
        ty = y1 - 6 if y1 > 16 else min(h - 4, y1 + 16)
        cv2.putText(
            saida, str(rotulo)[:28], (x1, ty), cv2.FONT_HERSHEY_SIMPLEX,
            0.42, (0, 220, 0), 1, cv2.LINE_AA,
        )
    resumo = str(resumo or "").strip()
    texto = f"FPS {float(fps or 0.0):.1f}" + (f" | {resumo}" if resumo else "")
    cv2.putText(
        saida, texto[:64], (10, 26), cv2.FONT_HERSHEY_SIMPLEX,
        0.55, (0, 255, 0), 2, cv2.LINE_AA,
    )
    if alerta:
        cv2.putText(
            saida, str(alerta)[:72], (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX,
            0.5, (0, 0, 255), 2, cv2.LINE_AA,
        )
    return saida


def _loop_leitura_camera(cap, fonte_camera) -> None:
    """Lê a câmera continuamente e publica o quadro bruto mais recente.

    Fica separado da inferência para o vídeo acompanhar a taxa da câmera
    (ex.: 30 FPS) mesmo quando YOLOE + profundidade processam um pouco mais
    devagar; a IA sempre consome o quadro mais fresco, sem fila atrasada.

    Se o stream parar de entregar quadros (ex.: DroidCam/MSMF após bloquear o
    celular), tenta reabrir a fonte automaticamente em vez de ficar preso em
    leituras falhas repetidas.
    """
    contagem = 0
    inicio = time.perf_counter()
    ultimo_sucesso = time.monotonic()
    proxima_tentativa = 0.0
    ultimo_log_reabertura = 0.0
    try:
        while not estado._stop_event.is_set():
            agora_mono = time.monotonic()
            if agora_mono - ultimo_sucesso > 0.8:
                # Sem quadros novos: zera o FPS exibido e tenta reabrir a fonte
                # em intervalos de 2 s, sem imprimir avisos em excesso.
                with estado.preview_lock:
                    estado.camera_fps = 0.0
                if agora_mono >= proxima_tentativa:
                    proxima_tentativa = agora_mono + 2.0
                    if agora_mono - ultimo_log_reabertura >= 8.0:
                        log(
                            "Stream da câmera parou; tentando reabrir a fonte...",
                            "cam",
                        )
                        ultimo_log_reabertura = agora_mono
                    try:
                        cap.release()
                    except Exception:
                        pass
                    novo = _abrir_captura_camera(fonte_camera)
                    if novo is not None and novo.isOpened():
                        cap = novo
                        inicio = time.perf_counter()
                        contagem = 0
                        ultimo_sucesso = time.monotonic()
                        log("Câmera reaberta após queda do stream", "cam")
                    else:
                        if novo is not None:
                            try:
                                novo.release()
                            except Exception:
                                pass
                        time.sleep(0.2)
                else:
                    time.sleep(0.05)
                continue
            ret, frame = cap.read()
            if not ret or frame is None:
                time.sleep(0.02)
                continue
            ultimo_sucesso = time.monotonic()
            rotacao = estado.camera_rotacao
            if rotacao:
                frame = aplicar_rotacao_camera(frame, rotacao)
            agora = time.time()
            contagem += 1
            if contagem == 1 or contagem % 15 == 0:
                decorrido = time.perf_counter() - inicio
                if decorrido > 0.05:
                    estado.camera_fps = contagem / decorrido
            with estado.preview_lock:
                estado.frame_camera = frame
                estado.frame_camera_seq += 1
                estado.frame_camera_ts = agora
            # Quadro limpo (sem anotações) para OCR/VLM sob demanda.
            estado.frame_limpo = frame
            estado.frame_limpo_ts = agora
            estado._novo_frame_event.set()
    finally:
        try:
            cap.release()
        except Exception:
            pass

# ============================================================
# Pipeline de captura (roda em thread separada)
# ============================================================
def _loop_captura(config: ConfigCamera) -> None:
    """Thread de IA: YOLOE + profundidade + pipeline espacial sobre o quadro mais fresco."""
    threads_inferencia = _configurar_threads_inferencia()
    import torch

    try:
        torch.set_num_threads(threads_inferencia)
    except Exception:
        pass
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass
    try:
        cv2.setNumThreads(max(1, min(threads_inferencia, 4)))
    except Exception:
        pass

    modelo_depth = resolver_nome_modelo(config.depth_model, config.midas_model)
    depth_device = config.depth_device or os.environ.get("OCULOS_DEPTH_DEVICE", "auto")

    try:
        fonte_camera = normalizar_fonte_camera(config.camera)
    except ValueError as exc:
        log(f"Fonte de câmera inválida: {exc}", "erro")
        estado.camera_ativa = False
        estado.camera_fonte = None
        return

    try:
        require_camera_permission(
            "Centro de Comando — Óculos Assistivos",
            (
                f"Câmera: {fonte_camera} | YOLO: {config.yolo_model} | "
                f"Profundidade: {modelo_depth} | Nemotron: {estado.nemotron_conectado}"
            ),
        )
    except Exception as exc:
        log(f"Permissão de câmera não concedida: {exc}", "erro")
        estado.camera_ativa = False
        estado.camera_fonte = None
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Confiança mínima do detector: limita falsos positivos do vocabulário
    # aberto do YOLOE. Valores fora da faixa são limitados por segurança.
    try:
        conf_deteccao = float(config.conf)
    except (TypeError, ValueError):
        conf_deteccao = 0.30
    conf_deteccao = min(max(conf_deteccao, 0.05), 0.95)
    log(f"Dispositivo: {device} | confiança mínima do detector: {conf_deteccao:.2f}")
    log(f"Carregando detector ({config.yolo_model})...")
    try:
        yolo, nome_detector = _carregar_detector(config.yolo_model, config.classes)
    except Exception as exc:
        log(
            f"Falha ao carregar {config.yolo_model}: {exc}. "
            f"Tentando fallback {YOLO_FALLBACK}.",
            "erro",
        )
        try:
            yolo, nome_detector = _carregar_detector(YOLO_FALLBACK)
        except Exception as exc2:
            log(f"Falha ao carregar detector de fallback: {exc2}", "erro")
            estado.camera_ativa = False
            estado.camera_fonte = None
            return
    log(f"Detector ativo: {nome_detector}")
    yolo.to(device)
    dummy = np.zeros((480, 640, 3), dtype=np.uint8)
    _ = yolo(dummy, conf=conf_deteccao, imgsz=config.imgsz, verbose=False)

    log(f"Carregando modelo de profundidade ({modelo_depth}, device={depth_device})...")
    try:
        depth_source = criar_depth_source(
            modelo_depth,
            device=depth_device,
            permitir_fallback=True,
            aquecer=True,
        )
    except Exception as exc:
        log(f"Falha ao carregar modelo de profundidade: {exc}", "erro")
        estado.camera_ativa = False
        estado.camera_fonte = None
        estado.depth_status = {}
        return
    nome_depth = getattr(depth_source, "nome", modelo_depth)
    metrico_depth = bool(getattr(depth_source, "metrico", False))
    fallback_depth = nome_depth == "midas_small" and modelo_depth != "midas_small"
    log(
        f"Profundidade ativa: {nome_depth} (métrico={metrico_depth}"
        + (", fallback MiDaS)" if fallback_depth else ")")
    )
    depth_every = _resolver_depth_every(config.depth_every)
    fov_camera = _resolver_fov_camera(config.camera_fov_h)
    autoescala_relativa = _autoescala_habilitada(config.autoescala_relativa)
    log(
        f"Profundidade a cada {depth_every} frame(s), FOV {fov_camera:.1f}°"
        + (" | autoescala relativa habilitada" if autoescala_relativa else "")
    )
    estado.depth_status = {
        "modelo": nome_depth,
        "is_metric": metrico_depth,
        "infer_ms": 0.0,
        "fallback": fallback_depth,
        "depth_every": depth_every,
        "camera_fov_h": round(fov_camera, 1),
        "geometry": None,
    }
    estado.motion_status = {}
    estado.depth_visual = None

    calib = DepthCalibrator()
    pipeline = SpatialPipeline(
        source=f"{config.yolo_model}+{nome_depth}",
        calibrator=calib,
        alert_config=AlertConfig(min_confidence=conf_deteccao),
    )

    log(f"Abrindo fonte de câmera: {fonte_camera}")
    if estado.camera_rotacao:
        log(f"Rotação da câmera aplicada: {estado.camera_rotacao}°")
    cap = _abrir_captura_camera(fonte_camera)
    if cap is None or not cap.isOpened():
        if cap is not None:
            cap.release()
        log(
            f"Não foi possível abrir a câmera (fonte {fonte_camera}). "
            "Verifique o índice, a URL e se o celular está na mesma rede.",
            "erro",
        )
        estado.camera_ativa = False
        estado.camera_fonte = None
        return

    log("Câmera aberta. Iniciando captura...")
    # O VLM (Ollama) não é pré-carregado ao abrir a câmera: em CPU ele disputa
    # núcleos com YOLOE/profundidade e só é necessário em perguntas visuais.
    estado.camera_fps = 0.0
    estado.fps_ia = 0.0
    estado.tempos_ms = {}
    estado._novo_frame_event.clear()
    with estado.preview_lock:
        estado.frame_camera = None
        estado.frame_camera_seq = 0
        estado.frame_camera_ts = 0.0
        estado.frame_camera_sessao = getattr(estado, "frame_camera_sessao", 0) + 1
        estado.ultimas_anotacoes = []
        estado.ultimo_resumo_mapa = ""
        estado.ultimo_alerta_preview = None
        estado.preview_versao += 1
    leitor_camera = threading.Thread(
        target=_loop_leitura_camera, args=(cap, fonte_camera), daemon=True, name="camera-reader"
    )
    leitor_camera.start()
    ultimo_seq_visto = 0
    frame_id = 0
    memoria_deteccoes: dict = {}
    ultimas_deteccoes: list[Detection] = []
    tempos_ms = {"yolo": 0.0, "depth": 0.0, "pipeline": 0.0, "caminho": 0.0, "total": 0.0}
    amostras_fps: deque = deque(maxlen=20)
    filtro_temporal = TemporalDepthFilter(alpha=0.6)
    suavizador = SuavizadorDeteccoes() if smooth_ativo() else None
    if suavizador is not None:
        log(
            "Suavização de detecções ativa: "
            + ("supervision" if suavizador.usando_supervision else "EMA interna")
        )
    motion_analyzer = MotionAnalyzer()
    intrinsics: Optional[CameraIntrinsics] = None
    ultimo_depth_frame: Optional[DepthFrame] = None
    ultima_geometria = None
    ultimo_geometria_dict: Optional[dict] = None
    ultimo_aviso_geo = -999.0
    ultimo_aviso_mov = -999.0
    ultimo_aviso_escala = -999.0
    ultimo_log_autoescala = -999.0

    try:
        while not estado._stop_event.is_set():
            estado._novo_frame_event.wait(timeout=0.25)
            estado._novo_frame_event.clear()
            with estado.preview_lock:
                seq_atual = estado.frame_camera_seq
                frame = estado.frame_camera
            if frame is None or seq_atual == ultimo_seq_visto:
                continue
            ultimo_seq_visto = seq_atual
            if frame_id % 15 == 0:
                estado.qualidade_status = avaliar_qualidade(frame)

            ts = time.perf_counter()
            inicio_loop = ts
            # Escalonamento opcional: com depth_every=2, frames pares rodam só
            # profundidade e ímpares só YOLOE. Cada modelo fica em ~metade do
            # custo por frame e a IA acompanha melhor os ~30 FPS da câmera.
            faz_depth = (frame_id % depth_every == 0) or ultimo_depth_frame is None
            faz_yolo = (
                depth_every <= 1
                or not ultimas_deteccoes
                or not faz_depth
            )
            t_yolo = time.perf_counter()
            if faz_yolo:
                results = yolo(
                    frame, conf=conf_deteccao, imgsz=config.imgsz, verbose=False
                )
                detections: list[Detection] = []
                for result in results:
                    boxes = result.boxes
                    if boxes is None:
                        continue
                    for box in boxes:
                        cls_id = int(box.cls[0])
                        detections.append(
                            Detection(
                                frame_id=frame_id,
                                timestamp=ts,
                                class_id=cls_id,
                                class_name=yolo.names[cls_id],
                                confidence=float(box.conf[0]),
                                x1=float(box.xyxy[0][0]),
                                y1=float(box.xyxy[0][1]),
                                x2=float(box.xyxy[0][2]),
                                y2=float(box.xyxy[0][3]),
                            )
                        )

                if suavizador is not None and detections:
                    detections = suavizador.suavizar(detections, frame_id)
                ultimas_deteccoes = detections
                yolo_gasto_ms = (time.perf_counter() - t_yolo) * 1000.0
            else:
                detections = ultimas_deteccoes
                yolo_gasto_ms = 0.0

            depth_novo = False
            estimativa_escala = None
            depth_gasto_ms = 0.0
            if faz_depth:
                try:
                    t_depth = time.perf_counter()
                    depth_frame = depth_source.ler(frame, ts)
                    depth_gasto_ms = (time.perf_counter() - t_depth) * 1000.0
                except Exception as exc:
                    log(f"Falha na inferência de profundidade ({nome_depth}): {exc}", "erro")
                    if nome_depth == "midas_small":
                        time.sleep(0.01)
                        continue
                    # Fallback em tempo de execução (ex.: CUDA OOM, erro do modelo).
                    try:
                        # Libera a VRAM do modelo que falhou antes de carregar o MiDaS.
                        antigo, depth_source = depth_source, None
                        del antigo
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        depth_source = criar_depth_source(
                            "midas_small", device=depth_device, aquecer=False
                        )
                        nome_depth = getattr(depth_source, "nome", "midas_small")
                        metrico_depth = False
                        fallback_depth = True
                        pipeline.source = f"{config.yolo_model}+{nome_depth}"
                        filtro_temporal.reset()
                        motion_analyzer.reset()
                        ultimo_depth_frame = None
                        ultima_geometria = None
                        ultimo_geometria_dict = None
                        log("Fallback de profundidade ativado: midas_small", "erro")
                        depth_frame = depth_source.ler(frame, ts)
                    except Exception as exc2:
                        log(f"Fallback MiDaS também falhou: {exc2}", "erro")
                        time.sleep(0.01)
                        continue
                depth_novo = True
                try:
                    depth_frame = filtro_temporal.aplicar(depth_frame)
                except Exception as exc:
                    agora = time.monotonic()
                    if agora - ultimo_aviso_mov >= 10.0:
                        log(f"Falha no filtro temporal de profundidade: {exc}", "erro")
                        ultimo_aviso_mov = agora
                if (
                    intrinsics is None
                    or intrinsics.width != frame.shape[1]
                    or intrinsics.height != frame.shape[0]
                ):
                    intrinsics = CameraIntrinsics.de_arquivo_ou_padrao(
                        frame.shape[1], frame.shape[0], fov_camera
                    )
                if autoescala_relativa and not depth_frame.is_metric and detections:
                    try:
                        estimativa_escala = estimar_escala_relativa(
                            depth_frame.depth_rel, intrinsics, detections
                        )
                        if estimativa_escala.aplicar:
                            convertido = converter_para_metrico(
                                depth_frame.depth_rel,
                                estimativa_escala,
                                intrinsics=intrinsics,
                                source=depth_frame.source,
                                timestamp=depth_frame.timestamp,
                                infer_ms=depth_frame.infer_ms,
                            )
                            if convertido is not None:
                                depth_frame = convertido
                                agora_escala = time.monotonic()
                                if agora_escala - ultimo_log_autoescala >= 5.0:
                                    log(
                                        "Autoescala relativa aplicada: fator="
                                        f"{estimativa_escala.fator:.3f} m/unid, "
                                        f"confiança={estimativa_escala.confianca:.2f} "
                                        "(escala aproximada, não é medição exata).",
                                        "depth",
                                    )
                                    ultimo_log_autoescala = agora_escala
                    except Exception as exc:
                        agora = time.monotonic()
                        if agora - ultimo_aviso_escala >= 10.0:
                            log(f"Falha na autoescala relativa: {exc}", "erro")
                            ultimo_aviso_escala = agora
                ultimo_depth_frame = depth_frame
            else:
                depth_frame = ultimo_depth_frame

            eh_metrico = bool(depth_frame.is_metric and depth_frame.depth_m is not None)
            result_pipe = pipeline.process_frame(
                frame_id, ts, detections, depth_frame, 0.0, 1.0, frame.shape[1],
            )

            # Contexto que o guia usa para "enxergar" o ambiente quando perguntado.
            # Usa memória temporal para não perder objetos detectados em alguns frames.
            obstaculos_estaveis = _atualizar_memoria_deteccoes(
                memoria_deteccoes,
                result_pipe.obstacles,
                frame_id,
                time.monotonic(),
                track_ids=result_pipe.track_ids,
            )
            estado.ultimos_obstaculos = obstaculos_estaveis
            if estado.destino_ativo is not None:
                destino_valido = _obter_destino_ativo()
                if destino_valido is None:
                    estado.destino_ativo = None
                    estado.destino_ativo_ts = 0.0
                    estado.guia_destino = None
                else:
                    estado.guia_destino = descrever_destino(
                        destino_valido, obstaculos_estaveis
                    )

            geometria = ultima_geometria if eh_metrico else None
            geometria_dict = ultimo_geometria_dict if eh_metrico else None
            if (
                eh_metrico
                and depth_frame.depth_m is not None
                and (depth_novo or ultima_geometria is None)
            ):
                if intrinsics is None:
                    intrinsics = CameraIntrinsics.de_arquivo_ou_padrao(
                        frame.shape[1], frame.shape[0], fov_camera
                    )
                try:
                    t_geo = time.perf_counter()
                    geometria = analisar_geometria(depth_frame.depth_m, intrinsics)
                    geo_ms = round((time.perf_counter() - t_geo) * 1000.0, 2)
                    ultima_geometria = geometria
                    geometria_dict = geometria.to_dict(incluir_celulas=False)
                    geometria_dict["analise_ms"] = geo_ms
                    ultimo_geometria_dict = geometria_dict
                except Exception as exc:
                    agora = time.monotonic()
                    if agora - ultimo_aviso_geo >= 10.0:
                        log(f"Falha na geometria 3D: {exc}", "erro")
                        ultimo_aviso_geo = agora
                    geometria = ultima_geometria
                    geometria_dict = ultimo_geometria_dict

            if depth_novo:
                try:
                    motion_info = motion_analyzer.processar(frame, depth_frame)
                    estado.motion_status = motion_info.to_dict()
                except Exception as exc:
                    agora = time.monotonic()
                    if agora - ultimo_aviso_mov >= 10.0:
                        log(f"Falha na análise de movimento: {exc}", "erro")
                        ultimo_aviso_mov = agora
                # Mini-mapa de profundidade (/depth_feed) não precisa da taxa
                # máxima da IA; gerar a cada 2 atualizações de profundidade.
                if frame_id % (depth_every * 2) == 0:
                    estado.depth_visual = _gerar_visual_profundidade(depth_frame)

            estado.depth_status = {
                "modelo": depth_frame.source,
                "is_metric": bool(depth_frame.is_metric),
                "infer_ms": round(float(depth_frame.infer_ms), 2),
                "fallback": fallback_depth,
                "depth_every": depth_every,
                "camera_fov_h": round(
                    intrinsics.fov_h_efetivo_deg
                    if intrinsics is not None
                    else fov_camera,
                    1,
                ),
                "intrinsics_source": (
                    intrinsics.source if intrinsics is not None else "fov_padrao"
                ),
                "geometry": geometria_dict,
            }
            if estimativa_escala is not None:
                estado.depth_status["autoescala"] = {
                    "fator": (
                        round(float(estimativa_escala.fator), 3)
                        if estimativa_escala.fator is not None
                        else None
                    ),
                    "confianca": round(float(estimativa_escala.confianca), 2),
                    "aplicar": bool(estimativa_escala.aplicar),
                    "motivo": estimativa_escala.motivo,
                }

            estado.descricao_camera = _descrever_cena(obstaculos_estaveis)
            caminho_gasto_ms = 0.0
            if (
                estado.orientacao_caminho is None
                or frame_id % max(2, depth_every) == 0
            ):
                t_caminho = time.perf_counter()
                estado.orientacao_caminho = _descrever_caminho(
                    depth_frame, obstaculos_estaveis, geometria=geometria
                )
                caminho_gasto_ms = (time.perf_counter() - t_caminho) * 1000.0
            estado.camera_frame_ts = time.time()

            # Processa alertas — apenas log, não dispara TTS automaticamente.
            # O guia só fala quando o usuário solicita (apresentação, microfone ou pergunta via texto).
            for ev, msg in result_pipe.alerts:
                adicionar_alerta(msg)
            alerta_preview = result_pipe.alerts[-1][1] if result_pipe.alerts else None

            # Anotações leves para o preview (o stream compõe sobre o quadro bruto
            # mais recente, mantendo o vídeo fluido entre inferências).
            anotacoes = [
                (
                    int(d.x1), int(d.y1), int(d.x2), int(d.y2),
                    f"{class_pt(d.class_name)} {float(d.confidence):.2f}",
                )
                for d in detections
            ]
            agora_loop = time.perf_counter()
            total_gasto_ms = (agora_loop - inicio_loop) * 1000.0
            pipeline_gasto_ms = max(
                0.0,
                total_gasto_ms - yolo_gasto_ms - depth_gasto_ms - caminho_gasto_ms,
            )
            for chave, valor in (
                ("yolo", yolo_gasto_ms),
                ("depth", depth_gasto_ms),
                ("pipeline", pipeline_gasto_ms),
                ("caminho", caminho_gasto_ms),
                ("total", total_gasto_ms),
            ):
                anterior = float(tempos_ms.get(chave, valor))
                tempos_ms[chave] = round(anterior * 0.8 + valor * 0.2, 2)
            estado.tempos_ms = dict(tempos_ms)
            amostras_fps.append(agora_loop)
            if len(amostras_fps) >= 2:
                janela = amostras_fps[-1] - amostras_fps[0]
                if janela > 0.02:
                    estado.fps_ia = (len(amostras_fps) - 1) / janela
            resumo_mapa = str(result_pipe.map_summary or "")
            with estado.preview_lock:
                estado.ultimas_anotacoes = anotacoes
                estado.ultimo_resumo_mapa = resumo_mapa
                estado.ultimo_alerta_preview = alerta_preview
                estado.preview_versao += 1

            frame_id += 1
    finally:
        estado._stop_event.set()
        try:
            leitor_camera.join(timeout=1.5)
        except Exception:
            pass
        cap.release()
        cv2.destroyAllWindows()
        estado.camera_ativa = False
        estado.camera_fonte = None
        estado.frame_limpo = None
        estado.descricao_camera = None
        estado.orientacao_caminho = None
        estado.depth_status = {}
        estado.motion_status = {}
        estado.depth_visual = None
        estado.qualidade_status = None
        estado.ultimos_obstaculos = []
        estado.guia_destino = None
        estado.frame_atual = None
        estado.tempos_ms = {}
        with estado.preview_lock:
            estado.frame_camera = None
            estado.frame_camera_ts = 0.0
            estado.ultimas_anotacoes = []
            estado.ultimo_resumo_mapa = ""
            estado.ultimo_alerta_preview = None
            estado.camera_fps = 0.0
            estado.fps_ia = 0.0
            estado.preview_versao += 1
        log("Captura encerrada.")

# ============================================================
# Endpoints
# ============================================================
@app.get("/")
def root():
    return HTMLResponse(
        "<html><body><h2>Centro de Comando — Back-end ativo</h2>"
        "<p>Abra <code>centro_comando.html</code> no navegador.</p>"
        "<p>Endpoints: <code>/status</code>, <code>/video_feed</code>, "
        "<code>/depth_feed</code>, <code>/alertas</code>, <code>/logs</code>, "
        "<code>POST /conectar</code>, <code>POST /desconectar</code>, "
        "<code>POST /falar</code>, <code>POST /ler</code>, "
        "<code>POST /configurar-camera</code>, <code>POST /rotacao-camera</code>, "
        "<code>WS /ws/mic</code>.</p>"
        "</body></html>"
    )

def _agente_vivo(agente) -> bool:
    """True se o agente existe e a sessão WebSocket com o Nemotron está ativa."""
    if agente is None:
        return False
    try:
        if hasattr(agente, "esta_conectado"):
            return bool(agente.esta_conectado())
    except Exception:
        return False
    return True


def _criar_agente_nemotron() -> NemotronAgenteVoz:
    """Cria e conecta um novo agente de voz (usado em /conectar e reconexão)."""
    agente = NemotronAgenteVoz(
        base_url="wss://localhost:7860/v1",
        pipeline_mode="generic-assistant",
        prompt_key="guiado_ptbr",
        voice_id="Magpie-Multilingual.pt-BR.Female",
        tts_language="pt-BR",
    )
    # O callback precisa estar registrado ANTES de conectar para que a
    # saudação inicial (welcome) e os primeiros deltas de áudio não se percam.
    agente.set_event_callback(_evento_nemotron)
    if not agente.conectar():
        try:
            agente.desconectar()
        except Exception:
            pass
        raise RuntimeError("Falha ao conectar Nemotron (veja os logs)")
    return agente


def _preparar_agente_fala():
    """Retorna o agente pronto para falar; se a sessão caiu, reconecta uma vez."""
    agente = estado.agente
    if agente is None:
        return None
    if _agente_vivo(agente):
        return agente
    log("Sessão do Nemotron caiu; reconectando automaticamente...", "voz")
    try:
        agente.desconectar()
    except Exception:
        pass
    try:
        novo = _criar_agente_nemotron()
    except Exception as exc:
        estado.agente = None
        estado.nemotron_conectado = False
        log(f"Falha ao reconectar Nemotron: {exc}", "erro")
        return None
    estado.agente = novo
    estado.nemotron_conectado = True
    log(f"Nemotron Agente de Voz reconectado (voz: {novo.voice_id})", "ok")
    return novo


def _interromper_proatividade_em_andamento() -> bool:
    """Interrompe só uma atualização proativa em curso (não fala do usuário)."""
    if not estado.proatividade_em_andamento:
        return False
    agente = estado.agente
    if agente is None:
        return False
    try:
        agente.interromper()
    except Exception:
        return False
    log("Atualização proativa interrompida por pedido do usuário", "voz")
    return True


def _ambiente_status() -> dict:
    """Resumo estruturado do ambiente atual (pessoas, objetos e frescor)."""
    if not estado.camera_ativa:
        return {
            "atualizado": False,
            "pessoas_detectadas": 0,
            "pessoas": [],
            "objetos": [],
            "resumo": None,
        }
    atualizado = (time.time() - float(estado.camera_frame_ts or 0.0)) <= 5.0
    obstaculos = list(estado.ultimos_obstaculos or []) if atualizado else []
    pessoas = _pessoas_detectadas(obstaculos)
    outros = [o for o in obstaculos if not _eh_pessoa(o)]
    return {
        "atualizado": bool(atualizado),
        "pessoas_detectadas": len(pessoas),
        "pessoas": [
            {
                "zona": zone_pt(o.zone),
                "proximidade": _proximidade_pt(o),
            }
            for o in pessoas
        ],
        "objetos": [class_pt(o.class_name) for o in outros],
        "resumo": estado.descricao_camera if atualizado else None,
    }


@app.get("/status")
def status():
    depth_info = dict(estado.depth_status)
    geometry_info = depth_info.get("geometry")
    destino_valido = _obter_destino_ativo()
    ambiente = _ambiente_status()
    return JSONResponse({
        "camera_ativa": estado.camera_ativa,
        "camera_fonte": (
            estado.camera_fonte if estado.camera_ativa else None
        ),
        "camera_rotacao": estado.camera_rotacao,
        "pessoas_detectadas": ambiente["pessoas_detectadas"],
        "ambiente": ambiente,
        "fps_camera": round(float(estado.camera_fps or 0.0), 1),
        "fps_ia": round(float(estado.fps_ia or 0.0), 1),
        "tempos_ms": dict(estado.tempos_ms),
        "destino_ativo": (
            destino_valido.get("rotulo") if destino_valido is not None else None
        ),
        "guia_destino": (
            estado.guia_destino if destino_valido is not None else None
        ),
        "nemotron_conectado": bool(
            estado.nemotron_conectado and _agente_vivo(estado.agente)
        ),
        "voz_falando": estado.voz_falando,
        "orientacao_ativa": _orientacao_ativa(),
        "proatividade_em_andamento": bool(estado.proatividade_em_andamento),
        "ultima_fala_guia_ts": float(
            getattr(estado, "ultima_fala_guia_ts", 0.0) or 0.0
        ),
        "ultimo_alerta": estado.ultimo_alerta,
        "total_alertas": len(estado.alertas_recentes),
        "total_logs": len(estado.logs),
        "profundidade": depth_info,
        "depth_modelo": depth_info.get("modelo"),
        "depth_ms": depth_info.get("infer_ms"),
        "depth_is_metric": depth_info.get("is_metric"),
        "depth_geometry": geometry_info,
        "movimento": dict(estado.motion_status),
        "orientacao_caminho": estado.orientacao_caminho,
        "agregados": status_agregados(),
        "qualidade_imagem": (
            estado.qualidade_status.to_dict()
            if estado.qualidade_status is not None
            else None
        ),
        "ocr_pronto": estado.ocr.pronto,
        "vad_metodo": estado.vad.metodo,
    })

@app.get("/depth_feed")
def depth_feed():
    """Stream MJPEG do mini-mapa colorido de profundidade (perto=claro)."""
    def gerar():
        while True:
            if estado.depth_visual is not None:
                _, jpeg = cv2.imencode(
                    ".jpg", estado.depth_visual, [cv2.IMWRITE_JPEG_QUALITY, 72]
                )
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n")
            else:
                vazio = np.zeros((240, 320, 3), dtype=np.uint8)
                cv2.putText(
                    vazio, "Mapa de profundidade: aguardando camera",
                    (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (120, 120, 120), 1, cv2.LINE_AA,
                )
                _, jpeg = cv2.imencode(".jpg", vazio)
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n")
            time.sleep(0.08)
    return StreamingResponse(gerar(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/video_feed")
def video_feed():
    """Stream MJPEG fluido: quadro bruto mais recente + últimas detecções."""
    def gerar():
        ultima_chave = None
        while True:
            with estado.preview_lock:
                frame = estado.frame_camera
                seq = estado.frame_camera_seq
                sessao = estado.frame_camera_sessao
                versao = estado.preview_versao
                anotacoes = list(estado.ultimas_anotacoes)
                fps = estado.camera_fps
                resumo = estado.ultimo_resumo_mapa
                alerta = estado.ultimo_alerta_preview
            if frame is not None:
                # Reencoda apenas quando chega um quadro bruto novo da câmera
                # (caixas usam a última detecção disponível); assim o vídeo sai
                # na taxa real da câmera (~30 FPS), sem quadros duplicados.
                chave = (sessao, seq)
                if chave != ultima_chave:
                    composto = _compor_preview(frame, anotacoes, fps, resumo, alerta)
                    ok, jpeg = cv2.imencode(
                        ".jpg", composto, [cv2.IMWRITE_JPEG_QUALITY, 72]
                    )
                    if ok:
                        ultima_chave = chave
                        yield (b"--frame\r\n"
                               b"Content-Type: image/jpeg\r\n\r\n"
                               + jpeg.tobytes() + b"\r\n")
                time.sleep(0.002)
                continue
            if estado.frame_atual is not None:
                ok, jpeg = cv2.imencode(
                    ".jpg", estado.frame_atual, [cv2.IMWRITE_JPEG_QUALITY, 70]
                )
                if ok:
                    yield (b"--frame\r\n"
                           b"Content-Type: image/jpeg\r\n\r\n"
                           + jpeg.tobytes() + b"\r\n")
                time.sleep(0.05)
                continue
            vazio = np.zeros((360, 640, 3), dtype=np.uint8)
            cv2.putText(vazio, "Camera nao iniciada", (200, 180),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (100, 100, 100), 2)
            _, jpeg = cv2.imencode(".jpg", vazio)
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n")
            time.sleep(0.1)
    return StreamingResponse(gerar(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.post("/conectar")
def conectar():
    """Conecta ao Nemotron Voice Agent (agente oficial do projeto)."""
    try:
        if estado.agente and estado.nemotron_conectado and _agente_vivo(estado.agente):
            return JSONResponse({
                "ok": True,
                "mensagem": "Nemotron já conectado",
                "voz": estado.agente.voice_id,
                "voz_local": bool(getattr(estado.agente._cliente, "voice_local", False)),
            })
        if estado.agente:
            try:
                estado.agente.desconectar()
            except Exception:
                pass
            estado.agente = None
        agente = _criar_agente_nemotron()
        estado.agente = agente
        estado.nemotron_conectado = True
        # Pré-aquece o reconhecimento de voz local em segundo plano para a
        # primeira fala do usuário não esperar o carregamento do modelo.
        threading.Thread(
            target=estado.asr.aquecer, daemon=True, name="asr-prewarm"
        ).start()
        voz_local = bool(getattr(agente._cliente, "voice_local", False))
        log(
            f"Nemotron Agente de Voz conectado (voz: {agente.voice_id}"
            + (", fallback local Piper)" if voz_local else ")"),
            "ok",
        )
        return JSONResponse({
            "ok": True,
            "mensagem": "Nemotron conectado",
            "voz": agente.voice_id,
            "voz_local": voz_local,
        })
    except Exception as exc:
        tb = traceback.format_exc()
        log(f"Falha ao conectar Nemotron: {exc}\n{tb}", "erro")
        estado.nemotron_conectado = False
        estado.agente = None
        return JSONResponse(
            {"ok": False, "erro": str(exc) or "(erro vazio - veja logs)", "traceback": tb[-500:]},
            status_code=500,
        )

@app.post("/desconectar")
def desconectar():
    try:
        if estado.agente:
            estado.agente.desconectar()
        estado.agente = None
        estado.nemotron_conectado = False
        estado.voz_falando = False
        estado.guia = None
        _limpar_orientacao_ativa()
        log("Nemotron desconectado", "ok")
        return JSONResponse({"ok": True, "mensagem": "Nemotron desconectado"})
    except Exception as exc:
        return JSONResponse({"ok": False, "erro": str(exc)}, status_code=500)

@app.post("/falar")
def falar(cmd: ComandoFalar):
    """Envia texto para o Nemotron falar (guia).

    Pedido explícito do usuário tem prioridade sobre atualizações proativas:
    interrompe uma proatividade em curso e segura ``fala_lock`` já durante a
    preparação do contexto (OCR/VLM), para que nenhuma fala proativa se
    encaixe entre a montagem do contexto e a resposta pedida.
    """
    if not cmd.texto.strip():
        return JSONResponse({"ok": False, "erro": "Texto vazio"}, status_code=400)
    agora_pedido = time.time()
    estado.ultima_fala_usuario_ts = agora_pedido
    _interromper_proatividade_em_andamento()
    # Referência local evita corrida se /desconectar zerar estado.agente
    # enquanto o OCR/VLM preparam o contexto desta fala.
    tinha_agente = estado.agente is not None
    agente = _preparar_agente_fala()
    if not agente:
        return JSONResponse(
            {
                "ok": False,
                "erro": (
                    "Nemotron desconectado e a reconexão automática falhou"
                    if tinha_agente
                    else "Nemotron não conectado"
                ),
            },
            status_code=502 if tinha_agente else 400,
        )
    with estado.fala_lock:
        return _executar_fala_usuario(cmd, agente, agora_pedido)


def _executar_fala_usuario(cmd: ComandoFalar, agente, agora_pedido: float):
    """Monta o contexto e fala pelo agente; chamado com ``fala_lock`` preso."""
    pedido_orientacao_caminho = _eh_pedido_orientacao_caminho(
        cmd.texto, agora_pedido
    )
    fora_do_eixo = _pedido_fora_do_eixo(cmd.texto, agora_pedido)
    qualidade = None
    texto_ocr: Optional[str] = None
    quer_leitura = _pedido_leitura(cmd.texto)
    if (
        not fora_do_eixo
        and estado.camera_ativa
        and estado.frame_limpo is not None
    ):
        qualidade = avaliar_qualidade(estado.frame_limpo)
        estado.qualidade_status = qualidade
        if quer_leitura and ocr_ativo() and estado.ocr.disponivel:
            resultado_ocr = estado.ocr.ler(estado.frame_limpo)
            texto_ocr = resultado_ocr.texto
            log(
                f"OCR ({len(resultado_ocr.linhas)} linha(s), "
                f"disponível={resultado_ocr.disponivel}): "
                f"{texto_ocr[:120] or 'nenhum texto legível'}",
                "ocr",
            )
        elif quer_leitura:
            log("OCR solicitado, mas o RapidOCR não está disponível.", "ocr")

    # Orientação por destino ("preciso chegar na porta"): guarda o pedido para
    # os próximos turnos ("e agora?") e o repassa ao guia junto com o contexto.
    try:
        destino_pedido = detectar_destino_pedido(
            cmd.texto, _obter_destino_ativo()
        )
    except Exception as exc:
        logger.warning("Falha ao detectar destino pedido: %s", exc)
        destino_pedido = None
    pedido_destino_ativo = (
        isinstance(destino_pedido, dict)
        and bool(destino_pedido.get("rotulo"))
    )
    if isinstance(destino_pedido, dict):
        if destino_pedido.get("limpar"):
            tinha_orientacao = bool(
                getattr(estado, "orientacao_ativa_ts", 0.0)
            )
            if estado.destino_ativo is not None:
                log(
                    "Orientação a destino encerrada: "
                    f"{estado.destino_ativo.get('rotulo')}",
                    "voz",
                )
            elif tinha_orientacao:
                log("Orientação de caminho encerrada", "voz")
            estado.destino_ativo = None
            estado.destino_ativo_ts = 0.0
            estado.guia_destino = None
            _limpar_orientacao_ativa()
        elif destino_pedido.get("rotulo"):
            anterior = (
                estado.destino_ativo
                if isinstance(estado.destino_ativo, dict)
                else {}
            )
            mudou = (
                anterior.get("chave") != destino_pedido.get("chave")
                or list(anterior.get("classes") or [])
                != list(destino_pedido.get("classes") or [])
            )
            estado.destino_ativo = dict(destino_pedido)
            estado.destino_ativo_ts = agora_pedido
            estado.orientacao_ativa_ts = agora_pedido
            estado.guia_destino = descrever_destino(
                estado.destino_ativo,
                getattr(estado, "ultimos_obstaculos", []) or [],
            )
            if mudou:
                log(
                    "Orientação a destino ativada: "
                    f"{destino_pedido.get('rotulo')}",
                    "voz",
                )
    elif pedido_orientacao_caminho:
        estado.orientacao_ativa_ts = agora_pedido
        log("Orientação de caminho ativada", "voz")

    descricao_vlm = None
    if (
        not fora_do_eixo
        and estado.camera_ativa
        and _pergunta_visual(cmd.texto)
        and not quer_leitura
        and not pedido_destino_ativo
        and not pedido_orientacao_caminho
        and (qualidade is None or qualidade.ok)
    ):
        descricao_vlm = _consultar_vlm(cmd.texto, qualidade)

    ok = agente.falar(
        _montar_texto_com_contexto(
            cmd.texto,
            descricao_vlm,
            texto_ocr=texto_ocr,
            qualidade=qualidade,
        ),
        voice_id=cmd.voice_id,
    )
    if not ok:
        log("Nemotron recusou / falhou ao falar", "erro")
        return JSONResponse(
            {"ok": False, "erro": "Nemotron indisponível. Veja os logs do back-end e do contêiner."},
            status_code=502,
        )
    estado.ultima_fala_guia_ts = time.time()
    if _orientacao_ativa():
        estado.ultima_orientacao_proativa = _assinatura_orientacao_atual()
        estado.proatividade_candidata = ""
        estado.proatividade_candidata_desde = 0.0
    log(f"Nemotron falou: {cmd.texto[:60]}", "voz")
    return JSONResponse({"ok": True, "mensagem": "Texto enviado ao Nemotron"})

@app.post("/ler")
def ler_texto():
    """Lê o texto do quadro atual com RapidOCR (leitura determinística)."""
    if not estado.camera_ativa or estado.frame_limpo is None:
        return JSONResponse(
            {"ok": False, "erro": "Câmera desativada ou sem imagem"}, status_code=400
        )
    frame = estado.frame_limpo
    qualidade = avaliar_qualidade(frame)
    estado.qualidade_status = qualidade
    resultado = estado.ocr.ler(frame)
    log(
        f"OCR sob demanda: {len(resultado.linhas)} linha(s); "
        f"texto={resultado.texto[:120] or 'nenhum'}",
        "ocr",
    )
    return JSONResponse({
        "ok": bool(resultado.disponivel),
        "texto": resultado.texto,
        "linhas": [linha.to_dict() for linha in resultado.linhas],
        "disponivel": resultado.disponivel,
        "erro": resultado.erro,
        "qualidade": qualidade.to_dict(),
    })

@app.post("/apresentacao")
def apresentacao(req: ApresentacaoReq):
    """Pede ao guia a apresentação inicial (fala sob demanda)."""
    _interromper_proatividade_em_andamento()
    tinha_agente = estado.agente is not None
    agente = _preparar_agente_fala()
    if not agente:
        return JSONResponse(
            {
                "ok": False,
                "erro": (
                    "Nemotron desconectado e a reconexão automática falhou"
                    if tinha_agente
                    else "Nemotron não conectado"
                ),
            },
            status_code=502 if tinha_agente else 400,
        )
    texto = (
        "Apresente-se agora ao usuário em português do Brasil, em no máximo três frases. "
        "Diga que você é o Matt, o guia de voz dos óculos assistivos, e que pode ajudar "
        "com orientação, descrição do ambiente e perguntas do dia a dia."
    )
    with estado.fala_lock:
        ok = agente.falar(
            _montar_texto_com_contexto(texto, formato_resposta=False),
            voice_id=req.voice_id,
        )
    if not ok:
        log("Falha ao disparar apresentação do guia", "erro")
        return JSONResponse(
            {"ok": False, "erro": "Nemotron indisponível. Veja os logs do back-end e do contêiner."},
            status_code=502,
        )
    estado.ultima_fala_guia_ts = time.time()
    log("Apresentação do guia disparada", "voz")
    return JSONResponse({"ok": True, "mensagem": "Apresentação enviada ao Nemotron"})

@app.post("/configurar-camera")
def configurar_camera(cfg: ConfigCamera):
    """Inicia a captura de câmera com YOLOE + fonte de profundidade."""
    try:
        fonte_camera = normalizar_fonte_camera(cfg.camera)
        rotacao_camera = normalizar_rotacao_camera(cfg.camera_rotacao)
    except ValueError as exc:
        return JSONResponse({"ok": False, "erro": str(exc)}, status_code=400)
    if estado.camera_ativa:
        return JSONResponse({"ok": False, "erro": "Câmera já ativa"}, status_code=400)
    # Garante que uma captura anterior encerrou de fato antes de limpar o
    # evento de parada e iniciar outra thread (evita leitor/threads antigos
    # mexendo no estado da câmera nova).
    anterior_thread = getattr(estado, "captura_thread", None)
    if anterior_thread is not None and getattr(anterior_thread, "is_alive", lambda: False)():
        estado._stop_event.set()
        try:
            anterior_thread.join(timeout=3.0)
        except Exception:
            pass
        if getattr(anterior_thread, "is_alive", lambda: False)():
            return JSONResponse(
                {"ok": False, "erro": "Aguarde a câmera anterior encerrar"},
                status_code=409,
            )

    cfg.camera = fonte_camera
    estado._stop_event.clear()
    estado.camera_ativa = True
    estado.camera_fonte = fonte_camera
    estado.camera_rotacao = rotacao_camera
    estado.descricao_camera = None
    estado.orientacao_caminho = None
    estado.camera_frame_ts = 0.0
    estado.frame_limpo = None
    estado.frame_limpo_ts = 0.0
    estado.frame_atual = None
    estado.ultimos_obstaculos = []
    estado.guia_destino = None
    _resetar_proatividade()
    estado.depth_status = {}
    estado.motion_status = {}
    estado.depth_visual = None
    estado.qualidade_status = None

    t = threading.Thread(target=_loop_captura, args=(cfg,), daemon=True)
    estado.captura_thread = t
    t.start()
    if not estado.vlm_prewarm_iniciado:
        estado.vlm_prewarm_iniciado = True
        threading.Thread(
            target=estado.vlm.aquecer, daemon=True, name="vlm-prewarm"
        ).start()
    if ocr_ativo():
        threading.Thread(
            target=estado.ocr.aquecer, daemon=True, name="ocr-prewarm"
        ).start()
    log(
        f"Câmera iniciada: fonte {fonte_camera}, rotação {rotacao_camera}°, "
        f"detector {cfg.yolo_model}, "
        f"profundidade {resolver_nome_modelo(cfg.depth_model, cfg.midas_model)}",
        "cam",
    )
    return JSONResponse(
        {
            "ok": True,
            "mensagem": "Câmera iniciada",
            "camera_fonte": fonte_camera,
            "camera_rotacao": rotacao_camera,
        }
    )

@app.post("/rotacao-camera")
def rotacao_camera(req: RotacaoCamera):
    """Ajusta a rotação da câmera ao vivo (0, 90, 180 ou 270 graus horário)."""
    try:
        rotacao = normalizar_rotacao_camera(req.rotacao)
    except ValueError as exc:
        return JSONResponse({"ok": False, "erro": str(exc)}, status_code=400)
    anterior = estado.camera_rotacao
    estado.camera_rotacao = rotacao
    if rotacao != anterior:
        estado.guia_destino = None
        _resetar_proatividade()
        log(f"Rotação da câmera ajustada para {rotacao}°", "cam")
    return JSONResponse({"ok": True, "camera_rotacao": rotacao})

@app.post("/parar-camera")
def parar_camera():
    estado._stop_event.set()
    estado.camera_ativa = False
    estado.camera_fonte = None
    estado.descricao_camera = None
    estado.orientacao_caminho = None
    estado.frame_limpo = None
    estado.frame_limpo_ts = 0.0
    estado.ultimos_obstaculos = []
    estado.guia_destino = None
    _resetar_proatividade()
    estado.frame_atual = None
    estado.tempos_ms = {}
    estado.depth_status = {}
    estado.motion_status = {}
    estado.depth_visual = None
    estado.qualidade_status = None
    log("Câmera parada pelo usuário", "cam")
    return JSONResponse({"ok": True, "mensagem": "Câmera parada"})

@app.get("/alertas")
def alertas():
    return JSONResponse({"alertas": list(estado.alertas_recentes)})

@app.get("/logs")
def logs():
    return JSONResponse({"logs": list(estado.logs)})



async def _processar_pcm_mic(
    websocket: WebSocket, pcm: bytes, sessao_denoise=None
) -> None:
    """Aplica denoise/VAD/ASR local ao PCM de um commit do microfone.

    Mantida separada para que o chamador controle ``mic_em_transcricao`` em
    try/finally: enquanto a transcrição roda, o guia não inicia fala proativa.
    ``sessao_denoise`` é a sessão opcional de RNNoise em streaming alimentada
    durante a fala; se ausente ou se falhar, cai no processamento em lote.
    """
    denoise_info = None
    if denoise_ativo():
        resultado_dn = None
        if sessao_denoise is not None:
            try:
                resultado_dn = await asyncio.to_thread(
                    sessao_denoise.finalizar
                )
            except Exception as exc:
                log(
                    "Foco na voz em streaming falhou; usando processamento "
                    f"em lote: {exc}",
                    "erro",
                )
                resultado_dn = None
        if resultado_dn is None:
            resultado_dn = await asyncio.to_thread(
                estado.denoiser.processar, pcm, 16000
            )
        pcm = resultado_dn.audio
        denoise_info = {
            "aplicado": resultado_dn.aplicado,
            "disponivel": resultado_dn.disponivel,
            "backend": resultado_dn.backend,
            "ganho_db": resultado_dn.ganho_db,
            "erro": resultado_dn.erro,
        }
        if resultado_dn.aplicado:
            log(
                "Foco na voz: "
                f"backend={resultado_dn.backend}, "
                f"ganho={resultado_dn.ganho_db:+.1f} dB",
                "voz",
            )
    vad_info = None
    if vad_ativo():
        try:
            resultado_vad = await asyncio.to_thread(
                estado.vad.avaliar, pcm
            )
            vad_info = resultado_vad.to_dict()
            if (
                resultado_vad.metodo == "silero"
                and not resultado_vad.fala
                and resultado_vad.probabilidade < 0.10
            ):
                log(
                    "VAD descartou áudio sem fala "
                    f"(prob={resultado_vad.probabilidade:.2f}, "
                    f"rms={resultado_vad.rms:.4f})",
                    "voz",
                )
                await websocket.send_json(
                    {
                        "type": "transcript",
                        "text": "",
                        "final": True,
                        "vad": vad_info,
                        "denoise": denoise_info,
                    }
                )
                return
        except Exception as exc:
            log(f"Falha no VAD local: {exc}", "erro")
    t0 = time.perf_counter()
    try:
        texto = await asyncio.to_thread(estado.asr.transcrever, pcm)
    except Exception as exc:
        log(f"Falha no reconhecimento local de voz: {exc}", "erro")
        await websocket.send_json(
            {"type": "error",
             "error": f"Falha no reconhecimento local de voz: {exc}"}
        )
        await websocket.send_json(
            {"type": "transcript", "text": "", "final": True}
        )
        return
    dt = time.perf_counter() - t0
    if texto:
        estado.ultima_fala_usuario_ts = time.time()
        log(
            f"ASR local ({dt:.1f}s, {len(pcm) / 32000:.1f}s de áudio): "
            f"{texto[:120]}",
            "voz",
        )
    await websocket.send_json(
        {
            "type": "transcript",
            "text": texto,
            "final": True,
            "duracao_s": round(len(pcm) / 32000, 2),
            "tempo_s": round(dt, 2),
            "vad": vad_info,
            "denoise": denoise_info,
        }
    )


@app.websocket("/ws/mic")
async def microfone_ws(websocket: WebSocket):
    """Microfone do navegador -> transcrição local (faster-whisper, pt-BR).

    Navegador -> servidor:
        {"type":"audio","audio":"<base64 pcm16 mono 16 kHz>"}  (chunk de fala)
        {"type":"commit"}        (fim da fala; transcreve o acumulado)
        {"type":"cancel"}        (descarta o áudio acumulado)
        {"type":"status"}        (pergunta se o modelo já está pronto)

    Servidor -> navegador:
        {"type":"transcript","text":"...","final":true,"vad":{...},"denoise":{...}}
        {"type":"status","status":"pronto"|"carregando"|"erro"}
        {"type":"error","error":"..."}
    """
    await websocket.accept()
    buffer = bytearray()
    sessao_denoise = None
    stream_dn_indisponivel = False
    if not estado.asr.pronto:
        threading.Thread(
            target=estado.asr.aquecer, daemon=True, name="asr-prewarm"
        ).start()
    if vad_ativo() and not estado.vad_prewarm_iniciado:
        estado.vad_prewarm_iniciado = True
        threading.Thread(
            target=estado.vad.aquecer, daemon=True, name="vad-prewarm"
        ).start()

    def _status_asr() -> str:
        if estado.asr.pronto:
            return "pronto"
        if estado.asr.erro and not estado.asr.carregando:
            return "erro"
        return "carregando"

    await websocket.send_json({"type": "status", "status": _status_asr()})
    try:
        while True:
            data = await websocket.receive_json()
            t = data.get("type")
            if t == "audio":
                try:
                    chunk = base64.b64decode(data.get("audio", ""))
                except Exception:
                    continue
                buffer.extend(chunk)
                estado.ultimo_audio_mic_ts = time.time()
                if denoise_ativo() and not stream_dn_indisponivel:
                    if sessao_denoise is None:
                        abrir = getattr(estado.denoiser, "abrir_stream", None)
                        if callable(abrir):
                            try:
                                sessao_denoise = await asyncio.to_thread(
                                    abrir, 16000
                                )
                            except Exception as exc:
                                log(
                                    "Não foi possível abrir o foco na voz em "
                                    f"streaming: {exc}",
                                    "voz",
                                )
                                sessao_denoise = None
                        if sessao_denoise is None:
                            stream_dn_indisponivel = True
                    if sessao_denoise is not None:
                        try:
                            await asyncio.to_thread(
                                sessao_denoise.alimentar, chunk
                            )
                        except Exception as exc:
                            log(
                                "Falha ao alimentar o foco na voz em "
                                f"streaming: {exc}",
                                "erro",
                            )
                            sessao_denoise = None
                            stream_dn_indisponivel = True
                # Limita a ~20 s: descarta o início mais antigo se estourar.
                limite = 20 * 16000 * 2
                if len(buffer) > limite:
                    del buffer[: len(buffer) - 15 * 16000 * 2]
            elif t in ("commit", "audio_end"):
                if not buffer:
                    sessao_denoise = None
                    stream_dn_indisponivel = False
                    await websocket.send_json(
                        {"type": "transcript", "text": "", "final": True}
                    )
                    continue
                pcm = bytes(buffer)
                buffer.clear()
                sessao_commit = sessao_denoise
                sessao_denoise = None
                stream_dn_indisponivel = False
                estado.mic_em_transcricao = (
                    int(getattr(estado, "mic_em_transcricao", 0) or 0) + 1
                )
                try:
                    await _processar_pcm_mic(
                        websocket, pcm, sessao_denoise=sessao_commit
                    )
                finally:
                    estado.mic_em_transcricao = max(
                        0,
                        int(getattr(estado, "mic_em_transcricao", 0) or 0) - 1,
                    )
            elif t in ("cancel", "reset"):
                buffer.clear()
                sessao_denoise = None
                stream_dn_indisponivel = False
            elif t == "status":
                await websocket.send_json({"type": "status", "status": _status_asr()})
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        log(f"WebSocket microfone erro: {exc}", "erro")


@app.websocket("/ws")
async def voz_ws(websocket: WebSocket):
    """WebSocket bidirecional navegador <-> Nemotron.

    Navegador -> servidor:
        {"type":"audio","audio":"<base64 pcm16 16kHz>"}   (chunk de microfone)
        {"type":"audio_end"}                              (fim da fala)
        {"type":"interrupt"}                               (barge-in)

    Servidor -> navegador:
        {"type":"audio","audio":"<base64 pcm16 24kHz>"}    (voz do Nemotron)
        {"type":"transcript_user"|"transcript_assistant","text": ...}
        {"type":"response_done"} / {"type":"speech_started"} / {"type":"error","error":...}
    """
    await websocket.accept()
    fila: asyncio.Queue = asyncio.Queue(maxsize=200)
    estado.ws_clients.add(fila)

    async def repassar():
        try:
            while True:
                msg = await fila.get()
                await websocket.send_json(msg)
        except Exception:
            return

    tarefa = asyncio.create_task(repassar())
    try:
        while True:
            data = await websocket.receive_json()
            t = data.get("type")
            agente = estado.agente
            if t == "audio":
                if agente:
                    agente.enviar_audio(data.get("audio", ""))
            elif t == "interrupt":
                estado.ultima_fala_guia_ts = time.time()
                if agente:
                    agente.interromper()
            elif t == "audio_end":
                pass  # VAD do servidor detecta fim da fala; nada a fazer
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        log(f"WebSocket erro: {exc}", "erro")
    finally:
        tarefa.cancel()
        estado.ws_clients.discard(fila)


def _evento_nemotron(msg: dict) -> None:
    """Traduz eventos do Nemotron em mensagens simples para o navegador.

    Executado na thread do loop dedicado do Nemotron (via event_cb do cliente).
    O ``broadcast_evento`` agenda a entrega nas filas dos WebSockets no loop do
    FastAPI, portanto é seguro chamar daqui.
    """
    t = msg.get("type", "")
    if t in ("response.output_audio.delta", "response.audio.delta"):
        if msg.get("delta"):
            estado.voz_falando = True
            broadcast_evento({"type": "audio", "audio": msg["delta"]})
    elif t in ("response.output_audio_transcript.delta", "response.audio_transcript.delta"):
        texto = msg.get("delta") or ""
        if texto:
            broadcast_evento({"type": "transcript_assistant", "text": texto, "final": False})
    elif t in ("response.output_audio_transcript.done", "response.audio_transcript.done"):
        texto = msg.get("transcript") or ""
        if texto:
            broadcast_evento({"type": "transcript_assistant", "text": texto, "final": True})
    elif t in ("conversation.item.input_audio_transcription.delta",
               "conversation.item.input_audio_transcription.completed"):
        texto = msg.get("delta") or msg.get("transcript") or ""
        if texto:
            broadcast_evento({"type": "transcript_user", "text": texto, "final": t.endswith("completed")})
    elif t == "input_audio_buffer.speech_started":
        broadcast_evento({"type": "speech_started"})
    elif t == "response.created":
        estado.voz_falando = True
        broadcast_evento({"type": "response_created"})
    elif t in ("response.done", "response.cancelled"):
        estado.voz_falando = False
        estado.ultima_fala_guia_ts = time.time()
        broadcast_evento({"type": "response_done"})
    elif t == "error":
        estado.voz_falando = False
        erro = msg.get("error", msg)
        codigo = erro.get("code") if isinstance(erro, dict) else ""
        texto = erro.get("message") if isinstance(erro, dict) else str(erro)
        broadcast_evento({"type": "error", "error": texto or str(erro), "code": codigo or ""})


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8765, log_level="warning")
