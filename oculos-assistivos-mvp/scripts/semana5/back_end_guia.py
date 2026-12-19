"""Back-end do Centro de Comando — Óculos Assistivos + Nemotron Voice Agent.

Servidor FastAPI que roda localmente no host Windows e:

1. Abre a câmera com pop-up de permissão e janela ao vivo (regras GEMINI.md)
2. Roda YOLOE (detecção aberta) + MiDaS internamente (detecção + profundidade)
   e, sob demanda em perguntas visuais, consulta um VLM local (Ollama) para
   detalhes como cores, roupas e textos
3. Gera eventos espaciais (mapa 2.5D + alertas) e registra os alertas em log
4. Usa o Nemotron Voice Agent (WSS localhost:7860) como guia falado em pt-BR:
   o agente fala quando o usuário pede (apresentação, microfone ou texto);
   os alertas da câmera apenas são registrados (não disparam voz sozinhos)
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
   - POST /configurar-camera — iniciar câmera + YOLO + MiDaS
   - POST /parar-camera  — parar câmera
   - WS   /ws            — áudio/transcrições/eventos do guia em tempo real
   - WS   /ws/mic        — microfone do navegador (PCM16 16 kHz) transcrito localmente com faster-whisper (pt-BR)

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
from oculos_assistivos.spatial import (
    AlertConfig,
    DepthCalibrator,
    Detection,
    SpatialPipeline,
)
from oculos_assistivos.spatial.alerts import class_pt, zone_pt
from oculos_assistivos.voice.asr_local import TranscritorLocal
from oculos_assistivos.voice.nemotron_agente import NemotronAgenteVoz
from oculos_assistivos.voice.vlm_visual import VLMVisual

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("back_end_guia")

app = FastAPI(title="Centro de Comando — Óculos Assistivos")

@app.on_event("startup")
async def _capturar_loop():
    global http_loop
    http_loop = asyncio.get_running_loop()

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
        self.ultimo_alerta: Optional[str] = None
        self.descricao_camera: Optional[str] = None
        self.orientacao_caminho: Optional[str] = None
        self.camera_frame_ts: float = 0.0
        self.vlm = VLMVisual()
        self.asr = TranscritorLocal()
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
    O guia só fala quando o usuário solicita (apresentação ou pergunta)."""
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    estado.alertas_recentes.append(f"[{ts}] {mensagem}")
    estado.ultimo_alerta = mensagem
    logger.info("[ALERTA] %s", mensagem)


# Memória temporal das detecções: evita que objetos reconhecidos em alguns
# frames (ex.: cadeira) sumam da descrição por oscilação do YOLO.
DETECAO_TTL_S = 3.0
DETECAO_MIN_HITS = 2
MAX_OBJETOS_DESCRICAO = 6


def _atualizar_memoria_deteccoes(
    memoria: dict, obstaculos, frame_id: int, agora: float
) -> list:
    """Registra as detecções do frame e devolve os objetos estáveis recentes.

    A memória é indexada pela classe do objeto e guarda a ocorrência mais
    próxima vista recentemente; assim detecções duplicadas da mesma classe
    não repetem o nome na descrição.
    """
    for o in obstaculos:
        chave = o.class_name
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
        atual = reg["obs"]
        if (o.distance_m, -o.confidence) < (atual.distance_m, -atual.confidence):
            reg["obs"] = o
        reg["last_seen"] = agora
        if reg["last_frame"] != frame_id:
            reg["hits"] += 1
            reg["last_frame"] = frame_id

    # Descarta objetos que não são vistos há mais de DETECAO_TTL_S
    for chave in list(memoria):
        if agora - memoria[chave]["last_seen"] > DETECAO_TTL_S:
            del memoria[chave]

    return [
        reg["obs"]
        for reg in memoria.values()
        if reg["hits"] >= DETECAO_MIN_HITS
        and (agora - reg["last_seen"]) <= DETECAO_TTL_S
    ]


def _descrever_cena(obstaculos) -> str:
    """Monta uma frase curta em pt-BR com os objetos vistos pela câmera.

    Ordena do mais próximo para o mais distante e usa vocabulário falado
    (tradução de classes, zonas e proximidade relativa/metros).
    """
    if not obstaculos:
        return "Câmera ativa. Nenhum objeto reconhecido neste instante."
    ordenados = sorted(obstaculos, key=lambda o: o.distance_m)
    partes = []
    for o in ordenados[:MAX_OBJETOS_DESCRICAO]:
        nome = class_pt(o.class_name)
        zona = zone_pt(o.zone)
        partes.append(f"{nome} {zona}, {_proximidade_pt(o)}")
    return (
        "Câmera ativa. Objetos detectados, do mais próximo para o mais distante: "
        + "; ".join(partes)
        + "."
    )


def _proximidade_pt(o) -> str:
    """Descreve a proximidade de um obstáculo sem inventar metros sem calibração."""
    if o.distance_is_metric:
        return f"a cerca de {o.distance_m:.1f} metros"
    if o.rel_proximity >= 0.75:
        return "muito perto"
    if o.rel_proximity >= 0.45:
        return "relativamente perto"
    if o.rel_proximity >= 0.2:
        return "a uma distância média"
    return "mais ao fundo"


_ZONAS_CAMINHO = ("left", "center", "right")
_ZONA_CAMINHO_PT = {"left": "à esquerda", "center": "à frente", "right": "à direita"}


def _ocupacao_zonas_caminho(
    depth_map: np.ndarray, obstaculos
) -> tuple[dict[str, float], dict[str, float]]:
    """Estima o quanto cada terço do quadro (esq./frente/dir.) parece ocupado.

    Retorna (ocupacao_normalizada, profundidade_inversa_bruta):
    - normalizada 0..1: 0 = área ao fundo, 1 = algo muito próximo; serve para
      verificar se a direção escolhida tem folga absoluta e comparar com o
      detector (um objeto relativamente perto eleva a ocupação da zona).
    - bruta (maior = mais perto): serve para medir a separação relativa entre
      as zonas, sem a compressão do min-max do quadro.

    MiDaS devolve profundidade inversa relativa (maior = mais perto). A faixa
    central (35% a 80% da altura) evita teto e chão imediato. É uma pista
    aproximada: não há escala métrica nem garantia sobre obstáculos não
    detectados.
    """
    h, w = depth_map.shape[:2]
    y0 = int(h * 0.35)
    y1 = max(int(h * 0.80), y0 + 1)
    banda = depth_map[y0:y1, :].astype(np.float32)
    lo, hi = np.percentile(banda, [10, 90])
    norm = np.clip((banda - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0)
    terco = max(1, w // 3)
    recortes = {
        "left": (banda[:, :terco], norm[:, :terco]),
        "center": (banda[:, terco:2 * terco], norm[:, terco:2 * terco]),
        "right": (banda[:, 2 * terco:], norm[:, 2 * terco:]),
    }
    ocupacao = {
        z: float(np.percentile(rec_n, 75))
        for z, (_, rec_n) in recortes.items()
        if rec_n.size
    }
    bruta = {
        z: float(np.percentile(rec_b, 75))
        for z, (rec_b, _) in recortes.items()
        if rec_b.size
    }
    # Objeto detectado relativamente perto também conta como ocupação da zona.
    for o in obstaculos:
        z = getattr(o, "zone", None)
        if z in ocupacao and o.rel_proximity >= 0.45:
            ocupacao[z] = max(ocupacao[z], float(o.rel_proximity))
    return ocupacao, bruta


def _descrever_caminho(depth_map: np.ndarray, obstaculos) -> str:
    """Monta a orientação aproximada de caminho (esq./frente/dir.) para o guia.

    Nunca afirma que o caminho está livre ou seguro: apenas indica onde há
    objetos conhecidos e qual direção parece ter mais espaço na câmera.
    """
    por_zona: dict[str, list] = {z: [] for z in _ZONAS_CAMINHO}
    for o in obstaculos:
        if o.zone in por_zona:
            por_zona[o.zone].append(o)

    partes_obs = []
    for z in _ZONAS_CAMINHO:
        if por_zona[z]:
            mais_perto = min(por_zona[z], key=lambda o: o.distance_m)
            partes_obs.append(
                f"{_ZONA_CAMINHO_PT[z]} há {class_pt(mais_perto.class_name)} "
                f"({_proximidade_pt(mais_perto)})"
            )
        else:
            partes_obs.append(f"{_ZONA_CAMINHO_PT[z]} nenhum objeto identificado")

    frase = "Objetos por direção: " + "; ".join(partes_obs) + "."
    bloqueadas = {
        o.zone for o in obstaculos
        if o.zone in _ZONAS_CAMINHO and o.rel_proximity >= 0.45
    }
    try:
        ocupacao, bruta = _ocupacao_zonas_caminho(depth_map, obstaculos)
    except Exception:
        ocupacao, bruta = {}, {}
    candidatas = [z for z in _ZONAS_CAMINHO if z in ocupacao and z not in bloqueadas]
    if len(ocupacao) == 3 and candidatas:
        # Entre as direções sem obstáculo detectado perto, escolhe a que tem
        # menor ocupação; exige folga absoluta e separação relativa clara.
        melhor = min(candidatas, key=lambda z: ocupacao[z])
        outras = [z for z in _ZONAS_CAMINHO if z != melhor]
        segunda = min(outras, key=lambda z: ocupacao[z])
        razao = bruta[segunda] / max(bruta[melhor], 1e-6)
        pior = max(_ZONAS_CAMINHO, key=lambda z: ocupacao[z])
        if ocupacao[melhor] <= 0.65 and razao >= 1.20:
            frase += (
                f" A câmera indica mais espaço aparente {_ZONA_CAMINHO_PT[melhor]}"
                f" (região mais ocupada: {_ZONA_CAMINHO_PT[pior]})."
            )
        else:
            frase += " A câmera não mostra uma direção claramente mais livre."
    else:
        frase += " A câmera não mostra uma direção claramente mais livre."
    frase += (
        " Orientação aproximada: a câmera não vê todo o chão e não garante que o "
        "caminho esteja livre."
    )
    return frase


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
    "copo", "pessoa", "pessoas", "gente", "homem", "mulher", "crianca",
    "cachorro", "gato", "carro", "onibus", "bicicleta", "moto", "faixa",
    "semaforo", "quantos", "quantas", "onde esta", "onde fica", "onde tem",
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


def _pergunta_visual(texto: str) -> bool:
    """Heurística: a pergunta pede informação que só a imagem responde?"""
    return bool(_TERMOS_VISUAIS_RE.search(_normalizar_texto(texto)))


def _consultar_vlm(pergunta: str) -> Optional[str]:
    """Envia o quadro atual ao VLM local; retorna None se não houver imagem/VLM."""
    if not estado.camera_ativa or estado.frame_limpo is None:
        return None
    if (time.time() - estado.frame_limpo_ts) > 5.0:
        return None
    frame = estado.frame_limpo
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


def _montar_texto_com_contexto(
    pergunta: str, descricao_vlm: Optional[str] = None
) -> str:
    """Anexa ao pedido do usuário o contexto atual da câmera dos óculos.

    É esse texto que o Nemotron (LLM) recebe. O bloco de contexto fica apenas
    entre o back-end e o LLM; o navegador mostra somente a fala do usuário e a
    resposta do guia.
    """
    agora = time.time()
    if not estado.camera_ativa or estado.descricao_camera is None:
        contexto = "Contexto atual da câmera dos óculos: câmera desativada no momento."
    elif (agora - estado.camera_frame_ts) > 5.0:
        contexto = (
            "Contexto atual da câmera dos óculos: câmera ativa, mas sem imagens "
            "novas nos últimos segundos."
        )
    else:
        contexto = f"Contexto atual da câmera dos óculos: {estado.descricao_camera}"
        if estado.orientacao_caminho:
            contexto += (
                "\nOrientação aproximada de caminho pela câmera: "
                f"{estado.orientacao_caminho}"
            )
    texto = f"{contexto}\n\nPedido do usuário: {pergunta}"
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

class ApresentacaoReq(BaseModel):
    voice_id: Optional[str] = None

class ConfigCamera(BaseModel):
    camera: int = 0
    yolo_model: str = "yoloe-26s-seg.pt"
    midas_model: str = "MiDaS_small"
    conf: float = 0.12
    imgsz: int = 640
    classes: Optional[list[str]] = None

# ============================================================
# Pipeline de captura (roda em thread separada)
# ============================================================
def _loop_captura(config: ConfigCamera) -> None:
    """Thread principal: câmera + detector aberto + MiDaS + pipeline espacial + Nemotron."""
    import torch

    try:
        require_camera_permission(
            "Centro de Comando — Óculos Assistivos",
            (
                f"Câmera: {config.camera} | YOLO: {config.yolo_model} | "
                f"MiDaS: {config.midas_model} | Nemotron: {estado.nemotron_conectado}"
            ),
        )
    except Exception as exc:
        log(f"Permissão de câmera não concedida: {exc}", "erro")
        estado.camera_ativa = False
        return

    calib = DepthCalibrator()
    pipeline = SpatialPipeline(
        source=f"{config.yolo_model}+{config.midas_model}",
        calibrator=calib,
        alert_config=AlertConfig(min_confidence=config.conf),
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"Dispositivo: {device}")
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
            return
    log(f"Detector ativo: {nome_detector}")
    yolo.to(device)
    dummy = np.zeros((480, 640, 3), dtype=np.uint8)
    _ = yolo(dummy, conf=config.conf, imgsz=config.imgsz, verbose=False)

    log("Carregando MiDaS...")
    midas = torch.hub.load("intel-isl/MiDaS", config.midas_model, trust_repo=True)
    midas.to(device)
    midas.eval()
    midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
    transform = (
        midas_transforms.dpt_transform
        if config.midas_model in {"dpt_large", "dpt_hybrid"}
        else midas_transforms.small_transform
    )
    with torch.no_grad():
        _ = midas(transform(dummy).to(device))

    cap = cv2.VideoCapture(config.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(config.camera)
    if not cap.isOpened():
        log(f"Não foi possível abrir a câmera {config.camera}", "erro")
        estado.camera_ativa = False
        return

    log("Câmera aberta. Iniciando captura...")
    threading.Thread(
        target=estado.vlm.aquecer, daemon=True, name="vlm-prewarm"
    ).start()
    frame_id = 0
    memoria_deteccoes: dict = {}
    start = time.perf_counter()

    try:
        while not estado._stop_event.is_set():
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.01)
                continue

            # Guarda uma cópia limpa (sem anotações) para o VLM sob demanda.
            estado.frame_limpo = frame.copy()
            estado.frame_limpo_ts = time.time()

            ts = time.perf_counter()
            results = yolo(frame, conf=config.conf, imgsz=config.imgsz, verbose=False)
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

            input_batch = transform(frame).to(device)
            with torch.no_grad():
                prediction = midas(input_batch)
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=frame.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze()
            depth = prediction.cpu().numpy()

            result_pipe = pipeline.process_frame(
                frame_id, ts, detections, depth,
                float(depth.min()), float(depth.max()), frame.shape[1],
            )

            # Contexto que o guia usa para "enxergar" o ambiente quando perguntado.
            # Usa memória temporal para não perder objetos detectados em alguns frames.
            obstaculos_estaveis = _atualizar_memoria_deteccoes(
                memoria_deteccoes, result_pipe.obstacles, frame_id, time.monotonic()
            )
            estado.descricao_camera = _descrever_cena(obstaculos_estaveis)
            estado.orientacao_caminho = _descrever_caminho(depth, obstaculos_estaveis)
            estado.camera_frame_ts = time.time()

            # Guarda frame com anotacoes para o video_feed
            annotated = results[0].plot()
            estado.frame_atual = annotated

            # Processa alertas — apenas log, não dispara TTS automaticamente.
            # O guia só fala quando o usuário solicita (apresentação ou pergunta via microfone/texto).
            for ev, msg in result_pipe.alerts:
                adicionar_alerta(msg)

            # Overlay FPS no frame
            elapsed = time.perf_counter() - start
            fps = frame_id / elapsed if elapsed > 0 else 0.0
            cv2.putText(
                annotated,
                f"FPS {fps:.1f} | {result_pipe.map_summary}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
            )
            if result_pipe.alerts:
                cv2.putText(
                    annotated,
                    result_pipe.alerts[-1][1][:80],
                    (10, annotated.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2,
                )
            estado.frame_atual = annotated

            frame_id += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()
        estado.camera_ativa = False
        estado.frame_limpo = None
        estado.orientacao_caminho = None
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
        "<code>/alertas</code>, <code>/logs</code>, "
        "<code>POST /conectar</code>, <code>POST /desconectar</code>, "
        "<code>POST /falar</code>, <code>POST /configurar-camera</code>, "
        "<code>WS /ws/mic</code>.</p>"
        "</body></html>"
    )

@app.get("/status")
def status():
    return JSONResponse({
        "camera_ativa": estado.camera_ativa,
        "nemotron_conectado": estado.nemotron_conectado,
        "voz_falando": estado.voz_falando,
        "ultimo_alerta": estado.ultimo_alerta,
        "total_alertas": len(estado.alertas_recentes),
        "total_logs": len(estado.logs),
    })

@app.get("/video_feed")
def video_feed():
    def gerar():
        while True:
            if estado.frame_atual is not None:
                _, jpeg = cv2.imencode(".jpg", estado.frame_atual, [cv2.IMWRITE_JPEG_QUALITY, 70])
                frame_bytes = jpeg.tobytes()
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")
            else:
                vazio = np.zeros((360, 640, 3), dtype=np.uint8)
                cv2.putText(vazio, "Camera nao iniciada", (200, 180),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (100, 100, 100), 2)
                _, jpeg = cv2.imencode(".jpg", vazio)
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n")
            time.sleep(0.05)
    return StreamingResponse(gerar(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.post("/conectar")
def conectar():
    """Conecta ao Nemotron Voice Agent (agente oficial do projeto)."""
    try:
        if estado.agente and estado.nemotron_conectado:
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
        ok = agente.conectar()
        if not ok:
            estado.nemotron_conectado = False
            return JSONResponse(
                {"ok": False, "erro": "Falha ao conectar Nemotron (veja os logs)"},
                status_code=500,
            )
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
        log("Nemotron desconectado", "ok")
        return JSONResponse({"ok": True, "mensagem": "Nemotron desconectado"})
    except Exception as exc:
        return JSONResponse({"ok": False, "erro": str(exc)}, status_code=500)

@app.post("/falar")
def falar(cmd: ComandoFalar):
    """Envia texto para o Nemotron falar (guia)."""
    if not estado.agente:
        return JSONResponse(
            {"ok": False, "erro": "Nemotron não conectado"}, status_code=400
        )
    if not cmd.texto.strip():
        return JSONResponse({"ok": False, "erro": "Texto vazio"}, status_code=400)
    descricao_vlm = None
    if estado.camera_ativa and _pergunta_visual(cmd.texto):
        descricao_vlm = _consultar_vlm(cmd.texto)
    ok = estado.agente.falar(
        _montar_texto_com_contexto(cmd.texto, descricao_vlm), voice_id=cmd.voice_id
    )
    if not ok:
        log("Nemotron recusou / falhou ao falar", "erro")
        return JSONResponse(
            {"ok": False, "erro": "Nemotron indisponível. Veja os logs do back-end e do contêiner."},
            status_code=502,
        )
    log(f"Nemotron falou: {cmd.texto[:60]}", "voz")
    return JSONResponse({"ok": True, "mensagem": "Texto enviado ao Nemotron"})

@app.post("/apresentacao")
def apresentacao(req: ApresentacaoReq):
    """Pede ao guia a apresentação inicial (fala sob demanda)."""
    if not estado.agente:
        return JSONResponse(
            {"ok": False, "erro": "Nemotron não conectado"}, status_code=400
        )
    texto = (
        "Apresente-se agora ao usuário em português do Brasil, em no máximo três frases. "
        "Diga que você é o Matt, o guia de voz dos óculos assistivos, e que pode ajudar "
        "com orientação, descrição do ambiente e perguntas do dia a dia."
    )
    ok = estado.agente.falar(_montar_texto_com_contexto(texto), voice_id=req.voice_id)
    if not ok:
        log("Falha ao disparar apresentação do guia", "erro")
        return JSONResponse(
            {"ok": False, "erro": "Nemotron indisponível. Veja os logs do back-end e do contêiner."},
            status_code=502,
        )
    log("Apresentação do guia disparada", "voz")
    return JSONResponse({"ok": True, "mensagem": "Apresentação enviada ao Nemotron"})

@app.post("/configurar-camera")
def configurar_camera(cfg: ConfigCamera):
    """Inicia a captura de câmera com YOLOE/MiDaS."""
    if estado.camera_ativa:
        return JSONResponse({"ok": False, "erro": "Câmera já ativa"}, status_code=400)

    estado._stop_event.clear()
    estado.camera_ativa = True
    estado.descricao_camera = None
    estado.orientacao_caminho = None
    estado.camera_frame_ts = 0.0
    estado.frame_limpo = None
    estado.frame_limpo_ts = 0.0

    t = threading.Thread(target=_loop_captura, args=(cfg,), daemon=True)
    estado.captura_thread = t
    t.start()
    log(
        f"Câmera iniciada: índice {cfg.camera}, detector {cfg.yolo_model}, "
        f"MiDaS {cfg.midas_model}",
        "cam",
    )
    return JSONResponse({"ok": True, "mensagem": "Câmera iniciada"})

@app.post("/parar-camera")
def parar_camera():
    estado._stop_event.set()
    estado.camera_ativa = False
    estado.descricao_camera = None
    estado.orientacao_caminho = None
    estado.frame_limpo = None
    estado.frame_limpo_ts = 0.0
    log("Câmera parada pelo usuário", "cam")
    return JSONResponse({"ok": True, "mensagem": "Câmera parada"})

@app.get("/alertas")
def alertas():
    return JSONResponse({"alertas": list(estado.alertas_recentes)})

@app.get("/logs")
def logs():
    return JSONResponse({"logs": list(estado.logs)})



@app.websocket("/ws/mic")
async def microfone_ws(websocket: WebSocket):
    """Microfone do navegador -> transcrição local (faster-whisper, pt-BR).

    Navegador -> servidor:
        {"type":"audio","audio":"<base64 pcm16 mono 16 kHz>"}  (chunk de fala)
        {"type":"commit"}        (fim da fala; transcreve o acumulado)
        {"type":"cancel"}        (descarta o áudio acumulado)
        {"type":"status"}        (pergunta se o modelo já está pronto)

    Servidor -> navegador:
        {"type":"transcript","text":"...","final":true}
        {"type":"status","status":"pronto"|"carregando"|"erro"}
        {"type":"error","error":"..."}
    """
    await websocket.accept()
    buffer = bytearray()
    if not estado.asr.pronto:
        threading.Thread(
            target=estado.asr.aquecer, daemon=True, name="asr-prewarm"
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
                    buffer.extend(base64.b64decode(data.get("audio", "")))
                except Exception:
                    continue
                # Limita a ~20 s: descarta o início mais antigo se estourar.
                limite = 20 * 16000 * 2
                if len(buffer) > limite:
                    del buffer[: len(buffer) - 15 * 16000 * 2]
            elif t in ("commit", "audio_end"):
                if not buffer:
                    await websocket.send_json(
                        {"type": "transcript", "text": "", "final": True}
                    )
                    continue
                pcm = bytes(buffer)
                buffer.clear()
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
                    continue
                dt = time.perf_counter() - t0
                if texto:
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
                    }
                )
            elif t in ("cancel", "reset"):
                buffer.clear()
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
    elif t == "response.done":
        estado.voz_falando = False
        broadcast_evento({"type": "response_done"})
    elif t == "error":
        estado.voz_falando = False
        erro = msg.get("error", msg)
        codigo = erro.get("code") if isinstance(erro, dict) else ""
        texto = erro.get("message") if isinstance(erro, dict) else str(erro)
        broadcast_evento({"type": "error", "error": texto or str(erro), "code": codigo or ""})


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8765, log_level="warning")
