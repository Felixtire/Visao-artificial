"""Tecnologias agregadas de visão e áudio (não substituem o núcleo).

P0 ativo no back-end: qualidade de imagem, RapidOCR, Silero VAD, supressão de
ruído/foco na voz (RNNoise, noisereduce ou DeepFilterNet) e suavização com
supervision.
P1/P2: adaptadores prontos, desligados por padrão, para eventos sonoros,
wake word, verificador CLIP/SigLIP, SAHI, BoxMOT, SpeechBrain, Kokoro e
sherpa-onnx.
"""

from .boxmot_tracking import RastreadorBoxMOT, Trilha
from .config import flag
from .denoise import ResultadoDenoise, SupressorRuido, backend_denoise
from .eventos_sonoros import (
    ClassificadorEventosSonoros,
    EventoSonoro,
    descrever_eventos_pt,
    mapear_evento,
)
from .kws_sherpa import DeteccaoKWS, DetectorKWS
from .locutor import ResultadoLocutor, VerificadorLocutor
from .ocr import LeitorOCR, LinhaOCR, ResultadoOCR, texto_para_fala
from .qualidade import QualidadeImagem, avaliar_qualidade, descrever_qualidade_pt
from .sahi_sliced import DeteccaoFatiada, detectar_fatiado, sahi_disponivel
from .status import status_agregados
from .suavizacao import SuavizadorDeteccoes
from .tts_kokoro import ResultadoTTS, SintetizadorKokoro, para_pcm16
from .vad import DetectorVAD, ResultadoVAD
from .verificador_visual import (
    ResultadoVerificacao,
    VerificadorVisual,
    recortar_regiao,
)
from .wakeword import DeteccaoAtivacao, DetectorPalavraAtivacao

__all__ = [
    "ClassificadorEventosSonoros",
    "DeteccaoAtivacao",
    "DeteccaoFatiada",
    "DeteccaoKWS",
    "DetectorKWS",
    "DetectorPalavraAtivacao",
    "DetectorVAD",
    "EventoSonoro",
    "LeitorOCR",
    "LinhaOCR",
    "QualidadeImagem",
    "RastreadorBoxMOT",
    "ResultadoDenoise",
    "ResultadoLocutor",
    "ResultadoOCR",
    "ResultadoTTS",
    "ResultadoVAD",
    "ResultadoVerificacao",
    "SintetizadorKokoro",
    "SupressorRuido",
    "SuavizadorDeteccoes",
    "Trilha",
    "VerificadorLocutor",
    "VerificadorVisual",
    "avaliar_qualidade",
    "backend_denoise",
    "descrever_eventos_pt",
    "descrever_qualidade_pt",
    "detectar_fatiado",
    "flag",
    "mapear_evento",
    "para_pcm16",
    "recortar_regiao",
    "sahi_disponivel",
    "status_agregados",
    "texto_para_fala",
]
