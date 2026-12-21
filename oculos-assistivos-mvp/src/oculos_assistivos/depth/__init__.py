"""Camada de profundidade monocular — Etapas 1–3 do plano de profundidade 3D.

Centraliza as fontes de profundidade (MiDaS, Depth Anything V2) atrás de uma
abstração única (`DepthSource`) com convenção canônica:

    valores MAIORES = MAIS LONGE

- `DepthFrame.depth_rel`: mapa normalizado 0..1 (0 = mais perto, 1 = mais longe).
- `DepthFrame.depth_m`: metros aproximados (quando `is_metric=True`).

MiDaS e o modelo Depth Anything V2 relativo devolvem profundidade inversa
(disparidade: maior = mais perto); o wrapper converte para a convenção canônica.
O modelo Depth Anything V2 Metric devolve distância em metros (maior = mais
longe) e é marcado com `is_metric=True` — escala aproximada, não medida.

Módulos de apoio:
- `intrinsics`: intrínsecos da câmera (FOV padrão 65° ou calibração por xadrez);
- `geometry`: retroprojeção 3D, plano do chão (RANSAC), grade 3×4×3 e degrau;
- `scale`: autoescala opcional de mapas relativos com priors de altura;
- `motion`: fluxo óptico, looming, velocidade de aproximação e filtro temporal.
"""

from .base import (
    DepthFrame,
    DepthSource,
    montar_depth_frame,
    normalizar_profundidade,
    resolver_device,
)
from .depth_anything_source import DepthAnythingSource
from .factory import (
    MODELO_PADRAO,
    MODELOS_DEPTH,
    criar_depth_source,
    normalizar_nome_modelo,
    resolver_nome_modelo,
)
from .geometry import (
    ALTURA_CAMERA_FALLBACK_M,
    FAIXAS_ALTURA,
    FAIXAS_DISTANCIA,
    PROFUNDIDADE_MAX_M,
    PROFUNDIDADE_MIN_M,
    ZONAS,
    CelulaGrade3D,
    FloorPlane,
    GeometryAnalysis,
    GradeOcupacao3D,
    PointCloud,
    StepAnomaly,
    analisar_geometria,
    detectar_degrau_experimental,
    estimar_plano_chao,
    nuvem_de_pontos,
)
from .intrinsics import (
    CAMINHO_CALIBRACAO_PADRAO,
    FOV_H_PADRAO_GRAUS,
    CameraIntrinsics,
)
from .midas_source import MiDaSSource
from .motion import (
    MotionAnalyzer,
    MotionInfo,
    TemporalDepthFilter,
    calcular_looming,
)
from .scale import (
    ALTURAS_CONHECIDAS_M,
    ScaleEstimate,
    converter_para_metrico,
    estimar_escala_relativa,
)

__all__ = [
    "ALTURAS_CONHECIDAS_M",
    "ALTURA_CAMERA_FALLBACK_M",
    "CAMINHO_CALIBRACAO_PADRAO",
    "CelulaGrade3D",
    "CameraIntrinsics",
    "DepthAnythingSource",
    "DepthFrame",
    "DepthSource",
    "FAIXAS_ALTURA",
    "FAIXAS_DISTANCIA",
    "FOV_H_PADRAO_GRAUS",
    "FloorPlane",
    "GeometryAnalysis",
    "GradeOcupacao3D",
    "MODELOS_DEPTH",
    "MODELO_PADRAO",
    "MiDaSSource",
    "MotionAnalyzer",
    "MotionInfo",
    "PROFUNDIDADE_MAX_M",
    "PROFUNDIDADE_MIN_M",
    "PointCloud",
    "ScaleEstimate",
    "StepAnomaly",
    "TemporalDepthFilter",
    "ZONAS",
    "analisar_geometria",
    "calcular_looming",
    "converter_para_metrico",
    "criar_depth_source",
    "detectar_degrau_experimental",
    "estimar_escala_relativa",
    "estimar_plano_chao",
    "montar_depth_frame",
    "normalizar_nome_modelo",
    "normalizar_profundidade",
    "nuvem_de_pontos",
    "resolver_device",
    "resolver_nome_modelo",
]
