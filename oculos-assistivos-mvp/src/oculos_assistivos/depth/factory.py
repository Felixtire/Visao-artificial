"""Fábrica de fontes de profundidade com fallback automático para MiDaS.

Nomes aceitos (case-insensitive; `MiDaS_small` e nomes de repositório também):
- `midas_small` (default/fallback)
- `dav2_small` (Depth Anything V2 Small relativo, Apache-2.0)
- `dav2_metric_indoor_small` (metros aproximados, ambientes internos)
- `dav2_metric_outdoor_small` (metros aproximados, ambientes externos)

Configuração por ambiente:
- `OCULOS_DEPTH_MODEL` (padrão: dav2_small; use midas_small para o baseline)
- `OCULOS_DEPTH_DEVICE` = auto | cuda | cpu (padrão: auto)
"""

from __future__ import annotations

import logging
import os

from .base import DepthSource
from .depth_anything_source import DepthAnythingSource
from .midas_source import MiDaSSource

logger = logging.getLogger("depth.factory")

MODELOS_DEPTH: dict[str, dict] = {
    "midas_small": {
        "repo": None,
        "modelo_midas": "MiDaS_small",
        "metrico": False,
    },
    "dav2_small": {
        "repo": "depth-anything/Depth-Anything-V2-Small-hf",
        "metrico": False,
    },
    "dav2_metric_indoor_small": {
        "repo": "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
        "metrico": True,
    },
    "dav2_metric_outdoor_small": {
        "repo": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",
        "metrico": True,
    },
}

_ALIASES: dict[str, str] = {
    "midas": "midas_small",
    "midas_small": "midas_small",
    "midas-small": "midas_small",
    "midassmall": "midas_small",
    "dav2": "dav2_small",
    "dav2_small": "dav2_small",
    "dav2-small": "dav2_small",
    "depth_anything_v2_small": "dav2_small",
    "depth-anything-v2-small": "dav2_small",
    "depth-anything-v2-small-hf": "dav2_small",
    "dav2_metric_indoor_small": "dav2_metric_indoor_small",
    "dav2-metric-indoor-small": "dav2_metric_indoor_small",
    "dav2_metric_indoor": "dav2_metric_indoor_small",
    "depth_anything_v2_metric_indoor_small": "dav2_metric_indoor_small",
    "depth-anything-v2-metric-indoor-small": "dav2_metric_indoor_small",
    "depth-anything-v2-metric-indoor-small-hf": "dav2_metric_indoor_small",
    "dav2_metric_outdoor_small": "dav2_metric_outdoor_small",
    "dav2-metric-outdoor-small": "dav2_metric_outdoor_small",
    "dav2_metric_outdoor": "dav2_metric_outdoor_small",
    "depth_anything_v2_metric_outdoor_small": "dav2_metric_outdoor_small",
    "depth-anything-v2-metric-outdoor-small": "dav2_metric_outdoor_small",
    "depth-anything-v2-metric-outdoor-small-hf": "dav2_metric_outdoor_small",
}


MODELO_PADRAO = "dav2_small"


def normalizar_nome_modelo(nome: str | None) -> str:
    """Normaliza alias/nome de repositório para uma chave de `MODELOS_DEPTH`."""
    bruto = (nome or "").strip()
    if not bruto:
        return MODELO_PADRAO
    chave = bruto.lower().rstrip("/")
    if chave.startswith("depth-anything/"):
        chave = chave.split("/", 1)[1]
    # Também aceita o nome curto do repo sem sufixo -hf.
    candidatos = [
        chave,
        chave.replace("-hf", ""),
        chave.replace("_", "-"),
        chave.replace("-", "_"),
    ]
    for c in candidatos:
        if c in _ALIASES:
            return _ALIASES[c]
        chave2 = c.replace("-", "_")
        if chave2 in _ALIASES:
            return _ALIASES[chave2]
    raise ValueError(
        f"Modelo de profundidade desconhecido: {nome!r}. "
        f"Opções: {', '.join(MODELOS_DEPTH)}"
    )


def resolver_nome_modelo(
    depth_model: str | None = None,
    midas_model: str | None = None,
) -> str:
    """Resolve o modelo efetivo entre config explícita, legado e ambiente.

    - `depth_model` explícito vence;
    - `midas_model` (campo legado do HTML) mapeia para `midas_small`;
    - senão usa `OCULOS_DEPTH_MODEL` (ou `dav2_small`).
    """
    if depth_model:
        return normalizar_nome_modelo(depth_model)
    if midas_model:
        return normalizar_nome_modelo(midas_model)
    return normalizar_nome_modelo(os.environ.get("OCULOS_DEPTH_MODEL", MODELO_PADRAO))


def _instanciar_modelo(
    chave: str, device: str | None
) -> DepthSource:
    spec = MODELOS_DEPTH[chave]
    if spec["repo"] is None:
        return MiDaSSource(model_name=spec["modelo_midas"], device=device)
    return DepthAnythingSource(
        spec["repo"],
        nome=chave,
        metrico=bool(spec["metrico"]),
        device=device,
    )


def criar_depth_source(
    nome: str | None = None,
    device: str | None = None,
    *,
    permitir_fallback: bool = True,
    aquecer: bool = False,
) -> DepthSource:
    """Cria e carrega uma fonte de profundidade.

    Se o modelo pedido falhar (sem internet para baixar pesos, transformers
    ausente, CUDA OOM no warmup etc.) e `permitir_fallback=True`, registra o
    erro e devolve o MiDaS local (`midas_small`). Se o próprio MiDaS falhar,
    propaga a exceção.
    """
    chave = normalizar_nome_modelo(
        nome or os.environ.get("OCULOS_DEPTH_MODEL", MODELO_PADRAO)
    )
    device_efetivo = device or os.environ.get("OCULOS_DEPTH_DEVICE", "auto")
    try:
        fonte = _instanciar_modelo(chave, device_efetivo)
        fonte.carregar()
        if aquecer:
            fonte.aquecer()
        return fonte
    except Exception as exc:
        if chave == "midas_small" or not permitir_fallback:
            raise
        logger.warning(
            "Falha ao carregar modelo de profundidade %s (%s: %s); "
            "usando fallback midas_small.",
            chave,
            type(exc).__name__,
            exc,
        )
        fonte = MiDaSSource(model_name="MiDaS_small", device=device_efetivo)
        fonte.carregar()
        if aquecer:
            fonte.aquecer()
        return fonte
