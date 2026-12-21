"""Abstração comum das fontes de profundidade monocular.

Convenção única do pacote `depth`:

    valores MAIORES = objetos MAIS LONGE

`depth_rel` é normalizado em 0..1 (0 = mais perto, 1 = mais longe). Quando
`is_metric=True`, `depth_m` traz distância aproximada em metros (também maior =
mais longe). A escala métrica de modelos monoculares é uma estimativa: nunca
deve ser apresentada como medida exata nem como garantia de segurança.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np


def normalizar_profundidade(mapa: np.ndarray) -> np.ndarray:
    """Normaliza um mapa (maior = mais longe) para 0..1 usando percentis 2/98.

    Percentis em vez de mínimo/máximo evitam que um pixel isolado (ruído,
    reflexo, borda) comprima toda a faixa útil do mapa. Mapa constante ou
    vazio devolve zeros (sem contraste de profundidade).
    """
    arr = np.asarray(mapa, dtype=np.float32)
    if arr.size == 0:
        return arr.astype(np.float32, copy=False)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    lo, hi = np.percentile(arr, [2.0, 98.0])
    span = float(hi - lo)
    if span <= 1e-6:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip((arr - float(lo)) / span, 0.0, 1.0).astype(np.float32)


@dataclass
class DepthFrame:
    """Resultado de uma inferência de profundidade para um frame BGR.

    `depth_rel`: float32 [H, W] em 0..1, maior = mais longe.
    `depth_m`: float32 [H, W] em metros aproximados (somente se `is_metric`).
    """

    depth_rel: np.ndarray
    is_metric: bool = False
    depth_m: np.ndarray | None = None
    source: str = "desconhecida"
    timestamp: float = 0.0
    infer_ms: float = 0.0
    confidence: float = 1.0

    def __post_init__(self) -> None:
        self.depth_rel = np.asarray(self.depth_rel, dtype=np.float32)
        if self.is_metric:
            if self.depth_m is None:
                raise ValueError("DepthFrame métrico exige depth_m")
            self.depth_m = np.asarray(self.depth_m, dtype=np.float32)
            if self.depth_m.shape != self.depth_rel.shape:
                raise ValueError(
                    "depth_m e depth_rel devem ter o mesmo formato "
                    f"({self.depth_m.shape} != {self.depth_rel.shape})"
                )
        else:
            # Mantém a invariante: sem escala métrica confiável, sem metros.
            self.depth_m = None

    @property
    def shape(self) -> tuple[int, ...]:
        return self.depth_rel.shape

    @property
    def height(self) -> int:
        return int(self.depth_rel.shape[0])

    @property
    def width(self) -> int:
        return int(self.depth_rel.shape[1])

    def para_mapa_inverso_legado(self) -> np.ndarray:
        """Converte para a convenção legada do `spatial` (maior = mais perto).

        A transição da Etapa 1 mantém o `SpatialPipeline`/`_ocupacao_zonas_caminho`
        atuais sem alteração de significado. Na Etapa 2 o pipeline espacial passa
        a consumir `DepthFrame` diretamente e este adaptador pode ser removido.
        """
        rel = np.clip(self.depth_rel, 0.0, 1.0)
        return (1.0 - rel).astype(np.float32)


@runtime_checkable
class DepthSource(Protocol):
    """Interface de uma fonte de profundidade (modelo local)."""

    nome: str
    metrico: bool

    def carregar(self) -> None:
        """Carrega os pesos do modelo (idempotente)."""
        ...

    def aquecer(self) -> None:
        """Carrega o modelo e executa uma inferência dummy (idempotente)."""
        ...

    def ler(self, frame_bgr: np.ndarray, timestamp: float = 0.0) -> DepthFrame:
        """Retorna o DepthFrame do frame BGR (convenção: maior = mais longe)."""
        ...


def montar_depth_frame(
    mapa: np.ndarray,
    *,
    is_metric: bool,
    source: str,
    timestamp: float = 0.0,
    infer_ms: float = 0.0,
    confidence: float = 1.0,
) -> DepthFrame:
    """Monta um DepthFrame a partir de um mapa já na convenção canônica.

    `mapa`: float [H, W] onde maior = mais longe (distância relativa ou metros).
    Para modelos métricos, valores não positivos/NaN são descartados e o piso
    fica em 1 mm para evitar divisões por zero em etapas posteriores.
    """
    arr = np.asarray(mapa, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if is_metric:
        metros = np.clip(arr, 1e-3, None).astype(np.float32)
        return DepthFrame(
            depth_rel=normalizar_profundidade(metros),
            is_metric=True,
            depth_m=metros,
            source=source,
            timestamp=timestamp,
            infer_ms=infer_ms,
            confidence=confidence,
        )
    return DepthFrame(
        depth_rel=normalizar_profundidade(arr),
        is_metric=False,
        source=source,
        timestamp=timestamp,
        infer_ms=infer_ms,
        confidence=confidence,
    )


def resolver_device(device: str | None = None) -> str:
    """Resolve 'auto' | 'cuda' | 'cuda:N' | 'cpu' para um device do PyTorch."""
    pref = (device or os.environ.get("OCULOS_DEPTH_DEVICE") or "auto").strip().lower()
    if pref == "cpu":
        return "cpu"
    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
    except Exception:
        cuda_ok = False
    if pref == "auto":
        return "cuda" if cuda_ok else "cpu"
    if pref.startswith("cuda"):
        if not cuda_ok:
            raise RuntimeError(f"device '{pref}' solicitado, mas CUDA não está disponível")
        return pref
    return pref
