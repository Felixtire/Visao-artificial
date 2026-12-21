"""Autoescala opcional de profundidade relativa para metros aproximados.

Modelos relativos (MiDaS, Depth Anything V2 Small relativo) não têm escala
métrica. Este módulo estima um fator global usando:
- alturas conhecidas de objetos detectados (pessoa 1,70 m; porta 2,05 m;
  cadeira 0,90 m; mesa 0,75 m);
- altura da câmera (~1,5 m) via plano do chão na nuvem pseudo-métrica.

A estimativa é robusta (mediana + clamp de 0,4× a 2,5× em torno da mediana) e
só converte para `is_metric=True` quando há confiança mínima e pelo menos duas
propostas consistentes. A conversão sempre é registrada em log. Mesmo assim, a
escala é aproximada: não é medida com fita nem garantia de segurança.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from .base import DepthFrame, montar_depth_frame
from .geometry import estimar_plano_chao, nuvem_de_pontos
from .intrinsics import CameraIntrinsics

logger = logging.getLogger("depth.scale")

ALTURAS_CONHECIDAS_M: dict[str, float] = {
    "person": 1.70,
    "door": 2.05,
    "chair": 0.90,
    "dining table": 0.75,
    "table": 0.75,
}
ALTURA_CAMERA_PADRAO_M = 1.5
CLAMP_MIN = 0.4  # 1 / 2.5
CLAMP_MAX = 2.5
CONFIANCA_MINIMA_PADRAO = 0.60
FATOR_MIN = 0.1
FATOR_MAX = 100.0


@dataclass
class ScaleEstimate:
    fator: float | None
    confianca: float
    aplicar: bool
    n_propostas: int
    propostas: list[dict] = field(default_factory=list)
    motivo: str = ""

    def to_dict(self) -> dict:
        return {
            "fator": round(float(self.fator), 3) if self.fator is not None else None,
            "confianca": round(float(self.confianca), 3),
            "aplicar": bool(self.aplicar),
            "n_propostas": int(self.n_propostas),
            "propostas": self.propostas,
            "motivo": self.motivo,
        }


def _mediana_caixa(mapa: np.ndarray, det) -> float:
    h, w = mapa.shape[:2]
    x1 = int(max(0, min(w, getattr(det, "x1", 0.0))))
    x2 = int(max(0, min(w, getattr(det, "x2", 0.0))))
    y1 = int(max(0, min(h, getattr(det, "y1", 0.0))))
    y2 = int(max(0, min(h, getattr(det, "y2", 0.0))))
    if x2 <= x1 or y2 <= y1:
        return float(np.median(mapa)) if mapa.size else 0.0
    # Miolo central (50%) para reduzir fundo/bordas na caixa.
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    hw, hh = (x2 - x1) * 0.25, (y2 - y1) * 0.25
    xa = int(max(x1, round(cx - hw)))
    xb = int(min(x2, round(cx + hw)))
    ya = int(max(y1, round(cy - hh)))
    yb = int(min(y2, round(cy + hh)))
    if xb <= xa or yb <= ya:
        xa, xb, ya, yb = x1, x2, y1, y2
    return float(np.median(mapa[ya:yb, xa:xb]))


def estimar_escala_relativa(
    depth_rel: np.ndarray,
    intrinsics: CameraIntrinsics,
    deteccoes: list,
    *,
    altura_camera_m: float = ALTURA_CAMERA_PADRAO_M,
    confianca_minima: float = CONFIANCA_MINIMA_PADRAO,
    min_propostas: int = 2,
) -> ScaleEstimate:
    """Estima fator (metros por unidade de `depth_rel`) com propostas robustas."""
    mapa = np.asarray(depth_rel, dtype=np.float32)
    propostas: list[dict] = []
    if mapa.ndim != 2 or mapa.size == 0:
        return ScaleEstimate(
            fator=None,
            confianca=0.0,
            aplicar=False,
            n_propostas=0,
            motivo="mapa de profundidade vazio",
        )
    h, w = mapa.shape
    intr = intrinsics.escalar_para(w, h) if (
        intrinsics.width != w or intrinsics.height != h
    ) else intrinsics
    fy = float(intr.fy)
    for det in deteccoes or []:
        classe = str(getattr(det, "class_name", "")).strip().lower()
        if classe not in ALTURAS_CONHECIDAS_M:
            continue
        altura_m = ALTURAS_CONHECIDAS_M[classe]
        h_px = float(getattr(det, "y2", 0.0) - getattr(det, "y1", 0.0))
        if h_px < 10.0:
            continue
        r = _mediana_caixa(mapa, det)
        if not np.isfinite(r) or r < 0.02:
            continue
        fator = altura_m * fy / (h_px * r)
        if not (FATOR_MIN <= fator <= FATOR_MAX):
            continue
        propostas.append(
            {
                "fonte": f"objeto:{classe}",
                "fator": round(float(fator), 4),
                "altura_m": altura_m,
                "bbox_h_px": round(h_px, 1),
                "depth_rel": round(float(r), 4),
            }
        )

    # Proposta pela altura da câmera via plano do chão (pseudo-unidades).
    try:
        nuvem = nuvem_de_pontos(mapa, intr, min_m=0.02, max_m=1.0)
        plano = estimar_plano_chao(
            nuvem.points,
            threshold_m=0.01,
            altura_min_m=0.05,
            altura_max_m=1.5,
            iteracoes=120,
            min_inliers_ratio=0.05,
        )
        if plano is not None and plano.camera_height_m > 1e-4:
            fator = altura_camera_m / float(plano.camera_height_m)
            if FATOR_MIN <= fator <= FATOR_MAX:
                propostas.append(
                    {
                        "fonte": "chao:altura_camera",
                        "fator": round(float(fator), 4),
                        "altura_camera_m": float(altura_camera_m),
                        "altura_camera_pseudo": round(
                            float(plano.camera_height_m), 4
                        ),
                        "inlier_ratio": round(float(plano.inlier_ratio), 3),
                    }
                )
    except Exception as exc:  # pragma: no cover - defensivo
        logger.debug("Proposta de escala pelo chão falhou: %s", exc)

    if not propostas:
        return ScaleEstimate(
            fator=None,
            confianca=0.0,
            aplicar=False,
            n_propostas=0,
            motivo=(
                "sem propostas de escala (necessário objeto de altura conhecida "
                "ou chão visível)"
            ),
        )

    fatores = [float(p["fator"]) for p in propostas]
    mediana = float(np.median(fatores))
    lim_lo = mediana * CLAMP_MIN
    lim_hi = mediana * CLAMP_MAX
    mantidos = [f for f in fatores if lim_lo <= f <= lim_hi]
    if not mantidos:
        return ScaleEstimate(
            fator=None,
            confianca=0.0,
            aplicar=False,
            n_propostas=len(propostas),
            propostas=propostas,
            motivo="propostas inconsistentes após clamp 0,4×–2,5×",
        )
    fator = float(np.median(mantidos))
    if not np.isfinite(fator) or fator <= 0.0:
        return ScaleEstimate(
            fator=None,
            confianca=0.0,
            aplicar=False,
            n_propostas=len(mantidos),
            propostas=propostas,
            motivo="fator inválido",
        )
    concordes = sum(1 for f in mantidos if abs(f - fator) <= 0.25 * fator)
    acordo = concordes / float(len(mantidos))
    confianca = min(1.0, (len(mantidos) / 3.0) * acordo)
    aplicar = bool(
        confianca >= confianca_minima
        and len(mantidos) >= min_propostas
        and FATOR_MIN <= fator <= FATOR_MAX
    )
    if aplicar:
        motivo = (
            f"escala consistente com {len(mantidos)} proposta(s) "
            f"(acordo {acordo:.0%}, confiança {confianca:.2f})"
        )
    else:
        motivo = (
            f"confiança insuficiente ({confianca:.2f} < {confianca_minima:.2f} "
            f"ou {len(mantidos)} proposta(s) < {min_propostas})"
        )
    return ScaleEstimate(
        fator=float(fator),
        confianca=float(confianca),
        aplicar=aplicar,
        n_propostas=len(mantidos),
        propostas=propostas,
        motivo=motivo,
    )


def converter_para_metrico(
    depth_rel: np.ndarray,
    estimativa: ScaleEstimate,
    *,
    intrinsics: CameraIntrinsics | None = None,
    source: str = "relativo_autoescalado",
    timestamp: float = 0.0,
    infer_ms: float = 0.0,
    log: logging.Logger | None = None,
) -> DepthFrame | None:
    """Converte mapa relativo em DepthFrame métrico se a estimativa permitir."""
    if not estimativa.aplicar or estimativa.fator is None:
        return None
    metros = np.asarray(depth_rel, dtype=np.float32) * float(estimativa.fator)
    frame = montar_depth_frame(
        metros,
        is_metric=True,
        source=f"{source}:autoescala",
        timestamp=timestamp,
        infer_ms=infer_ms,
        confidence=float(estimativa.confianca),
    )
    (log or logger).info(
        "Autoescala relativa aplicada (%s): fator=%.3f m/unid, confiança=%.2f, "
        "propostas=%d; escala aproximada, não é medição exata.",
        source,
        estimativa.fator,
        estimativa.confianca,
        len(estimativa.propostas),
    )
    return frame
