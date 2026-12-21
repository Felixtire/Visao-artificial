"""Movimento grátis via fluxo óptico + consistência temporal (Etapa 3).

- Fluxo óptico Farneback em resolução reduzida (160×120) entre frames
  consecutivos;
- looming (expansão radial normalizada): valores positivos indicam que a cena
  está "abrindo" na imagem, pista de aproximação/aproximação da câmera;
- direção global aproximada do fluxo (pan/deslocamento lateral);
- velocidade de aproximação aproximada `dm/dt` (com EMA) quando a profundidade
  é métrica; em modo relativo usa taxa de variação de `depth_rel` (sem metros);
- `TemporalDepthFilter`: suavização EMA do mapa de profundidade para reduzir
  oscilação de modelos monoculares (consistência temporal simples).

Tudo é pista aproximada — não é odometria nem garantia de segurança.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .base import DepthFrame, montar_depth_frame

TAMANHO_ANALISE = (160, 120)  # (largura, altura) para fluxo óptico


def _fluxo_farneback(anterior: np.ndarray, atual: np.ndarray) -> np.ndarray:
    return cv2.calcOpticalFlowFarneback(
        anterior,
        atual,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0,
    )


def calcular_looming(flow: np.ndarray) -> float:
    """Expansão radial normalizada mediana do campo de fluxo (1/quadro).

    Fluxo radial para fora (cena expandindo = câmera se aproximando) dá valor
    positivo; contração dá negativo; translação lateral pura fica perto de 0.
    """
    arr = np.asarray(flow, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] != 2 or arr.shape[0] < 3 or arr.shape[1] < 3:
        return 0.0
    h, w = arr.shape[:2]
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    rx = (xs - (w - 1) / 2.0) / max(w / 2.0, 1.0)
    ry = (ys - (h - 1) / 2.0) / max(h / 2.0, 1.0)
    r2 = rx * rx + ry * ry
    r = np.sqrt(r2)
    mask = (r >= 0.15) & (r <= 0.95)
    if not np.any(mask):
        return 0.0
    fnx = arr[..., 0] / max(w / 2.0, 1.0)
    fny = arr[..., 1] / max(h / 2.0, 1.0)
    radial = (fnx * rx + fny * ry) / np.maximum(r2, 1e-6)
    valor = float(np.median(radial[mask]))
    return valor if math.isfinite(valor) else 0.0


@dataclass
class MotionInfo:
    timestamp: float
    flow_dx: float  # px/quadro na resolução de análise (positivo = direita)
    flow_dy: float  # px/quadro (positivo = baixo)
    flow_magnitude: float
    looming: float  # expansão radial normalizada (positivo = expandindo)
    approaching: bool
    approach_speed_mps: float | None  # >0 = distância diminuindo (m/s, aprox.)
    approach_rate_rel_s: float | None  # >0 = ficando mais perto (unid./s)
    central_depth_m: float | None
    central_depth_rel: float | None
    depth_is_metric: bool
    source: str
    confiavel: bool

    def to_dict(self) -> dict:
        return {
            "approaching": bool(self.approaching),
            "approach_speed_mps": (
                round(float(self.approach_speed_mps), 3)
                if self.approach_speed_mps is not None
                else None
            ),
            "approach_rate_rel_s": (
                round(float(self.approach_rate_rel_s), 3)
                if self.approach_rate_rel_s is not None
                else None
            ),
            "looming": round(float(self.looming), 4),
            "flow_dx": round(float(self.flow_dx), 2),
            "flow_dy": round(float(self.flow_dy), 2),
            "flow_magnitude": round(float(self.flow_magnitude), 2),
            "central_depth_m": (
                round(float(self.central_depth_m), 2)
                if self.central_depth_m is not None
                else None
            ),
            "central_depth_rel": (
                round(float(self.central_depth_rel), 3)
                if self.central_depth_rel is not None
                else None
            ),
            "depth_is_metric": bool(self.depth_is_metric),
            "source": self.source,
            "confiavel": bool(self.confiavel),
            "timestamp": round(float(self.timestamp), 3),
        }


class MotionAnalyzer:
    """Estima looming, fluxo global e aproximação aproximada entre frames."""

    def __init__(
        self,
        *,
        tamanho_analise: tuple[int, int] = TAMANHO_ANALISE,
        alpha_velocidade: float = 0.35,
        alpha_distancia: float = 0.35,
        limiar_looming: float = 0.005,
        limiar_velocidade_mps: float = 0.05,
        limiar_tendencia_rel_s: float = 0.02,
    ) -> None:
        self.tamanho_analise = (
            int(tamanho_analise[0]),
            int(tamanho_analise[1]),
        )
        self.alpha_velocidade = float(alpha_velocidade)
        self.alpha_distancia = float(alpha_distancia)
        self.limiar_looming = float(limiar_looming)
        self.limiar_velocidade_mps = float(limiar_velocidade_mps)
        self.limiar_tendencia_rel_s = float(limiar_tendencia_rel_s)
        self.reset()

    def reset(self) -> None:
        self._anterior_cinza: np.ndarray | None = None
        self._anterior_ts: float | None = None
        self._anterior_source: str | None = None
        self._anterior_central_m: float | None = None
        self._anterior_central_rel: float | None = None
        self._ema_speed_mps: float | None = None
        self._ema_rate_rel: float | None = None
        self._ema_dist_m: float | None = None
        self._ema_dist_rel: float | None = None

    def _cinza(self, frame_bgr: np.ndarray) -> np.ndarray:
        w, h = self.tamanho_analise
        pequeno = cv2.resize(frame_bgr, (w, h), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(pequeno, cv2.COLOR_BGR2GRAY)

    def processar(
        self,
        frame_bgr: np.ndarray | None,
        depth_frame: DepthFrame,
        timestamp: float | None = None,
    ) -> MotionInfo:
        ts = float(depth_frame.timestamp if timestamp is None else timestamp)
        is_metric = bool(depth_frame.is_metric and depth_frame.depth_m is not None)
        fonte = depth_frame.source

        # Mediana da região central do mapa (30–80% altura, 30–70% largura).
        rel = depth_frame.depth_rel
        mapa = depth_frame.depth_m if is_metric else rel
        central_m: float | None = None
        central_rel: float | None = None
        if mapa is not None and mapa.size:
            h, w = mapa.shape[:2]
            y0, y1 = int(h * 0.30), max(int(h * 0.80), int(h * 0.30) + 1)
            x0, x1 = int(w * 0.30), max(int(w * 0.70), int(w * 0.30) + 1)
            recorte = mapa[y0:y1, x0:x1]
            if recorte.size:
                med = float(np.median(recorte))
                if is_metric:
                    central_m = med
                else:
                    central_rel = med
            if rel.size:
                rec_rel = rel[y0:y1, x0:x1]
                if rec_rel.size:
                    central_rel = float(np.median(rec_rel))

        if self._anterior_source != fonte:
            # Troca de modelo invalida histórico de velocidade/distância.
            self._anterior_central_m = None
            self._anterior_central_rel = None
            self._ema_speed_mps = None
            self._ema_rate_rel = None
            self._ema_dist_m = None
            self._ema_dist_rel = None

        flow = None
        cinza = None
        if frame_bgr is not None and getattr(frame_bgr, "size", 0) > 0:
            try:
                cinza = self._cinza(frame_bgr)
                if (
                    self._anterior_cinza is not None
                    and self._anterior_cinza.shape == cinza.shape
                ):
                    flow = _fluxo_farneback(self._anterior_cinza, cinza)
            except Exception:
                flow = None

        if flow is not None:
            flow_dx = float(np.mean(flow[..., 0]))
            flow_dy = float(np.mean(flow[..., 1]))
            flow_mag = float(np.mean(np.hypot(flow[..., 0], flow[..., 1])))
            looming = calcular_looming(flow)
        else:
            flow_dx = flow_dy = flow_mag = looming = 0.0

        dt = None
        if self._anterior_ts is not None:
            passo = ts - self._anterior_ts
            if 0.0 < passo <= 2.0:
                dt = passo

        velocidade_mps: float | None = None
        taxa_rel: float | None = None
        if dt is not None:
            if (
                is_metric
                and central_m is not None
                and self._anterior_central_m is not None
            ):
                instantanea = (self._anterior_central_m - central_m) / dt
                self._ema_speed_mps = (
                    instantanea
                    if self._ema_speed_mps is None
                    else self.alpha_velocidade * instantanea
                    + (1.0 - self.alpha_velocidade) * self._ema_speed_mps
                )
                velocidade_mps = self._ema_speed_mps
            if central_rel is not None and self._anterior_central_rel is not None:
                inst_rel = (self._anterior_central_rel - central_rel) / dt
                self._ema_rate_rel = (
                    inst_rel
                    if self._ema_rate_rel is None
                    else self.alpha_velocidade * inst_rel
                    + (1.0 - self.alpha_velocidade) * self._ema_rate_rel
                )
                taxa_rel = self._ema_rate_rel

        if central_m is not None:
            self._ema_dist_m = (
                central_m
                if self._ema_dist_m is None
                else self.alpha_distancia * central_m
                + (1.0 - self.alpha_distancia) * self._ema_dist_m
            )
        if central_rel is not None:
            self._ema_dist_rel = (
                central_rel
                if self._ema_dist_rel is None
                else self.alpha_distancia * central_rel
                + (1.0 - self.alpha_distancia) * self._ema_dist_rel
            )

        por_looming = bool(looming > self.limiar_looming)
        por_velocidade = bool(
            (velocidade_mps is not None and velocidade_mps > self.limiar_velocidade_mps)
            or (taxa_rel is not None and taxa_rel > self.limiar_tendencia_rel_s)
        )
        aproximando = bool(por_looming or por_velocidade)
        confiavel = bool(flow is not None and (mapa is not None and mapa.size > 0))

        info = MotionInfo(
            timestamp=ts,
            flow_dx=flow_dx,
            flow_dy=flow_dy,
            flow_magnitude=flow_mag,
            looming=looming,
            approaching=aproximando,
            approach_speed_mps=velocidade_mps,
            approach_rate_rel_s=taxa_rel,
            central_depth_m=central_m,
            central_depth_rel=central_rel,
            depth_is_metric=is_metric,
            source=fonte,
            confiavel=confiavel,
        )

        # Atualiza histórico.
        self._anterior_cinza = cinza
        self._anterior_ts = ts
        self._anterior_source = fonte
        self._anterior_central_m = central_m if is_metric else None
        self._anterior_central_rel = central_rel
        return info


class TemporalDepthFilter:
    """Suavização EMA simples do mapa de profundidade entre frames.

    Mantém invariantes de `DepthFrame` (métrica recalcula `depth_rel` a partir
    dos metros suavizados). Reseta automaticamente quando muda fonte, formato
    ou modo relativo/métrico.
    """

    def __init__(self, alpha: float = 0.6) -> None:
        if not (0.0 < alpha <= 1.0):
            raise ValueError("alpha deve estar em (0, 1]")
        self.alpha = float(alpha)
        self._anterior: DepthFrame | None = None

    def reset(self) -> None:
        self._anterior = None

    def aplicar(self, frame: DepthFrame) -> DepthFrame:
        anterior = self._anterior
        compativel = (
            anterior is not None
            and anterior.shape == frame.shape
            and anterior.source == frame.source
            and anterior.is_metric == frame.is_metric
        )
        if not compativel:
            self._anterior = self._copiar(frame)
            return frame
        a = self.alpha
        if frame.is_metric and frame.depth_m is not None and anterior.depth_m is not None:
            metros = (
                a * frame.depth_m + (1.0 - a) * anterior.depth_m
            ).astype(np.float32)
            novo = montar_depth_frame(
                metros,
                is_metric=True,
                source=frame.source,
                timestamp=frame.timestamp,
                infer_ms=frame.infer_ms,
                confidence=frame.confidence,
            )
        else:
            rel = (
                a * frame.depth_rel + (1.0 - a) * anterior.depth_rel
            ).astype(np.float32)
            novo = DepthFrame(
                depth_rel=np.clip(rel, 0.0, 1.0),
                is_metric=False,
                source=frame.source,
                timestamp=frame.timestamp,
                infer_ms=frame.infer_ms,
                confidence=frame.confidence,
            )
        self._anterior = self._copiar(novo)
        return novo

    @staticmethod
    def _copiar(frame: DepthFrame) -> DepthFrame:
        return DepthFrame(
            depth_rel=frame.depth_rel.copy(),
            is_metric=frame.is_metric,
            depth_m=frame.depth_m.copy() if frame.depth_m is not None else None,
            source=frame.source,
            timestamp=frame.timestamp,
            infer_ms=frame.infer_ms,
            confidence=frame.confidence,
        )
