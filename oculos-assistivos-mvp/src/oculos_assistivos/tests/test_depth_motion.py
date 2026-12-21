"""Testes da Etapa 3: fluxo óptico, looming e velocidade de aproximação."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from oculos_assistivos.depth import (
    DepthFrame,
    MotionAnalyzer,
    calcular_looming,
    montar_depth_frame,
)


def _frame_rel(valor: float = 0.5, source: str = "dav2_small", ts: float = 0.0) -> DepthFrame:
    return DepthFrame(
        depth_rel=np.full((240, 320), valor, dtype=np.float32),
        source=source,
        timestamp=ts,
    )


def _frame_met(
    valor: float = 2.0, source: str = "dav2_metric_indoor_small", ts: float = 0.0
) -> DepthFrame:
    return montar_depth_frame(
        np.full((240, 320), valor, dtype=np.float32),
        is_metric=True,
        source=source,
        timestamp=ts,
    )


def _cena_sintetica() -> np.ndarray:
    base = np.zeros((240, 320, 3), dtype=np.uint8)
    formas = [
        (60, 60, 22),
        (250, 70, 18),
        (160, 180, 28),
        (290, 190, 15),
        (40, 190, 14),
    ]
    for i, (cx, cy, r) in enumerate(formas):
        cv2.circle(base, (cx, cy), r, (80 + 30 * i, 160, 220 - 25 * i), -1)
    cv2.rectangle(base, (100, 40), (180, 100), (30, 90, 180), 2)
    cv2.putText(
        base,
        "TESTE 3D",
        (70, 130),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (200, 200, 200),
        2,
        cv2.LINE_AA,
    )
    return base


def test_calcular_looming_expansao_contracao_e_lateral():
    h, w = 120, 160
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    k = 0.05
    expansao = np.dstack([(xs - cx) * k, (ys - cy) * k]).astype(np.float32)
    assert calcular_looming(expansao) == pytest.approx(k, abs=1e-4)
    assert calcular_looming(-expansao) == pytest.approx(-k, abs=1e-4)

    lateral = np.zeros((h, w, 2), dtype=np.float32)
    lateral[..., 0] = 3.0
    assert abs(calcular_looming(lateral)) < 0.005
    assert calcular_looming(np.zeros((2, 2, 2), dtype=np.float32)) == 0.0
    assert calcular_looming(np.zeros((120, 160), dtype=np.float32)) == 0.0


def test_motion_analyzer_detecta_aproximacao_e_afastamento_por_fluxo():
    base = _cena_sintetica()
    zoom = cv2.warpAffine(
        base,
        cv2.getRotationMatrix2D((160, 120), 0.0, 1.08),
        (320, 240),
        flags=cv2.INTER_LINEAR,
    )
    zoom_out = cv2.warpAffine(
        base,
        cv2.getRotationMatrix2D((160, 120), 0.0, 0.93),
        (320, 240),
        flags=cv2.INTER_LINEAR,
    )

    ana = MotionAnalyzer()
    primeiro = ana.processar(base, _frame_rel(), timestamp=10.0)
    assert primeiro.confiavel is False
    assert primeiro.approaching is False
    aprox = ana.processar(zoom, _frame_rel(), timestamp=10.1)
    assert aprox.confiavel is True
    assert aprox.looming > 0.005
    assert aprox.approaching is True
    d = aprox.to_dict()
    assert d["approaching"] is True
    assert d["depth_is_metric"] is False
    assert d["central_depth_m"] is None
    assert d["central_depth_rel"] == pytest.approx(0.5)
    assert d["looming"] > 0.005

    ana2 = MotionAnalyzer()
    ana2.processar(base, _frame_rel(), timestamp=10.0)
    afast = ana2.processar(zoom_out, _frame_rel(), timestamp=10.1)
    assert afast.looming < -0.005
    assert afast.approaching is False

    # Translação lateral pura (pan) gera fluxo alto, mas looming ~0
    desloc = np.roll(base, 6, axis=1)
    ana3 = MotionAnalyzer()
    ana3.processar(base, _frame_rel(), timestamp=10.0)
    pan = ana3.processar(desloc, _frame_rel(), timestamp=10.1)
    assert abs(pan.looming) < 0.005
    assert pan.approaching is False
    assert abs(pan.flow_dx) > 0.5


def test_motion_analyzer_velocidade_metrica_e_reset_por_fonte():
    ana = MotionAnalyzer()
    i1 = ana.processar(None, _frame_met(2.0, ts=1.0))
    assert i1.central_depth_m == pytest.approx(2.0)
    assert i1.approach_speed_mps is None
    assert i1.approaching is False

    i2 = ana.processar(None, _frame_met(1.6, ts=1.5))
    assert i2.approach_speed_mps == pytest.approx(0.8, abs=1e-6)  # (2,0-1,6)/0,5
    assert i2.approaching is True
    assert i2.depth_is_metric is True

    i3 = ana.processar(None, _frame_met(1.6, ts=2.0))
    assert i3.approach_speed_mps == pytest.approx(0.65 * 0.8, abs=1e-6)

    # Mudar de fonte zera o histórico de velocidade/distância
    i4 = ana.processar(None, _frame_met(1.0, source="midas_small", ts=2.4))
    assert i4.approach_speed_mps is None
    assert i4.central_depth_m == pytest.approx(1.0)
    d = i4.to_dict()
    assert d["source"] == "midas_small"
    assert d["approach_speed_mps"] is None


def test_motion_analyzer_modo_relativo_usa_taxa_sem_metros():
    ana = MotionAnalyzer()
    ana.processar(None, _frame_rel(0.8, ts=1.0))
    info = ana.processar(None, _frame_rel(0.5, ts=1.5))
    assert info.depth_is_metric is False
    assert info.central_depth_rel == pytest.approx(0.5)
    assert info.central_depth_m is None
    assert info.approach_speed_mps is None
    assert info.approach_rate_rel_s == pytest.approx(0.6, abs=1e-6)
    assert info.approaching is True
    d = info.to_dict()
    assert set(d) >= {
        "approaching",
        "approach_speed_mps",
        "approach_rate_rel_s",
        "looming",
        "central_depth_rel",
        "depth_is_metric",
        "source",
        "confiavel",
    }


def test_motion_analyzer_quadro_estatico_nao_indica_aproximacao():
    base = _cena_sintetica()
    ana = MotionAnalyzer()
    ana.processar(base, _frame_rel(ts=1.0), timestamp=1.0)
    info = ana.processar(base, _frame_rel(ts=1.1), timestamp=1.1)
    assert info.confiavel is True
    assert abs(info.looming) < 0.005
    assert info.approaching is False
