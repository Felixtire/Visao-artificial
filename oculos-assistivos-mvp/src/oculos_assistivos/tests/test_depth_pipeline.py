"""Testes de integração do pipeline (Etapa 2) e do filtro temporal (Etapa 3)."""
from __future__ import annotations

import numpy as np
import pytest

from oculos_assistivos.depth import (
    DepthFrame,
    TemporalDepthFilter,
    montar_depth_frame,
)
from oculos_assistivos.spatial import Detection, SpatialPipeline


def _deteccao(
    frame_id: int = 0,
    x1: float = 270.0,
    y1: float = 190.0,
    x2: float = 370.0,
    y2: float = 290.0,
) -> Detection:
    return Detection(
        frame_id=frame_id,
        timestamp=float(frame_id),
        class_id=0,
        class_name="chair",
        confidence=0.9,
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
    )


# --------------------------------------------------------------------------
# Pipeline: trilha métrica ao longo de frames
# --------------------------------------------------------------------------
def test_pipeline_metrico_acompanha_trilha_e_marca_approaching():
    pipeline = SpatialPipeline(source="yoloe+dav2_metric_indoor_small")
    det = _deteccao()
    resultados = []
    for i, d in enumerate((2.2, 1.9, 1.4, 0.9)):
        metros = np.full((480, 640), 6.0, dtype=np.float32)
        metros[200:280, 280:360] = d
        df = montar_depth_frame(
            metros,
            is_metric=True,
            source="dav2_metric_indoor_small",
            timestamp=float(i),
        )
        resultados.append(pipeline.process_frame(i, float(i), [det], df))

    assert len(pipeline.tracker.tracks) == 1
    assert all(r.track_ids == [1] for r in resultados)
    distancias = [r.obstacles[0].distance_m for r in resultados]
    assert distancias == pytest.approx([2.2, 1.9, 1.4, 0.9], abs=0.03)
    ultimo = resultados[-1]
    assert ultimo.events[0].type == "obstacle_approaching"
    assert ultimo.events[0].data["approaching"] is True
    assert ultimo.alerts and ultimo.alerts[0][0].severity == "critical"
    assert "cerca de 0.9 metro(s)" in ultimo.alerts[0][1]
    assert "livre" not in ultimo.alerts[0][1].lower()


def test_pipeline_track_ids_alinhados_com_obstacles_para_contar_pessoas():
    """track_ids[i] deve corresponder a obstacles[i] mesmo com match + novo."""
    pipeline = SpatialPipeline(source="yoloe+dav2_small")
    depth = np.full((480, 640), 0.85, dtype=np.float32)
    cadeira = Detection(
        frame_id=0,
        timestamp=0.0,
        class_id=0,
        class_name="chair",
        confidence=0.9,
        x1=270.0,
        y1=190.0,
        x2=370.0,
        y2=290.0,
    )
    r1 = pipeline.process_frame(0, 0.0, [cadeira], depth)
    assert r1.track_ids == [1]

    pessoa = Detection(
        frame_id=1,
        timestamp=1.0,
        class_id=1,
        class_name="person",
        confidence=0.9,
        x1=20.0,
        y1=120.0,
        x2=140.0,
        y2=360.0,
    )
    cadeira_f2 = Detection(
        frame_id=1,
        timestamp=1.0,
        class_id=0,
        class_name="chair",
        confidence=0.9,
        x1=270.0,
        y1=190.0,
        x2=370.0,
        y2=290.0,
    )
    # A nova pessoa vem antes da cadeira nas detecções, mas o tracker devolve a
    # cadeira (match) antes da pessoa (trilha nova) em `assigned`.
    r2 = pipeline.process_frame(1, 1.0, [pessoa, cadeira_f2], depth)
    assert [o.class_name for o in r2.obstacles] == ["person", "chair"]
    assert r2.track_ids == [2, 1]
    r3 = pipeline.process_frame(
        2,
        2.0,
        [
            Detection(
                frame_id=2,
                timestamp=2.0,
                class_id=1,
                class_name="person",
                confidence=0.9,
                x1=24.0,
                y1=122.0,
                x2=144.0,
                y2=362.0,
            ),
            Detection(
                frame_id=2,
                timestamp=2.0,
                class_id=0,
                class_name="chair",
                confidence=0.9,
                x1=272.0,
                y1=192.0,
                x2=372.0,
                y2=292.0,
            ),
        ],
        depth,
    )
    assert r3.track_ids == [2, 1]


def test_pipeline_relativo_com_depth_frame_canonico_sem_regressao():
    rel = np.full((480, 640), 0.85, dtype=np.float32)
    rel[120:420, 250:390] = 0.05  # canônico: 0 = perto
    df = DepthFrame(depth_rel=rel, source="dav2_small")
    pipeline = SpatialPipeline(source="yoloe+dav2_small")
    res = pipeline.process_frame(0, 1.0, [_deteccao()], df)
    assert res.depth_is_metric is False
    obs = res.obstacles[0]
    assert obs.zone == "center"
    assert obs.distance_is_metric is False
    assert obs.rel_proximity > 0.75
    assert res.alerts and res.alerts[0][0].severity == "critical"
    assert "cadeira" in res.alerts[0][1]
    assert "livre" not in res.alerts[0][1].lower()
    assert "seguro" not in res.alerts[0][1].lower()


def test_pipeline_obstaculo_longe_nao_dispara_alerta():
    rel = np.full((480, 640), 0.2, dtype=np.float32)
    rel[120:420, 250:390] = 0.95  # canônico: longe
    df = DepthFrame(depth_rel=rel, source="dav2_small")
    res = SpatialPipeline(source="yoloe+dav2_small").process_frame(
        0, 1.0, [_deteccao()], df
    )
    assert res.obstacles[0].rel_proximity < 0.45
    assert not res.alerts
    assert not res.events


# --------------------------------------------------------------------------
# Filtro temporal EMA (TemporalDepthFilter)
# --------------------------------------------------------------------------
def test_filtro_temporal_ema_relativo_e_metrico():
    filtro = TemporalDepthFilter(alpha=0.6)
    f1 = DepthFrame(
        depth_rel=np.full((4, 4), 0.2, dtype=np.float32),
        source="dav2_small",
        timestamp=1.0,
    )
    f2 = DepthFrame(
        depth_rel=np.full((4, 4), 0.6, dtype=np.float32),
        source="dav2_small",
        timestamp=2.0,
    )
    s1 = filtro.aplicar(f1)
    np.testing.assert_allclose(s1.depth_rel, 0.2, atol=1e-6)
    s2 = filtro.aplicar(f2)
    np.testing.assert_allclose(s2.depth_rel, 0.6 * 0.6 + 0.4 * 0.2, atol=1e-6)
    assert s2.is_metric is False and s2.source == "dav2_small"
    assert s2.timestamp == 2.0

    m1 = montar_depth_frame(
        np.full((4, 4), 2.0, dtype=np.float32),
        is_metric=True,
        source="dav2_metric_indoor_small",
        timestamp=1.0,
    )
    m2 = montar_depth_frame(
        np.full((4, 4), 4.0, dtype=np.float32),
        is_metric=True,
        source="dav2_metric_indoor_small",
        timestamp=2.0,
    )
    fm = TemporalDepthFilter(alpha=0.6)
    fm.aplicar(m1)
    out = fm.aplicar(m2)
    assert out.is_metric is True and out.depth_m is not None
    np.testing.assert_allclose(out.depth_m, 0.6 * 4.0 + 0.4 * 2.0, atol=1e-5)
    assert out.depth_rel.shape == (4, 4)
    assert out.depth_rel.min() >= 0.0 and out.depth_rel.max() <= 1.0


def test_filtro_temporal_reseta_ao_trocar_fonte_ou_modo():
    filtro = TemporalDepthFilter(alpha=0.5)
    a = DepthFrame(
        depth_rel=np.full((4, 4), 0.2, dtype=np.float32), source="dav2_small"
    )
    filtro.aplicar(a)
    outra_fonte = DepthFrame(
        depth_rel=np.full((4, 4), 0.8, dtype=np.float32), source="midas_small"
    )
    out = filtro.aplicar(outra_fonte)
    assert out is outra_fonte  # reset: não mistura modelos diferentes
    metrica = montar_depth_frame(
        np.full((4, 4), 3.0, dtype=np.float32),
        is_metric=True,
        source="midas_small",
    )
    out2 = filtro.aplicar(metrica)
    assert out2 is metrica and out2.is_metric is True
    assert filtro.aplicar(metrica) is not metrica  # segunda aplicação já suaviza

    filtro.reset()
    with pytest.raises(ValueError):
        TemporalDepthFilter(alpha=0.0)
    with pytest.raises(ValueError):
        TemporalDepthFilter(alpha=1.5)
