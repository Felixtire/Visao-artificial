"""Integração DepthFrame -> pipeline espacial legado (transição Etapa 1)."""
import numpy as np

from oculos_assistivos.depth import DepthFrame, montar_depth_frame
from oculos_assistivos.spatial import Detection, SpatialPipeline


def _deteccao(frame_id=0, x1=250.0, y1=120.0, x2=390.0, y2=420.0, ts=1.0):
    return Detection(
        frame_id=frame_id,
        timestamp=ts,
        class_id=0,
        class_name="chair",
        confidence=0.9,
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
    )


def _frame_canonico(perto_no_centro: bool = True) -> DepthFrame:
    # Convenção do pacote depth: 0 = perto, 1 = longe.
    rel = np.full((480, 640), 0.85, dtype=np.float32)
    if perto_no_centro:
        rel[120:420, 250:390] = 0.05
    else:
        rel[120:420, 250:390] = 0.95
    return DepthFrame(depth_rel=rel, source="dav2_small")


def test_depth_frame_canonico_alimenta_pipeline_legado_sem_regressao():
    pipeline = SpatialPipeline(source="yoloe+dav2_small")
    df = _frame_canonico(perto_no_centro=True)
    resultado = pipeline.process_frame(
        0,
        1.0,
        [_deteccao()],
        df.para_mapa_inverso_legado(),
        0.0,
        1.0,
        640,
    )
    assert len(resultado.obstacles) == 1
    obs = resultado.obstacles[0]
    assert obs.zone == "center"
    assert obs.rel_proximity > 0.75  # objeto próximo no centro
    assert obs.distance_is_metric is False
    severidades = [ev.severity for ev, _ in resultado.alerts]
    assert severidades and severidades[0] == "critical"
    # Mensagem de alerta não afirma segurança absoluta.
    mensagem = resultado.alerts[0][1].lower()
    assert "cadeira" in mensagem
    assert "seguro" not in mensagem and "livre" not in mensagem


def test_depth_frame_canonico_objeto_longe_nao_dispara_alerta():
    pipeline = SpatialPipeline(source="yoloe+dav2_small")
    df = _frame_canonico(perto_no_centro=False)
    resultado = pipeline.process_frame(
        0,
        1.0,
        [_deteccao()],
        df.para_mapa_inverso_legado(),
        0.0,
        1.0,
        640,
    )
    obs = resultado.obstacles[0]
    assert obs.rel_proximity < 0.45
    assert not resultado.alerts


def test_montar_depth_frame_alimenta_pipeline_com_mapa_normalizado():
    # Mapa em metros (maior = mais longe): objeto próximo no terço esquerdo.
    metros = np.full((480, 640), 6.0, dtype=np.float32)
    metros[150:350, 20:200] = 0.8
    df = montar_depth_frame(metros, is_metric=True, source="dav2_metric_indoor_small")
    assert df.is_metric and df.depth_m is not None
    legado = df.para_mapa_inverso_legado()
    assert legado.dtype == np.float32 and legado.min() >= 0.0 and legado.max() <= 1.0
    det = _deteccao(x1=30.0, y1=160.0, x2=190.0, y2=340.0)
    pipeline = SpatialPipeline(source="yoloe+dav2_metric_indoor_small")
    resultado = pipeline.process_frame(0, 1.0, [det], legado, 0.0, 1.0, 640)
    obs = resultado.obstacles[0]
    assert obs.zone == "left"
    assert obs.rel_proximity > 0.75
    assert obs.distance_is_metric is False  # escala métrica entra na Etapa 2
    assert resultado.alerts
