"""Testes da Etapa 2: distâncias métricas, escala, alertas e orientação de caminho."""
from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np
import pytest

from oculos_assistivos.depth import (
    CameraIntrinsics,
    DepthFrame,
    ScaleEstimate,
    converter_para_metrico,
    estimar_escala_relativa,
    montar_depth_frame,
)
from oculos_assistivos.depth.geometry import (
    CelulaGrade3D,
    GradeOcupacao3D,
    StepAnomaly,
)
from oculos_assistivos.spatial import (
    FRASE_SEGURANCA_CAMINHO,
    DepthCalibrator,
    Detection,
    LocalMap2D5,
    ObstacleObservation,
    ObstacleTracker,
    SpatialPipeline,
    build_obstacle,
    descrever_caminho,
    ocupacao_zonas_caminho,
    proximidade_pt,
    severity_for,
)
from oculos_assistivos.spatial.alerts import build_message
from oculos_assistivos.spatial.tracker import Track


def _obs(
    zone: str = "center",
    class_name: str = "chair",
    distance_m: float = 1.2,
    *,
    metric: bool = True,
    rel: float = 0.8,
    conf: float = 0.9,
) -> ObstacleObservation:
    return ObstacleObservation(
        frame_id=0,
        timestamp=1.0,
        class_name=class_name,
        confidence=conf,
        bbox_xyxy=(100.0, 100.0, 200.0, 300.0),
        zone=zone,
        center_x_norm={"left": 0.15, "center": 0.5, "right": 0.85}.get(zone, 0.5),
        depth_raw=distance_m if metric else rel,
        distance_m=distance_m,
        distance_is_metric=metric,
        rel_proximity=rel,
    )


def _deteccao(
    frame_id: int = 0,
    x1: float = 270.0,
    y1: float = 190.0,
    x2: float = 370.0,
    y2: float = 290.0,
    ts: float = 1.0,
    class_name: str = "chair",
) -> Detection:
    return Detection(
        frame_id=frame_id,
        timestamp=ts,
        class_id=0,
        class_name=class_name,
        confidence=0.9,
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
    )


# --------------------------------------------------------------------------
# Obstáculos em modo métrico e legado
# --------------------------------------------------------------------------
def test_build_obstacle_metrico_usa_metros_e_normaliza_na_faixa():
    depth = np.full((480, 640), 6.0, dtype=np.float32)
    depth[200:280, 280:360] = 1.2
    det = _deteccao()
    obs = build_obstacle(det, depth, 0.3, 8.0, 640, None, depth_is_metric=True)
    assert obs.distance_is_metric is True
    assert obs.zone == "center"
    assert obs.distance_m == pytest.approx(1.2, abs=0.02)
    assert obs.depth_raw == pytest.approx(1.2, abs=0.02)
    esperado = 1.0 - (1.2 - 0.3) / (8.0 - 0.3)
    assert obs.rel_proximity == pytest.approx(esperado, abs=0.01)

    # Faixa degenerada (hi == lo) cai no fallback 1 - d/8
    obs_fb = build_obstacle(det, depth, 5.0, 5.0, 640, None, depth_is_metric=True)
    assert obs_fb.rel_proximity == pytest.approx(1.0 - 1.2 / 8.0, abs=0.01)


def test_build_obstacle_relativo_legado_nao_marca_metrico():
    depth = np.full((480, 640), 0.1, dtype=np.float32)  # legado: maior = perto
    depth[200:280, 280:360] = 0.5
    det = _deteccao()
    obs = build_obstacle(det, depth, 0.1, 0.9, 640, DepthCalibrator())
    assert obs.distance_is_metric is False
    assert obs.rel_proximity == pytest.approx(0.5, abs=0.02)
    assert obs.distance_m == pytest.approx(0.3 + 0.5 * 9.7, abs=0.1)


# --------------------------------------------------------------------------
# Rastreamento: EMA e approaching
# --------------------------------------------------------------------------
def test_tracker_ema_aproximacao_estavel_e_tolerante_a_ruido():
    track = Track(
        track_id=1,
        class_name="chair",
        bbox_xyxy=(0.0, 0.0, 10.0, 10.0),
        zone="center",
        last_seen=0.0,
    )
    for d in (2.0, 1.95, 1.9, 1.85):
        track.registrar_distancia(d)
    assert track.approaching is True
    assert len(track.ema_history) == 4 and len(track.history) == 4
    assert track.history[-1] == pytest.approx(1.85)
    # Pequena oscilação métrica de poucos cm não alterna o estado
    track.registrar_distancia(1.87)
    assert track.approaching is True

    constante = Track(
        track_id=2,
        class_name="chair",
        bbox_xyxy=(0.0, 0.0, 10.0, 10.0),
        zone="center",
        last_seen=0.0,
    )
    for d in (2.0, 2.0, 2.0, 2.0):
        constante.registrar_distancia(d)
    assert constante.approaching is False

    # Alta intermediária grande demais (>35% da queda) quebra a consistência
    ruido = Track(
        track_id=3,
        class_name="chair",
        bbox_xyxy=(0.0, 0.0, 10.0, 10.0),
        zone="center",
        last_seen=0.0,
    )
    for d in (2.0, 1.5, 2.0):
        ruido.registrar_distancia(d)
    assert ruido.approaching is False


def test_tracker_update_mantem_trilha_e_limita_historico():
    tracker = ObstacleTracker(ema_alpha=0.35)
    tids = []
    for d in (2.0, 1.7, 1.4):
        resultado = tracker.update([_obs(distance_m=d)])
        assert len(resultado) == 1
        tids.append(resultado[0][1])
    assert len(set(tids)) == 1
    assert len(tracker.tracks) == 1
    track = next(t for t in tracker.tracks if t.track_id == tids[0])
    assert track.approaching is True
    assert track.history == pytest.approx([2.0, 1.7, 1.4])

    for i in range(15):
        tracker.update([_obs(distance_m=1.4 - 0.01 * i)])
    assert len(track.history) == 10 and len(track.ema_history) == 10

    with pytest.raises(ValueError):
        ObstacleTracker(ema_alpha=0.0)


# --------------------------------------------------------------------------
# Mapa 2.5D e alertas
# --------------------------------------------------------------------------
def test_mapa_2d5_resumo_metrico_e_relativo_qualitativo():
    mapa = LocalMap2D5()
    mapa.update([(_obs("center", "chair", 1.2, metric=True, rel=0.88), 1)])
    resumo = mapa.summary_pt()
    assert "frente: chair a ~1.2 m (aprox.)" in resumo
    celula = next(iter(mapa.cells.values()))
    assert celula.distance_is_metric is True
    assert celula.rel_proximity == pytest.approx(0.88)

    rel = LocalMap2D5()
    rel.update([(_obs("left", "chair", 5.0, metric=False, rel=0.85), 2)])
    resumo_rel = rel.summary_pt()
    assert "esquerda: chair aparentemente mais perto" in resumo_rel
    assert "~" not in resumo_rel and " m " not in resumo_rel
    assert "livre" not in resumo_rel.lower() and "seguro" not in resumo_rel.lower()
    assert LocalMap2D5().summary_pt() == "Nenhum obstáculo mapeado."


def test_alertas_metricos_limiares_e_mensagem_aproximada():
    assert severity_for(1.0, 0.0, True) == "critical"
    assert severity_for(1.01, 0.0, True) == "warning"
    assert severity_for(2.5, 0.0, True) == "warning"
    assert severity_for(2.51, 0.0, True) is None
    msg = build_message("chair", "center", "warning", 1.2, True)
    assert "cadeira" in msg and "cerca de 1.2 metro(s)" in msg
    critica = build_message("chair", "center", "critical", 0.8, True)
    assert critica.startswith("Atenção:")
    for texto in (msg, critica):
        assert "livre" not in texto.lower() and "seguro" not in texto.lower()


# --------------------------------------------------------------------------
# Pipeline espacial: métrico, relativo e legado
# --------------------------------------------------------------------------
def test_pipeline_metrico_emite_alertas_com_metros():
    metros = np.full((480, 640), 6.0, dtype=np.float32)
    metros[200:280, 280:360] = 0.9  # centro a 0.9 m -> crítico
    df = montar_depth_frame(
        metros,
        is_metric=True,
        source="dav2_metric_indoor_small",
        timestamp=1.0,
        infer_ms=28.0,
    )
    assert df.is_metric and df.depth_m is not None
    pipeline = SpatialPipeline(source="yoloe+dav2_metric_indoor_small")
    res = pipeline.process_frame(0, 1.0, [_deteccao()], df)
    assert res.depth_is_metric is True
    assert len(res.obstacles) == 1
    obs = res.obstacles[0]
    assert obs.distance_is_metric is True
    assert obs.distance_m == pytest.approx(0.9, abs=0.02)
    assert obs.rel_proximity > 0.9
    assert res.map_summary == "frente: chair a ~0.9 m (aprox.)"
    assert res.alerts and res.alerts[0][0].severity == "critical"
    texto = res.alerts[0][1]
    assert "Atenção" in texto and "cadeira" in texto
    assert "cerca de 0.9 metro(s)" in texto
    assert "livre" not in texto.lower() and "seguro" not in texto.lower()
    assert res.events[0].distance_is_metric is True
    assert res.events[0].data["distance_is_metric"] is True


def test_pipeline_relativo_nao_inventa_metros():
    rel = np.full((480, 640), 0.85, dtype=np.float32)  # canônico: longe
    rel[150:350, 20:200] = 0.1  # esquerda perto
    df = DepthFrame(depth_rel=rel, source="dav2_small")
    det = _deteccao(x1=30.0, y1=160.0, x2=190.0, y2=340.0)
    res = SpatialPipeline(source="yoloe+dav2_small").process_frame(0, 1.0, [det], df)
    assert res.depth_is_metric is False
    obs = res.obstacles[0]
    assert obs.distance_is_metric is False and obs.zone == "left"
    assert obs.rel_proximity > 0.75
    assert "~" not in res.map_summary
    assert "aparentemente mais perto" in res.map_summary
    assert "muito perto" not in res.map_summary
    assert res.alerts and "aparentemente perto" in res.alerts[0][1]
    assert "estimativa aproximada" in res.alerts[0][1]
    assert "livre" not in res.alerts[0][1].lower()


def test_pipeline_aceita_mapa_em_metros_com_flag_metrico():
    metros = np.full((480, 640), 6.0, dtype=np.float32)
    metros[200:280, 280:360] = 1.5
    det = _deteccao()
    res = SpatialPipeline().process_frame(
        0, 1.0, [det], metros, depth_is_metric=True
    )
    obs = res.obstacles[0]
    assert obs.distance_is_metric is True
    assert obs.distance_m == pytest.approx(1.5, abs=0.02)
    assert res.depth_is_metric is True
    assert res.alerts and res.alerts[0][0].severity == "warning"

    # Faixa explícita (0..10 m) é respeitada quando informada pelo chamador
    res2 = SpatialPipeline().process_frame(
        0, 1.0, [det], metros, 0.0, 10.0, 640, depth_is_metric=True
    )
    obs2 = res2.obstacles[0]
    assert obs2.rel_proximity == pytest.approx(1.0 - 1.5 / 10.0, abs=0.02)


def test_pipeline_mantem_calibrador_legado_em_modo_relativo():
    calib = DepthCalibrator()
    calib.calibrate(raw_depth=0.5, known_distance_m=2.0)  # k = 1.0
    pipeline = SpatialPipeline(calibrator=calib)
    legado = np.full((480, 640), 0.1, dtype=np.float32)
    legado[200:280, 280:360] = 0.5
    res = pipeline.process_frame(0, 1.0, [_deteccao()], legado, 0.0, 1.0, 640)
    obs = res.obstacles[0]
    assert obs.distance_is_metric is True
    assert obs.distance_m == pytest.approx(2.0, abs=0.05)
    assert res.alerts and res.alerts[0][0].severity == "warning"
    assert "cerca de 2.0 metro(s)" in res.alerts[0][1]


# --------------------------------------------------------------------------
# Autoescala com priors de altura (scale.py)
# --------------------------------------------------------------------------
def _deteccao_bbox(class_name: str, x1: float, y1: float, h_px: float) -> Detection:
    return Detection(
        0,
        1.0,
        0,
        class_name,
        0.9,
        float(x1),
        float(y1),
        float(x1 + 80),
        float(y1 + h_px),
    )


def test_autoescala_relativa_priors_e_conversao_metrico(caplog):
    intr = CameraIntrinsics.padrao(640, 480, 65.0)
    fy = intr.fy
    rel = np.full((480, 640), 0.95, dtype=np.float32)
    h_pessoa = fy * 1.70 / 2.0  # pessoa (1,70 m) a 2,0 m -> depth_rel=2/3
    rel[30 : 30 + int(h_pessoa), 280:360] = 2.0 / 3.0
    h_cadeira = fy * 0.90 / 1.2  # cadeira (0,90 m) a 1,2 m -> depth_rel=0,4
    rel[60 : 60 + int(h_cadeira), 60:140] = 1.2 / 3.0
    dets = [
        _deteccao_bbox("person", 280, 30, h_pessoa),
        _deteccao_bbox("chair", 60, 60, h_cadeira),
    ]
    est = estimar_escala_relativa(rel, intr, dets)
    assert est.aplicar is True
    assert est.confianca >= 0.60
    assert est.n_propostas == 2
    assert est.fator == pytest.approx(3.0, rel=0.02)
    assert {p["fonte"] for p in est.propostas} >= {
        "objeto:person",
        "objeto:chair",
    }
    assert est.to_dict()["aplicar"] is True

    with caplog.at_level(logging.INFO, logger="teste.escala"):
        convertido = converter_para_metrico(
            rel,
            est,
            intrinsics=intr,
            source="dav2_small",
            timestamp=1.0,
            infer_ms=22.0,
            log=logging.getLogger("teste.escala"),
        )
    assert convertido is not None
    assert convertido.is_metric is True and convertido.depth_m is not None
    assert convertido.source == "dav2_small:autoescala"
    assert convertido.depth_m[100, 320] == pytest.approx(2.0, rel=0.05)
    assert "Autoescala relativa aplicada" in caplog.text


def test_autoescala_uma_proposta_nao_converte():
    intr = CameraIntrinsics.padrao(640, 480, 65.0)
    fy = intr.fy
    rel = np.full((480, 640), 0.95, dtype=np.float32)
    h_pessoa = fy * 1.70 / 2.0
    rel[30 : 30 + int(h_pessoa), 280:360] = 2.0 / 3.0
    est = estimar_escala_relativa(
        rel, intr, [_deteccao_bbox("person", 280, 30, h_pessoa)]
    )
    assert est.n_propostas == 1
    assert est.confianca < 0.60
    assert est.aplicar is False
    assert converter_para_metrico(rel, est) is None


def test_autoescala_sem_propostas_e_mapa_vazio():
    intr = CameraIntrinsics.padrao(640, 480, 65.0)
    rel = np.full((480, 640), 0.5, dtype=np.float32)
    est = estimar_escala_relativa(rel, intr, [_deteccao_bbox("bottle", 10, 10, 50)])
    assert est.fator is None and est.aplicar is False
    assert est.n_propostas == 0
    vazio = estimar_escala_relativa(np.zeros((0, 0), dtype=np.float32), intr, [])
    assert vazio.aplicar is False and "vazio" in vazio.motivo
    falso = ScaleEstimate(fator=3.0, confianca=0.1, aplicar=False, n_propostas=0)
    assert converter_para_metrico(rel, falso) is None


# --------------------------------------------------------------------------
# Orientação aproximada de caminho (guidance.py)
# --------------------------------------------------------------------------
def _depth_lado_esquerdo_far() -> DepthFrame:
    rel = np.full((480, 640), 0.9, dtype=np.float32)  # longe
    rel[:, int(640 / 3) :] = 0.1  # centro e direita perto
    return DepthFrame(depth_rel=rel, source="dav2_small")


def test_guidance_escolhe_lado_com_mais_espaco_e_usa_linguagem_segura():
    df = _depth_lado_esquerdo_far()
    ocup, bruta = ocupacao_zonas_caminho(df, [])
    assert ocup["left"] < min(ocup["center"], ocup["right"])
    assert bruta["left"] < min(bruta["center"], bruta["right"])

    texto = descrever_caminho(df, [])
    assert "mais espaço aparente à esquerda" in texto
    assert "bengala" in texto and "Orientação aproximada" in texto
    assert FRASE_SEGURANCA_CAMINHO in texto
    baixo = texto.lower()
    assert "livre" not in baixo and "seguro" not in baixo


def test_guidance_sem_separacao_nao_indica_direcao():
    df = DepthFrame(
        depth_rel=np.full((480, 640), 0.5, dtype=np.float32), source="dav2_small"
    )
    texto = descrever_caminho(df, [])
    assert "não identifica uma direção com mais espaço aparente" in texto
    baixo = texto.lower()
    assert "livre" not in baixo and "seguro" not in baixo


def test_guidance_obstaculo_bloqueia_zona_e_descreve_proximidade():
    df = _depth_lado_esquerdo_far()
    obs_metrico = _obs("left", "chair", 1.0, metric=True, rel=0.9)
    assert proximidade_pt(obs_metrico) == "a aproximadamente 1.0 metros"
    obs_rel = _obs("center", "person", 8.0, metric=False, rel=0.3)
    assert proximidade_pt(obs_rel) == "a uma distância intermediária"
    assert proximidade_pt(_obs("right", "chair", 8.0, metric=False, rel=0.8)) == (
        "aparentemente mais perto"
    )
    assert proximidade_pt(_obs("right", "chair", 8.0, metric=False, rel=0.5)) == (
        "aparentemente perto"
    )
    assert proximidade_pt(_obs("right", "chair", 8.0, metric=False, rel=0.05)) == (
        "mais ao fundo"
    )

    texto = descrever_caminho(df, [obs_metrico, obs_rel])
    assert "à esquerda há cadeira (a aproximadamente 1.0 metros)" in texto
    assert "à frente há pessoa (a uma distância intermediária)" in texto
    assert "muito perto" not in texto
    assert "à direita nenhum objeto identificado" in texto
    assert "mais espaço aparente à esquerda" not in texto
    baixo = texto.lower()
    assert "livre" not in baixo and "seguro" not in baixo


def test_guidance_inclui_distancias_da_geometria_e_degrau():
    grade = GradeOcupacao3D()
    grade.celulas[("center", "1.2-2.5", "corpo")] = CelulaGrade3D(
        zona="center",
        faixa_distancia="1.2-2.5",
        faixa_altura="corpo",
        n_pontos=50,
        dist_p10_m=1.3,
        dist_mediana_m=1.5,
        dist_min_m=1.2,
        dist_max_m=1.8,
    )
    degrau = StepAnomaly(
        detectado=True,
        altura_m=0.25,
        distancia_m=1.5,
        confianca=0.8,
        mensagem=(
            "Possível degrau ou desnível a aproximadamente 1.5 m à frente, "
            "com cerca de 25 cm de altura."
        ),
    )
    geo = SimpleNamespace(grade=grade, floor_detectado=True, degrau=degrau)
    df = DepthFrame(
        depth_rel=np.full((240, 320), 0.5, dtype=np.float32),
        source="dav2_metric_indoor_small",
    )
    texto = descrever_caminho(df, [], geometria=geo)
    assert "à frente ~1.3 m" in texto
    assert "Possível degrau" in texto
    assert "Orientação aproximada" in texto and "bengala" in texto

    geo_sem_chao = SimpleNamespace(grade=grade, floor_detectado=False, degrau=None)
    texto2 = descrever_caminho(df, [], geometria=geo_sem_chao)
    assert "altura de câmera assumida" in texto2
    baixo = (texto + texto2).lower()
    assert "livre" not in baixo and "seguro" not in baixo
