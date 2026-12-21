"""Testes da Etapa 2: intrínsecos, nuvem de pontos, plano do chão, grade e degrau."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from oculos_assistivos.depth import (
    CameraIntrinsics,
    FloorPlane,
    analisar_geometria,
    detectar_degrau_experimental,
    estimar_plano_chao,
    nuvem_de_pontos,
)


# --------------------------------------------------------------------------
# Intrínsecos
# --------------------------------------------------------------------------
def test_intrinsics_padrao_fov_e_backproject():
    intr = CameraIntrinsics.padrao(640, 480, 65.0)
    assert intr.width == 640 and intr.height == 480
    assert intr.cx == pytest.approx(320.0) and intr.cy == pytest.approx(240.0)
    assert intr.fx == pytest.approx(intr.fy)
    esperado = 320.0 / math.tan(math.radians(65.0) / 2.0)
    assert intr.fx == pytest.approx(esperado, rel=1e-6)
    assert intr.fov_h_efetivo_deg == pytest.approx(65.0, abs=1e-6)

    centro = intr.backproject(320.0, 240.0, 2.0)
    np.testing.assert_allclose(centro, [0.0, 0.0, 2.0], atol=1e-6)
    direita = intr.backproject(420.0, 240.0, 2.0)
    assert direita[0] > 0.0 and direita[1] == pytest.approx(0.0, abs=1e-6)
    baixo = intr.backproject(320.0, 340.0, 2.0)
    assert baixo[1] > 0.0
    vetor = intr.backproject(
        np.array([320.0, 420.0]), np.array([240.0, 240.0]), np.array([2.0, 2.0])
    )
    assert vetor.shape == (2, 3)

    with pytest.raises(ValueError):
        CameraIntrinsics.padrao(0, 480)
    with pytest.raises(ValueError):
        CameraIntrinsics.padrao(640, 480, fov_h_deg=5.0)


def test_intrinsics_escalar_mantem_fov_e_retorna_mesmo_objeto():
    intr = CameraIntrinsics.padrao(640, 480, 65.0)
    intr2 = intr.escalar_para(1280, 960)
    assert intr2.fx == pytest.approx(intr.fx * 2.0)
    assert intr2.fy == pytest.approx(intr.fy * 2.0)
    assert intr2.cx == pytest.approx(intr.cx * 2.0)
    assert intr2.cy == pytest.approx(intr.cy * 2.0)
    assert intr2.width == 1280 and intr2.height == 960
    assert intr2.fov_h_efetivo_deg == pytest.approx(65.0, abs=1e-6)
    assert intr.escalar_para(640, 480) is intr


def test_intrinsics_de_arquivo_e_fallback(tmp_path):
    dados = {
        "camera_matrix": [[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]],
        "dist_coeffs": [0.1, 0.0, 0.0, 0.0, 0.0],
        "width": 640,
        "height": 480,
        "fov_h_deg": 65.2,
    }
    p = tmp_path / "calibracao_camera.json"
    p.write_text(json.dumps(dados), encoding="utf-8")
    calib = CameraIntrinsics.de_arquivo(p)
    assert calib.fx == pytest.approx(500.0)
    assert calib.dist_coeffs == (0.1, 0.0, 0.0, 0.0, 0.0)
    assert calib.source.startswith("calibracao:")

    usada = CameraIntrinsics.de_arquivo_ou_padrao(1280, 960, 65.0, caminho=p)
    assert usada.width == 1280 and usada.height == 960
    assert usada.fx == pytest.approx(1000.0)
    assert usada.source.startswith("calibracao:")

    padrao = CameraIntrinsics.de_arquivo_ou_padrao(
        640, 480, 60.0, caminho=tmp_path / "nao_existe.json"
    )
    assert padrao.source.startswith("fov")
    assert padrao.fov_h_efetivo_deg == pytest.approx(60.0, abs=1e-6)

    ruim = tmp_path / "ruim.json"
    ruim.write_text("{nao json", encoding="utf-8")
    fallback = CameraIntrinsics.de_arquivo_ou_padrao(640, 480, 65.0, caminho=ruim)
    assert fallback.source.startswith("fov")
    assert fallback.fov_h_efetivo_deg == pytest.approx(65.0, abs=1e-6)


# --------------------------------------------------------------------------
# Nuvem de pontos
# --------------------------------------------------------------------------
def test_nuvem_de_pontos_retroprojeta_e_filtra():
    intr = CameraIntrinsics.padrao(4, 4, 65.0)
    mapa = np.full((4, 4), 2.0, dtype=np.float32)
    nuvem = nuvem_de_pontos(mapa, intr)
    assert len(nuvem) == 16
    assert nuvem.width == 4 and nuvem.height == 4
    idx = np.where((nuvem.u == 2) & (nuvem.v == 2))[0]
    assert idx.size == 1
    np.testing.assert_allclose(nuvem.points[idx[0]], [0.0, 0.0, 2.0], atol=1e-5)

    filtro = np.full((4, 4), 2.0, dtype=np.float32)
    filtro[0, 0] = 0.1  # abaixo de min_m
    filtro[3, 3] = 9.0  # acima de max_m
    assert len(nuvem_de_pontos(filtro, intr)) == 14

    assert len(nuvem_de_pontos(np.full((0, 0), 1.0), intr)) == 0
    with pytest.raises(ValueError):
        nuvem_de_pontos(np.ones((2, 2, 2)), intr)


def _mapa_piso(
    width: int = 640, height: int = 480, altura_camera: float = 1.5, fov: float = 65.0
):
    """Mapa sintético de um piso plano visto por câmera a `altura_camera`."""
    intr = CameraIntrinsics.padrao(width, height, fov)
    depth = np.full((height, width), 10.0, dtype=np.float32)
    v = np.arange(height, dtype=np.float32)[:, None]
    z = altura_camera * intr.fy / np.maximum(v - intr.cy, 1e-3)
    rows = (v[:, 0] > intr.cy) & (z[:, 0] >= 0.3) & (z[:, 0] <= 8.0)
    depth[rows, :] = np.broadcast_to(z[rows], (int(rows.sum()), width))
    return intr, depth


def test_plano_chao_ransac_detecta_piso_sintetico():
    intr, depth = _mapa_piso()
    nuvem = nuvem_de_pontos(depth, intr)
    plano = estimar_plano_chao(nuvem.points)
    assert plano is not None
    assert plano.camera_height_m == pytest.approx(1.5, abs=0.05)
    assert plano.inlier_ratio > 0.8
    assert plano.to_dict()["detectado"] is True
    alturas = plano.altura_acima_do_chao(nuvem.points)
    np.testing.assert_allclose(alturas, 0.0, atol=0.05)
    assert plano.altura_acima_do_chao(np.zeros((0, 3), dtype=np.float32)).shape == (0,)
    # Poucos pontos ou pontos demais inclinados -> sem plano
    assert estimar_plano_chao(nuvem.points[:10]) is None
    parede = np.column_stack(
        [
            np.linspace(-0.5, 0.5, 80),
            np.linspace(-0.5, 0.5, 80),
            np.full(80, 2.0),
        ]
    ).astype(np.float32)
    assert estimar_plano_chao(parede) is None


def test_analise_geometria_grade_zonas_e_alturas():
    intr, depth = _mapa_piso()
    depth[280:480, 280:360] = 1.2  # obstáculo no centro a 1.2 m
    geo = analisar_geometria(depth, intr)
    assert geo.floor_detectado is True
    assert geo.camera_height_m == pytest.approx(1.5, abs=0.05)
    assert geo.n_pontos > 1000

    dists = geo.grade.distancia_minima_por_zona()
    assert set(dists) == {"center"}
    assert dists["center"] == pytest.approx(1.2, abs=0.05)
    celula = geo.grade.celula_mais_proxima("center")
    assert celula is not None
    assert celula.faixa_distancia == "1.2-2.5"
    assert celula.faixa_altura in {"baixo", "corpo"}
    faixas = {
        c.faixa_altura for c in geo.grade.celulas.values() if c.zona == "center"
    }
    assert {"baixo", "corpo"} <= faixas
    assert {c.zona for c in geo.grade.celulas.values()} >= {"left", "center", "right"}

    resumo = geo.resumo_pt()
    assert "Grade 3D aproximada" in resumo
    assert "~1.2 m" in resumo
    assert "Altura de câmera estimada" in resumo

    d = geo.to_dict(incluir_celulas=False)
    assert d["floor_detectado"] is True
    assert d["fov_h_deg"] == pytest.approx(65.0, abs=0.1)
    assert d["grade"]["dist_min_por_zona_m"]["center"] == pytest.approx(1.2, abs=0.05)
    assert "celulas" not in d["grade"]
    assert d["degrau"]["experimental"] is True
    assert "celulas" in geo.to_dict(incluir_celulas=True)["grade"]
    assert geo.grade.resumo_pt().startswith("Grade 3D aproximada")


def test_analise_geometria_sem_chao_usa_altura_assumida():
    intr = CameraIntrinsics.padrao(320, 240, 65.0)
    mapa_plano = np.full((240, 320), 2.0, dtype=np.float32)  # "parede" à frente
    geo = analisar_geometria(mapa_plano, intr)
    assert geo.floor_detectado is False
    assert geo.camera_height_m == pytest.approx(1.5)
    assert geo.plano_chao is None
    assert "altura de câmera assumida" in geo.resumo_pt()
    d = geo.to_dict(incluir_celulas=False)
    assert d["plano_chao"] is None and d["floor_detectado"] is False


# --------------------------------------------------------------------------
# Degrau experimental
# --------------------------------------------------------------------------
def _plano_chao_simples() -> FloorPlane:
    return FloorPlane(
        a=0.0,
        b=0.0,
        c=1.5,
        camera_height_m=1.5,
        inlier_ratio=0.9,
        n_inliers=100,
        n_avaliados=100,
    )


def test_degrau_experimental_detecta_patch_elevado():
    rng = np.random.default_rng(1)
    n = 500
    x = rng.uniform(-0.45, 0.45, n)
    z = rng.uniform(1.2, 1.8, n)
    y = np.full(n, 1.25, dtype=np.float32)  # 0,25 m acima do chão (c=1,5)
    patch = np.column_stack([x, y, z]).astype(np.float32)
    degrau = detectar_degrau_experimental(patch, _plano_chao_simples())
    assert degrau.detectado is True
    assert degrau.experimental is True
    assert degrau.altura_m == pytest.approx(0.25, abs=0.02)
    assert 0.6 <= degrau.distancia_m <= 2.5
    assert degrau.distancia_m == pytest.approx(1.5, abs=0.15)
    assert degrau.confianca >= 0.25
    d = degrau.to_dict()
    assert d["detectado"] is True and d["experimental"] is True
    assert "Possível degrau" in degrau.mensagem
    assert "experimental" in degrau.mensagem


def test_degrau_experimental_nao_alerta_chao_plano_ou_sem_plano():
    rng = np.random.default_rng(2)
    n = 600
    chao = np.column_stack(
        [
            rng.uniform(-0.8, 0.8, n),
            np.full(n, 1.5) + rng.normal(0.0, 0.003, n),
            rng.uniform(0.8, 2.2, n),
        ]
    ).astype(np.float32)
    assert detectar_degrau_experimental(chao, _plano_chao_simples()).detectado is False
    assert detectar_degrau_experimental(chao, None).detectado is False
    assert detectar_degrau_experimental(chao[:10], _plano_chao_simples()).detectado is False
    # Elevação acima do máximo (0,5 m) não é classificada como degrau
    alto = chao.copy()
    alto[:, 1] = 0.8  # ~0,7 m acima do chão
    assert detectar_degrau_experimental(alto, _plano_chao_simples()).detectado is False
