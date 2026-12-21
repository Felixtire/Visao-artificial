"""Testes da camada de profundidade (Etapa 1): convenção e wrappers."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from oculos_assistivos.depth import (
    DepthAnythingSource,
    DepthFrame,
    DepthSource,
    MiDaSSource,
    montar_depth_frame,
    normalizar_profundidade,
    resolver_device,
)


def test_normalizar_profundidade_preserva_ordem_maior_mais_longe():
    mapa = np.tile(np.linspace(2.0, 8.0, 64, dtype=np.float32), (32, 1))
    rel = normalizar_profundidade(mapa)
    assert rel.dtype == np.float32
    assert rel.shape == mapa.shape
    assert rel.min() >= 0.0 and rel.max() <= 1.0
    assert rel[:, -1].mean() > rel[:, 0].mean()  # 8 m > 2 m em depth_rel
    # Percentis 2/98: extremos ficam em 0 e 1 sem achatar o meio.
    assert rel[0, 40] > 0.4


def test_normalizar_profundidade_mapa_constante_e_ruido():
    assert np.all(normalizar_profundidade(np.full((4, 4), 7.0)) == 0.0)
    vazio = normalizar_profundidade(np.zeros((0, 0), dtype=np.float32))
    assert vazio.size == 0
    com_nan = normalizar_profundidade(np.array([[np.nan, 1.0], [2.0, np.inf]]))
    assert np.isfinite(com_nan).all()
    assert com_nan.max() <= 1.0 and com_nan.min() >= 0.0


def test_depth_frame_rel_e_mapa_inverso_legado():
    rel = np.array([[0.0, 0.25], [0.5, 1.0]], dtype=np.float32)
    frame = DepthFrame(depth_rel=rel, source="teste", infer_ms=12.5)
    assert frame.shape == (2, 2)
    assert frame.height == 2 and frame.width == 2
    assert frame.is_metric is False and frame.depth_m is None
    legado = frame.para_mapa_inverso_legado()
    assert legado.dtype == np.float32
    # Legado (spatial): maior = mais perto.
    np.testing.assert_allclose(legado, 1.0 - rel)
    assert legado[0, 0] > legado[1, 1]


def test_depth_frame_metric_exige_metros_e_formato_compativel():
    rel = np.zeros((4, 4), dtype=np.float32)
    with pytest.raises(ValueError):
        DepthFrame(depth_rel=rel, is_metric=True, depth_m=None)
    with pytest.raises(ValueError):
        DepthFrame(
            depth_rel=rel,
            is_metric=True,
            depth_m=np.ones((2, 2), dtype=np.float32),
        )
    metros = np.ones((4, 4), dtype=np.float32) * 2.5
    frame = DepthFrame(depth_rel=rel, is_metric=True, depth_m=metros)
    assert frame.is_metric and frame.depth_m is not None
    assert frame.depth_m.shape == (4, 4)
    # Fora do modo métrico, metros não confiáveis são descartados.
    descartado = DepthFrame(depth_rel=rel, is_metric=False, depth_m=metros)
    assert descartado.depth_m is None


def test_montar_depth_frame_relativo_e_metrico():
    mapa = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    rel = montar_depth_frame(
        mapa, is_metric=False, source="dav2_small", timestamp=1.5, infer_ms=20.0
    )
    assert rel.is_metric is False and rel.depth_m is None
    assert rel.source == "dav2_small" and rel.timestamp == 1.5
    assert rel.infer_ms == 20.0
    assert rel.depth_rel[1, 1] > rel.depth_rel[0, 0]

    met = montar_depth_frame(
        np.array([[np.nan, -2.0], [1.5, 4.0]], dtype=np.float32),
        is_metric=True,
        source="dav2_metric_indoor_small",
    )
    assert met.is_metric and met.depth_m is not None
    assert np.isfinite(met.depth_m).all()
    assert met.depth_m.min() >= 1e-3
    assert met.depth_m[0, 0] == pytest.approx(1e-3)
    assert met.depth_m[1, 1] == pytest.approx(4.0)
    assert met.depth_rel[1, 1] > met.depth_rel[1, 0]


def test_resolver_device_cpu_auto_e_cuda_sem_gpu(monkeypatch):
    assert resolver_device("cpu") == "cpu"
    monkeypatch.setenv("OCULOS_DEPTH_DEVICE", "cpu")
    assert resolver_device(None) == "cpu"
    monkeypatch.setenv("OCULOS_DEPTH_DEVICE", "auto")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolver_device(None) == "cpu"
    with pytest.raises(RuntimeError):
        resolver_device("cuda")


def test_sources_satisfazem_protocolo_depth_source():
    assert isinstance(MiDaSSource(), DepthSource)
    assert isinstance(
        DepthAnythingSource("x/y", nome="dav2_small", metrico=False), DepthSource
    )


def _fake_transform(_frame):
    return torch.zeros((1, 3, 16, 16), dtype=torch.float32)


class _FakeMidas(torch.nn.Module):
    def forward(self, _entrada):
        # Disparidade: canto superior esquerdo mais perto (maior).
        base = torch.linspace(10.0, 1.0, 16 * 16).reshape(1, 16, 16)
        return base


def test_midas_source_inverte_para_maior_mais_longe():
    src = MiDaSSource()
    src._model = _FakeMidas()
    src._transform = _fake_transform
    src._device = "cpu"
    frame = np.zeros((4, 6, 3), dtype=np.uint8)
    df = src.ler(frame, timestamp=2.0)
    assert df.source == "midas_small"
    assert df.is_metric is False and df.depth_m is None
    assert df.shape == (4, 6)
    # Onde o MiDaS dizia "mais perto" (valor alto), depth_rel deve ser menor.
    assert df.depth_rel[0, 0] < df.depth_rel[-1, -1]


class _FakeProcessor:
    def __call__(self, images, return_tensors="pt"):
        return {"pixel_values": torch.zeros((1, 3, 16, 16), dtype=torch.float32)}


class _FakeDepthAnything(torch.nn.Module):
    def __init__(self, valores):
        super().__init__()
        self.valores = torch.tensor(valores, dtype=torch.float32)

    def forward(self, pixel_values):
        b = pixel_values.shape[0]
        return SimpleNamespace(predicted_depth=self.valores.repeat(b, 1, 1))


def _instancia_fake(source: DepthAnythingSource, valores):
    source._processor = _FakeProcessor()
    source._model = _FakeDepthAnything(valores)
    source._device = "cpu"
    return source


def test_depth_anything_relativo_inverte_disparidade():
    # Gradiente 1..4 (maior = mais perto no DAv2 relativo).
    src = _instancia_fake(DepthAnythingSource("repo", nome="dav2_small"), [[1.0, 4.0]])
    frame = np.zeros((4, 6, 3), dtype=np.uint8)
    df = src.ler(frame)
    assert df.is_metric is False and df.depth_m is None
    assert df.source == "dav2_small"
    assert df.shape == (4, 6)
    # Disparidade alta à direita -> após inverter, a coluna esquerda fica mais
    # longe (maior). A interpolação bicúbica apenas suaviza a rampa 1->4.
    assert df.depth_rel[-1, 0] > df.depth_rel[-1, -1]


def test_depth_anything_metrico_mantem_metros_sem_inverter():
    src = _instancia_fake(
        DepthAnythingSource("repo", nome="dav2_metric_indoor_small", metrico=True),
        [[1.0, 2.0, 3.0, 4.0]],
    )
    frame = np.zeros((4, 6, 3), dtype=np.uint8)
    df = src.ler(frame)
    assert df.is_metric is True and df.depth_m is not None
    assert df.source == "dav2_metric_indoor_small"
    assert df.depth_m.shape == (4, 6)
    # Métrico NÃO inverte: 4 m à direita é mais longe que 1 m à esquerda.
    assert df.depth_m[:, -1].mean() > df.depth_m[:, 0].mean()
    assert df.depth_rel[:, -1].mean() > df.depth_rel[:, 0].mean()
    assert 0.9 <= float(df.depth_m.mean()) <= 4.1
