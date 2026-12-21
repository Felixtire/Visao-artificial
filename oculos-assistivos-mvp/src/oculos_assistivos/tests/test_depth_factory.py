"""Testes da fábrica de fontes de profundidade e do fallback MiDaS."""
import pytest

from oculos_assistivos.depth import (
    DepthAnythingSource,
    MiDaSSource,
    criar_depth_source,
    normalizar_nome_modelo,
    resolver_nome_modelo,
)
from oculos_assistivos.depth import factory as factory_mod


@pytest.mark.parametrize(
    ("nome", "esperado"),
    [
        ("midas_small", "midas_small"),
        ("MiDaS_small", "midas_small"),
        ("MiDaS-small", "midas_small"),
        ("dav2_small", "dav2_small"),
        ("Depth-Anything/Depth-Anything-V2-Small-hf", "dav2_small"),
        (
            "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
            "dav2_metric_indoor_small",
        ),
        ("dav2_metric_indoor", "dav2_metric_indoor_small"),
        ("dav2-metric-outdoor-small", "dav2_metric_outdoor_small"),
        (None, "dav2_small"),
        ("", "dav2_small"),
    ],
)
def test_normalizar_nome_modelo(nome, esperado):
    assert normalizar_nome_modelo(nome) == esperado


@pytest.mark.parametrize(
    "nome",
    ["inexistente", "depth-anything/Depth-Anything-V2-Base-hf", "dpt_large"],
)
def test_normalizar_nome_modelo_desconhecido(nome):
    with pytest.raises(ValueError):
        normalizar_nome_modelo(nome)


def test_resolver_nome_modelo_precedencia(monkeypatch):
    monkeypatch.setenv("OCULOS_DEPTH_MODEL", "midas_small")
    assert resolver_nome_modelo("dav2_small", None) == "dav2_small"
    assert resolver_nome_modelo(None, "MiDaS_small") == "midas_small"
    assert resolver_nome_modelo(None, None) == "midas_small"
    monkeypatch.setenv("OCULOS_DEPTH_MODEL", "dav2_metric_indoor_small")
    assert resolver_nome_modelo(None, None) == "dav2_metric_indoor_small"
    monkeypatch.delenv("OCULOS_DEPTH_MODEL", raising=False)
    assert resolver_nome_modelo(None, None) == "dav2_small"


def test_criar_depth_source_instancia_dav2_metrico_sem_carregar(monkeypatch):
    chamadas = []
    monkeypatch.setattr(DepthAnythingSource, "carregar", lambda self: chamadas.append(("carregar", self.nome)))
    fonte = criar_depth_source("dav2_metric_indoor_small", device="cpu")
    assert isinstance(fonte, DepthAnythingSource)
    assert fonte.metrico is True
    assert fonte.repo_id.endswith("Depth-Anything-V2-Metric-Indoor-Small-hf")
    assert chamadas == [("carregar", "dav2_metric_indoor_small")]


def test_criar_depth_source_fallback_para_midas_em_erro(monkeypatch):
    def falha_dav2(self):
        raise RuntimeError("sem internet / CUDA OOM")

    carregou_midas = []
    monkeypatch.setattr(DepthAnythingSource, "carregar", falha_dav2)
    monkeypatch.setattr(
        MiDaSSource,
        "carregar",
        lambda self: carregou_midas.append((self.model_name, self._device_pref)),
    )
    fonte = criar_depth_source("dav2_small", device="cpu")
    assert isinstance(fonte, MiDaSSource)
    assert fonte.nome == "midas_small"
    assert fonte.metrico is False
    assert carregou_midas == [("MiDaS_small", "cpu")]


def test_criar_depth_source_fallback_desligado_propaga_erro(monkeypatch):
    monkeypatch.setattr(
        DepthAnythingSource,
        "carregar",
        lambda self: (_ for _ in ()).throw(RuntimeError("falhou")),
    )
    with pytest.raises(RuntimeError):
        criar_depth_source("dav2_small", device="cpu", permitir_fallback=False)


def test_criar_depth_source_midas_com_erro_propaga(monkeypatch):
    monkeypatch.setattr(
        MiDaSSource,
        "carregar",
        lambda self: (_ for _ in ()).throw(RuntimeError("sem cache do MiDaS")),
    )
    with pytest.raises(RuntimeError):
        criar_depth_source("midas_small", device="cpu")


def test_criar_depth_source_aquecer_e_honra_env(monkeypatch):
    eventos = []
    monkeypatch.setenv("OCULOS_DEPTH_MODEL", "midas_small")
    monkeypatch.setattr(MiDaSSource, "carregar", lambda self: eventos.append("carregar"))
    monkeypatch.setattr(MiDaSSource, "aquecer", lambda self: eventos.append("aquecer"))
    fonte = criar_depth_source(None, device="cpu", aquecer=True)
    assert isinstance(fonte, MiDaSSource)
    assert eventos == ["carregar", "aquecer"]
    assert factory_mod.MODELO_PADRAO == "dav2_small"
