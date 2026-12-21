"""Testes da Etapa 4: funções puras de validação de campo (sem câmera)."""
from __future__ import annotations

import numpy as np
import pytest

from oculos_assistivos.depth.validation import (
    COLUNAS_VALIDACAO,
    erro_metrico_pct,
    formatar_ordem,
    formatar_resumo_pt,
    numero_ou_none,
    ordenar_zonas_por_proximidade,
    parse_ordem_zonas,
    resumir_validacao,
)


def _linha_dist(
    modelo: str, fita: float, estimada: float, bruto: float | None = None
) -> dict:
    return {
        "modelo": modelo,
        "tipo": "distancia",
        "distancia_fita_m": f"{fita:.3f}",
        "distancia_estimada_m": f"{estimada:.3f}",
        "profundidade_bruta": (
            f"{bruto:.4f}" if bruto is not None else f"{estimada:.4f}"
        ),
        "ordem_manual": "",
        "ordem_modelo": "",
    }


def _linha_ordem(modelo: str, manual: str, previsto: str) -> dict:
    return {
        "modelo": modelo,
        "tipo": "ordenacao",
        "distancia_fita_m": "",
        "distancia_estimada_m": "",
        "profundidade_bruta": "",
        "ordem_manual": manual,
        "ordem_modelo": previsto,
    }


def test_numero_ou_none_e_erro_metrico():
    assert numero_ou_none("1,5") == pytest.approx(1.5)
    assert numero_ou_none(" 2 ") == pytest.approx(2.0)
    assert numero_ou_none("") is None
    assert numero_ou_none("n/a") is None
    assert numero_ou_none("abc") is None
    assert numero_ou_none(float("nan")) is None
    assert numero_ou_none(None) is None
    assert numero_ou_none(3) == pytest.approx(3.0)
    assert erro_metrico_pct(1.1, 1.0) == pytest.approx(10.0)
    assert erro_metrico_pct(0.8, 1.0) == pytest.approx(20.0)
    assert erro_metrico_pct(1.0, 0.0) is None
    assert erro_metrico_pct(None, 1.0) is None


def test_parse_e_formatacao_de_ordem_de_zonas():
    assert parse_ordem_zonas("esquerda > frente > direita") == [
        "left",
        "center",
        "right",
    ]
    assert parse_ordem_zonas("left,center,right") == ["left", "center", "right"]
    assert parse_ordem_zonas("L/C/R") == ["left", "center", "right"]
    assert parse_ordem_zonas("frente>esquerda>direita") == [
        "center",
        "left",
        "right",
    ]
    assert parse_ordem_zonas("left>center") is None
    assert parse_ordem_zonas("left>center>center") is None
    assert parse_ordem_zonas("foo>bar>baz") is None
    assert parse_ordem_zonas("") is None
    assert parse_ordem_zonas(None) is None
    assert formatar_ordem(["left", "center", "right"]) == "left>center>right"
    assert formatar_ordem(("right", "left", "center")) == "right>left>center"
    assert formatar_ordem(None) == ""


def test_ordenar_zonas_por_proximidade_maior_valor_mais_perto():
    mapa = np.zeros((120, 160), dtype=np.float32)
    mapa[:, :53] = 0.9  # esquerda mais perto
    mapa[:, 53:106] = 0.4
    mapa[:, 106:] = 0.1
    assert ordenar_zonas_por_proximidade(mapa) == ["left", "center", "right"]

    invertido = np.zeros((120, 160), dtype=np.float32)
    invertido[:, :53] = 0.1
    invertido[:, 53:106] = 0.4
    invertido[:, 106:] = 0.9
    assert ordenar_zonas_por_proximidade(invertido) == ["right", "center", "left"]

    empate = np.full((120, 160), 0.5, dtype=np.float32)
    assert ordenar_zonas_por_proximidade(empate) == ["left", "center", "right"]
    assert ordenar_zonas_por_proximidade(np.zeros((0, 0), dtype=np.float32)) == []
    assert len(COLUNAS_VALIDACAO) >= 12


def test_resumir_validacao_criterios_erro_e_ordenacao():
    erros = [0.10, 0.20, 0.25, 0.05, 0.15, 0.35]
    fitas = [0.7, 1.0, 1.5, 2.0, 2.5, 3.0]
    linhas = []
    for fita, erro in zip(fitas, erros):
        estimada = fita * (1.0 + erro)
        linhas.append(_linha_dist("dav2_metric_indoor_small", fita, estimada))
    padrao = "left>center>right"
    for i in range(5):
        linhas.append(_linha_ordem("dav2_metric_indoor_small", padrao, padrao))
    linhas.append(
        _linha_ordem("dav2_metric_indoor_small", padrao, "center>left>right")
    )
    for i in range(2):
        linhas.append(_linha_ordem("midas_small", padrao, padrao))
    for i in range(4):
        linhas.append(_linha_ordem("midas_small", padrao, "right>center>left"))

    resumo = resumir_validacao(linhas)
    assert resumo["n_linhas_total"] == len(linhas)
    bom = resumo["modelos"]["dav2_metric_indoor_small"]
    assert bom["metrico_0p7_3m"]["n"] == 6
    assert bom["metrico_0p7_3m"]["erro_mediano_rel_pct"] == pytest.approx(17.5)
    assert bom["metrico_0p7_3m"]["pct_dentro_30"] == pytest.approx(83.3)
    assert bom["ordenacao"]["n"] == 6
    assert bom["ordenacao"]["concordancia_exata_pct"] == pytest.approx(83.3)
    assert bom["criterios"]["erro_metrico_mediano_ate_30pct"] is True
    assert bom["criterios"]["ordenacao_exata_ate_80pct"] is True
    assert bom["criterios"]["coleta_suficiente_para_decisao"] is True
    assert bom["pronto_para_meta"] is True

    ruim = resumo["modelos"]["midas_small"]
    assert ruim["metrico_0p7_3m"]["n"] == 0
    assert ruim["ordenacao"]["concordancia_exata_pct"] == pytest.approx(33.3)
    assert ruim["criterios"]["ordenacao_exata_ate_80pct"] is False
    assert ruim["pronto_para_meta"] is False

    texto = formatar_resumo_pt(resumo)
    assert "[dav2_metric_indoor_small]" in texto
    assert "[midas_small]" in texto
    assert "Critérios" in texto
    assert "17.5%" in texto
    assert resumo["metas"]["erro_metrico_mediano_pct_max"] == pytest.approx(30.0)
    assert resumo["metas"]["ordenacao_exata_pct_min"] == pytest.approx(80.0)

    vazio = resumir_validacao([])
    assert vazio["n_linhas_total"] == 0
    assert vazio["modelos"] == {}
    assert "Nenhum modelo" in formatar_resumo_pt(vazio)
