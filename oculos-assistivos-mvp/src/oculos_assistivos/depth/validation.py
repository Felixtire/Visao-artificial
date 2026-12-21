"""Funções de apoio à validação de campo da profundidade (Etapa 4).

Puras (sem câmera/modelos) para permitir testes e análise offline dos CSVs
gerados por `scripts/semana5/validar_profundidade_campo.py`.

Critérios do plano (metas):
- erro métrico mediano ≤ 30% na faixa de 0,7–3,0 m (vs fita métrica);
- concordância de ordenação entre terços ≥ 80% vs referência manual.

Os resultados são sempre aproximados e não substituem a coleta presencial.
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

ZONAS_VALIDACAO = ("left", "center", "right")
_ALIASES_ZONA = {
    "left": "left",
    "esquerda": "left",
    "l": "left",
    "center": "center",
    "centro": "center",
    "frente": "center",
    "c": "center",
    "right": "right",
    "direita": "right",
    "r": "right",
}

COLUNAS_VALIDACAO = [
    "data_hora",
    "trajeto",
    "modelo",
    "is_metric",
    "tipo",
    "distancia_fita_m",
    "distancia_estimada_m",
    "profundidade_bruta",
    "erro_abs_m",
    "erro_rel_pct",
    "ordem_manual",
    "ordem_modelo",
    "observacao",
]

FAIXA_METRICA_MIN_M = 0.7
FAIXA_METRICA_MAX_M = 3.0
META_ERRO_MEDIANO_PCT = 30.0
META_ORDENACAO_PCT = 80.0


def numero_ou_none(valor: Any) -> float | None:
    """Converte célula CSV em float finito; vazio/n/a/inválido -> None."""
    if valor is None:
        return None
    if isinstance(valor, (int, float, np.floating, np.integer)):
        x = float(valor)
        return x if math.isfinite(x) else None
    texto = str(valor).strip()
    if not texto or texto.lower() in {"n/a", "na", "none", "-", "nan", "inf"}:
        return None
    try:
        x = float(texto.replace(",", "."))
    except ValueError:
        return None
    return x if math.isfinite(x) else None


def parse_ordem_zonas(texto: Any) -> list[str] | None:
    """Interpreta `left>center>right`/`esquerda, frente, direita` (3 zonas)."""
    if texto is None:
        return None
    bruto = str(texto).strip().lower()
    if not bruto:
        return None
    tokens = [t for t in re.split(r"[\s,>;|/]+", bruto) if t]
    zonas: list[str] = []
    for token in tokens:
        zona = _ALIASES_ZONA.get(token)
        if zona is None:
            return None
        zonas.append(zona)
    if len(zonas) != 3 or set(zonas) != set(ZONAS_VALIDACAO):
        return None
    return zonas


def formatar_ordem(ordem: list[str] | tuple[str, ...] | None) -> str:
    if not ordem:
        return ""
    return ">".join(str(z) for z in ordem)


def ordenar_zonas_por_proximidade(
    mapa_proximidade: np.ndarray,
    faixa_y: tuple[float, float] = (0.35, 0.80),
) -> list[str]:
    """Ordena left/center/right da mais próxima para a mais distante.

    Recebe um mapa de *proximidade* (valor maior = mais perto), como
    `spatial.guidance.mapa_proximidade_legado(DepthFrame)`. Usa o percentil 75
    do terço central vertical (35–80% da altura), mesma heurística do guia.
    """
    arr = np.asarray(mapa_proximidade, dtype=np.float32)
    if arr.ndim != 2 or arr.size == 0:
        return []
    h, w = arr.shape
    y0 = int(h * float(faixa_y[0]))
    y1 = max(int(h * float(faixa_y[1])), y0 + 1)
    banda = arr[y0 : min(h, y1), :]
    if banda.size == 0:
        return []
    terco = max(1, w // 3)
    faixas = {
        "left": banda[:, :terco],
        "center": banda[:, terco : 2 * terco],
        "right": banda[:, 2 * terco :],
    }
    valores: dict[str, float] = {}
    for zona, faixa in faixas.items():
        if faixa.size == 0:
            return []
        valores[zona] = float(np.percentile(faixa, 75))
    return sorted(
        ZONAS_VALIDACAO,
        key=lambda z: (-valores[z], ZONAS_VALIDACAO.index(z)),
    )


def erro_metrico_pct(estimada_m: float | None, fita_m: float | None) -> float | None:
    if estimada_m is None or fita_m is None:
        return None
    if not (math.isfinite(estimada_m) and math.isfinite(fita_m)):
        return None
    if fita_m <= 0 or estimada_m <= 0:
        return None
    return abs(estimada_m - fita_m) / fita_m * 100.0


def _resumo_metrico(linhas: list[dict[str, Any]]) -> dict[str, Any]:
    erros_abs: list[float] = []
    erros_rel: list[float] = []
    for linha in linhas:
        fita = numero_ou_none(linha.get("distancia_fita_m"))
        estimada = numero_ou_none(linha.get("distancia_estimada_m"))
        if fita is None or estimada is None or fita <= 0 or estimada <= 0:
            continue
        erros_abs.append(abs(estimada - fita))
        erros_rel.append(abs(estimada - fita) / fita * 100.0)
    if not erros_rel:
        return {
            "n": 0,
            "erro_mediano_abs_m": None,
            "erro_mediano_rel_pct": None,
            "erro_max_rel_pct": None,
            "pct_dentro_30": None,
        }
    rel = np.asarray(erros_rel, dtype=np.float64)
    absv = np.asarray(erros_abs, dtype=np.float64)
    return {
        "n": int(rel.size),
        "erro_mediano_abs_m": round(float(np.median(absv)), 3),
        "erro_mediano_rel_pct": round(float(np.median(rel)), 2),
        "erro_max_rel_pct": round(float(np.max(rel)), 2),
        "pct_dentro_30": round(float(np.mean(rel <= 30.0)) * 100.0, 1),
    }


def _resumo_ordenacao(linhas: list[dict[str, Any]]) -> dict[str, Any]:
    n = exatas = top1 = pares_total = pares_ok = 0
    for linha in linhas:
        manual = parse_ordem_zonas(linha.get("ordem_manual"))
        modelo = parse_ordem_zonas(linha.get("ordem_modelo"))
        if manual is None or modelo is None:
            continue
        n += 1
        if manual == modelo:
            exatas += 1
        if manual[0] == modelo[0]:
            top1 += 1
        rank_m = {z: i for i, z in enumerate(manual)}
        rank_p = {z: i for i, z in enumerate(modelo)}
        for i in range(len(ZONAS_VALIDACAO)):
            for j in range(i + 1, len(ZONAS_VALIDACAO)):
                a, b = ZONAS_VALIDACAO[i], ZONAS_VALIDACAO[j]
                pares_total += 1
                if (rank_m[a] < rank_m[b]) == (rank_p[a] < rank_p[b]):
                    pares_ok += 1
    if n == 0:
        return {
            "n": 0,
            "concordancia_exata_pct": None,
            "concordancia_pares_pct": None,
            "concordancia_top1_pct": None,
        }
    return {
        "n": n,
        "concordancia_exata_pct": round(exatas / n * 100.0, 1),
        "concordancia_pares_pct": round(
            pares_ok / max(pares_total, 1) * 100.0, 1
        ),
        "concordancia_top1_pct": round(top1 / n * 100.0, 1),
    }


def _monotonicidade(linhas: list[dict[str, Any]]) -> dict[str, Any]:
    """Concordância de ordem entre distância da fita e profundidade bruta."""
    amostras: list[tuple[float, float]] = []
    for linha in linhas:
        fita = numero_ou_none(linha.get("distancia_fita_m"))
        bruto = numero_ou_none(linha.get("profundidade_bruta"))
        if fita is None or bruto is None:
            continue
        amostras.append((fita, bruto))
    pares = acertos = 0
    for i in range(len(amostras)):
        for j in range(i + 1, len(amostras)):
            d1, p1 = amostras[i]
            d2, p2 = amostras[j]
            if d1 == d2 or p1 == p2:
                continue
            pares += 1
            if (d1 < d2) == (p1 < p2):
                acertos += 1
    if pares == 0:
        return {"n_pares": 0, "concordancia_pct": None}
    return {
        "n_pares": pares,
        "concordancia_pct": round(acertos / pares * 100.0, 1),
    }


def resumir_validacao(linhas: list[dict[str, Any]]) -> dict[str, Any]:
    """Agrupa linhas do CSV de campo por modelo e calcula os critérios."""
    por_modelo: dict[str, list[dict[str, Any]]] = {}
    for linha in linhas:
        modelo = str(linha.get("modelo") or "desconhecido").strip() or "desconhecido"
        por_modelo.setdefault(modelo, []).append(linha)

    def _resumo_grupo(grupo: list[dict[str, Any]]) -> dict[str, Any]:
        metricas = [
            r
            for r in grupo
            if str(r.get("tipo", "")).strip().lower() != "ordenacao"
        ]
        em_faixa = []
        for r in metricas:
            fita = numero_ou_none(r.get("distancia_fita_m"))
            if fita is not None and FAIXA_METRICA_MIN_M <= fita <= FAIXA_METRICA_MAX_M:
                em_faixa.append(r)
        todas_metricas = [
            r
            for r in metricas
            if numero_ou_none(r.get("distancia_fita_m")) is not None
            and numero_ou_none(r.get("distancia_estimada_m")) is not None
        ]
        ordenacao = [
            r
            for r in grupo
            if parse_ordem_zonas(r.get("ordem_manual")) is not None
            and parse_ordem_zonas(r.get("ordem_modelo")) is not None
        ]
        res_metrica = _resumo_metrico(em_faixa)
        res_metrica_todas = _resumo_metrico(todas_metricas)
        res_ord = _resumo_ordenacao(ordenacao)
        res_mono = _monotonicidade(metricas)
        erro_ok = (
            res_metrica["erro_mediano_rel_pct"] is not None
            and res_metrica["erro_mediano_rel_pct"] <= META_ERRO_MEDIANO_PCT
        )
        ordem_ok = (
            res_ord["concordancia_exata_pct"] is not None
            and res_ord["concordancia_exata_pct"] >= META_ORDENACAO_PCT
        )
        return {
            "n_linhas": len(grupo),
            "metrico_0p7_3m": res_metrica,
            "metrico_todas_faixas": res_metrica_todas,
            "ordenacao": res_ord,
            "monotonicidade_rel": res_mono,
            "criterios": {
                "erro_metrico_mediano_ate_30pct": bool(erro_ok),
                "ordenacao_exata_ate_80pct": bool(ordem_ok),
                "coleta_suficiente_para_decisao": bool(
                    res_metrica["n"] >= 6 and res_ord["n"] >= 6
                ),
            },
            "pronto_para_meta": bool(erro_ok and ordem_ok),
        }

    modelos = {m: _resumo_grupo(rs) for m, rs in sorted(por_modelo.items())}
    return {
        "n_linhas_total": len(linhas),
        "modelos": modelos,
        "geral": _resumo_grupo(linhas),
        "metas": {
            "erro_metrico_mediano_pct_max": META_ERRO_MEDIANO_PCT,
            "ordenacao_exata_pct_min": META_ORDENACAO_PCT,
            "faixa_metrica_m": [FAIXA_METRICA_MIN_M, FAIXA_METRICA_MAX_M],
        },
        "aviso": (
            "Análise matemática do CSV; a decisão final do modelo padrão exige "
            "coleta presencial com fita e referência manual (~20 trajetos)."
        ),
    }


def formatar_resumo_pt(resumo: dict[str, Any]) -> str:
    """Formata o resumo para o terminal em pt-BR."""
    linhas = [
        "Validação de campo — resumo (estimativas aproximadas)",
        f"Linhas analisadas: {resumo.get('n_linhas_total', 0)}",
    ]
    for modelo, dados in (resumo.get("modelos") or {}).items():
        met = dados.get("metrico_0p7_3m", {})
        ord_ = dados.get("ordenacao", {})
        mono = dados.get("monotonicidade_rel", {})
        crit = dados.get("criterios", {})
        linhas.append("")
        linhas.append(f"[{modelo}] linhas={dados.get('n_linhas', 0)}")
        if met.get("n"):
            linhas.append(
                f"  Métrico 0,7–3 m (n={met['n']}): erro mediano="
                f"{met['erro_mediano_rel_pct']}% | erro mediano abs="
                f"{met['erro_mediano_abs_m']} m | ≤30% em "
                f"{met['pct_dentro_30']}% dos casos"
            )
        else:
            linhas.append("  Métrico 0,7–3 m: sem amostras")
        if ord_.get("n"):
            linhas.append(
                f"  Ordenação (n={ord_['n']}): exata="
                f"{ord_['concordancia_exata_pct']}% | pares="
                f"{ord_['concordancia_pares_pct']}% | top1="
                f"{ord_['concordancia_top1_pct']}%"
            )
        else:
            linhas.append("  Ordenação: sem amostras")
        if mono.get("concordancia_pct") is not None:
            linhas.append(
                f"  Monotonicidade vs fita (pares={mono['n_pares']}): "
                f"{mono['concordancia_pct']}%"
            )
        linhas.append(
            "  Critérios: erro≤30%="
            f"{'sim' if crit.get('erro_metrico_mediano_ate_30pct') else 'não'}"
            " | ordenação≥80%="
            f"{'sim' if crit.get('ordenacao_exata_ate_80pct') else 'não'}"
            " | amostras suficientes="
            f"{'sim' if crit.get('coleta_suficiente_para_decisao') else 'não'}"
        )
    if not resumo.get("modelos"):
        linhas.append("Nenhum modelo encontrado no CSV.")
    linhas.append("")
    linhas.append(str(resumo.get("aviso", "")))
    return "\n".join(linhas)
