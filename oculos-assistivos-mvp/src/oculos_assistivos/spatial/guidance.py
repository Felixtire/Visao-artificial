"""Orientação aproximada de caminho (esquerda/frente/direita) em pt-BR.

Funções puras compartilhadas pelo back-end e pelos testes:
- `proximidade_pt`: descreve um obstáculo (metros aproximados se métrico,
  qualitativo se relativo — nunca inventa metros sem escala).
- `ocupacao_zonas_caminho`: heurística simples de ocupação por terço do quadro.
- `descrever_caminho`: texto de orientação sempre com linguagem de aproximação
  e recomendação de bengala/cão-guia. Nunca afirma que o caminho está liberado
  ou isento de risco (as palavras de garantia são deliberadamente evitadas).
"""

from __future__ import annotations

import numpy as np

from ..depth.base import DepthFrame
from .alerts import class_pt, proximidade_relativa_pt

FRASE_SEGURANCA_CAMINHO = (
    "Orientação aproximada: a câmera estima aproximadamente o espaço visível, "
    "não vê todo o chão e pode haver obstáculos não detectados; "
    "use bengala ou cão-guia."
)

_ZONAS_CAMINHO = ("left", "center", "right")
_ZONA_CAMINHO_PT = {
    "left": "à esquerda",
    "center": "à frente",
    "right": "à direita",
}
_DISTANCIA_BLOQUEIO_M = 2.5


def proximidade_pt(o) -> str:
    """Descreve a proximidade de um obstáculo de forma honesta.

    Com escala métrica (`distance_is_metric=True`) informa metros aproximados;
    sem escala usa apenas termos qualitativos e aproximados (a profundidade
    relativa é normalizada por frame, então não há como afirmar "muito perto").
    """
    if getattr(o, "distance_is_metric", False):
        return f"a aproximadamente {float(o.distance_m):.1f} metros"
    return proximidade_relativa_pt(getattr(o, "rel_proximity", 0.0))


def mapa_proximidade_legado(depth_ref: DepthFrame | np.ndarray) -> np.ndarray:
    """Converte entrada (DepthFrame ou mapa) para o mapa de proximidade 0..1.

    O mapa devolvido tem valores maiores = mais perto (convenção da heurística
    de ocupação). Para `DepthFrame`, usa `1 - depth_rel` (canônico: 0 perto,
    1 longe). Para `np.ndarray`, assume o mapa legado invertido já cru/normalizado.
    """
    if isinstance(depth_ref, DepthFrame):
        rel = np.clip(np.asarray(depth_ref.depth_rel, dtype=np.float32), 0.0, 1.0)
        return (1.0 - rel).astype(np.float32)
    return np.asarray(depth_ref, dtype=np.float32)


def ocupacao_zonas_caminho(
    depth_ref: DepthFrame | np.ndarray, obstaculos
) -> tuple[dict[str, float], dict[str, float]]:
    """Estima o quanto cada terço do quadro (esq./frente/dir.) parece ocupado.

    Retorna `(ocupacao_normalizada, profundidade_inversa_bruta)`:
    - normalizada 0..1: 0 = área ao fundo, 1 = algo muito próximo; verifica se a
      direção tem folga absoluta e compara com o detector;
    - bruta (maior = mais perto): mede a separação relativa entre as zonas sem a
      compressão min-max do quadro.

    A faixa central (35% a 80% da altura) evita teto e chão imediato. É uma pista
    aproximada, sem escala métrica garantida e sem garantia sobre obstáculos não
    detectados.
    """
    depth_map = mapa_proximidade_legado(depth_ref)
    if depth_map.ndim != 2 or depth_map.size == 0:
        return {}, {}
    h, w = depth_map.shape[:2]
    y0 = int(h * 0.35)
    y1 = max(int(h * 0.80), y0 + 1)
    banda = depth_map[y0:y1, :].astype(np.float32)
    if banda.size == 0:
        return {}, {}
    lo, hi = np.percentile(banda, [10, 90])
    norm = np.clip((banda - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0)
    terco = max(1, w // 3)
    recortes = {
        "left": (banda[:, :terco], norm[:, :terco]),
        "center": (banda[:, terco : 2 * terco], norm[:, terco : 2 * terco]),
        "right": (banda[:, 2 * terco :], norm[:, 2 * terco :]),
    }
    ocupacao = {
        z: float(np.percentile(rec_n, 75))
        for z, (_, rec_n) in recortes.items()
        if rec_n.size
    }
    bruta = {
        z: float(np.percentile(rec_b, 75))
        for z, (rec_b, _) in recortes.items()
        if rec_b.size
    }
    # Objeto detectado relativamente perto também conta como ocupação da zona.
    for o in obstaculos or []:
        z = getattr(o, "zone", None)
        if z in ocupacao and float(getattr(o, "rel_proximity", 0.0)) >= 0.45:
            ocupacao[z] = max(ocupacao[z], float(o.rel_proximity))
    return ocupacao, bruta


def _zona_bloqueada(o) -> bool:
    if getattr(o, "zone", None) not in _ZONAS_CAMINHO:
        return False
    if getattr(o, "distance_is_metric", False):
        return float(o.distance_m) <= _DISTANCIA_BLOQUEIO_M
    return float(getattr(o, "rel_proximity", 0.0)) >= 0.45


def descrever_caminho(
    depth_ref: DepthFrame | np.ndarray,
    obstaculos,
    geometria=None,
) -> str:
    """Monta a orientação aproximada de caminho para o guia de voz.

    Nunca afirma que o caminho está desimpedido ou isento de risco: indica onde
    há objetos conhecidos, qual direção parece ter mais espaço na câmera e,
    quando disponível, distâncias aproximadas (`geometria` métrica) e possível
    degrau experimental. Sempre encerra com `FRASE_SEGURANCA_CAMINHO`.
    """
    obstaculos = list(obstaculos or [])
    por_zona: dict[str, list] = {z: [] for z in _ZONAS_CAMINHO}
    for o in obstaculos:
        if getattr(o, "zone", None) in por_zona:
            por_zona[o.zone].append(o)

    partes_obs = []
    for z in _ZONAS_CAMINHO:
        if por_zona[z]:
            mais_perto = min(por_zona[z], key=lambda o: o.distance_m)
            partes_obs.append(
                f"{_ZONA_CAMINHO_PT[z]} há {class_pt(mais_perto.class_name)} "
                f"({proximidade_pt(mais_perto)})"
            )
        else:
            partes_obs.append(f"{_ZONA_CAMINHO_PT[z]} nenhum objeto identificado")

    frase = "Objetos por direção: " + "; ".join(partes_obs) + "."
    bloqueadas = {o.zone for o in obstaculos if _zona_bloqueada(o)}
    try:
        ocupacao, bruta = ocupacao_zonas_caminho(depth_ref, obstaculos)
    except Exception:
        ocupacao, bruta = {}, {}
    candidatas = [
        z for z in _ZONAS_CAMINHO if z in ocupacao and z not in bloqueadas
    ]
    if len(ocupacao) == 3 and candidatas:
        # Entre as direções sem obstáculo detectado perto, escolhe a de menor
        # ocupação; exige folga absoluta e separação relativa clara.
        melhor = min(candidatas, key=lambda z: ocupacao[z])
        outras = [z for z in _ZONAS_CAMINHO if z != melhor]
        segunda = min(outras, key=lambda z: ocupacao[z])
        razao = bruta.get(segunda, 0.0) / max(bruta.get(melhor, 0.0), 1e-6)
        pior = max(_ZONAS_CAMINHO, key=lambda z: ocupacao[z])
        if ocupacao[melhor] <= 0.65 and razao >= 1.20:
            frase += (
                f" A câmera indica mais espaço aparente {_ZONA_CAMINHO_PT[melhor]}"
                f" (região mais ocupada: {_ZONA_CAMINHO_PT[pior]})."
            )
        else:
            frase += " A câmera não identifica uma direção com mais espaço aparente."
    else:
        frase += " A câmera não identifica uma direção com mais espaço aparente."

    if geometria is not None:
        try:
            distancias = geometria.grade.distancia_minima_por_zona()
        except Exception:
            distancias = {}
        if distancias:
            trechos = [
                f"{_ZONA_CAMINHO_PT[z]} ~{float(distancias[z]):.1f} m"
                for z in _ZONAS_CAMINHO
                if z in distancias
            ]
            if trechos:
                nota = (
                    ""
                    if getattr(geometria, "floor_detectado", False)
                    else " (altura de câmera assumida, experimental)"
                )
                frase += (
                    " Distâncias aproximadas por direção até pontos acima do chão: "
                    + "; ".join(trechos)
                    + nota
                    + "."
                )
        degrau = getattr(geometria, "degrau", None)
        if degrau is not None and getattr(degrau, "detectado", False):
            mensagem = getattr(degrau, "mensagem", "")
            if mensagem:
                frase += " " + mensagem

    frase += " " + FRASE_SEGURANCA_CAMINHO
    return frase
