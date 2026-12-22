"""Testes da orientação por destino pedido ("preciso chegar na porta")."""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]  # oculos-assistivos-mvp/
BACK_END = ROOT / "scripts" / "semana5" / "back_end_guia.py"


@pytest.fixture(scope="module")
def back_end():
    spec = importlib.util.spec_from_file_location(
        "back_end_guia_destino", BACK_END
    )
    if spec is None or spec.loader is None:  # pragma: no cover
        pytest.skip("back_end_guia.py indisponível")
    modulo = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = modulo
    try:
        spec.loader.exec_module(modulo)
    except Exception as exc:  # pragma: no cover - dependências opcionais
        pytest.skip(f"back_end_guia.py não importável: {exc}")
    return modulo


def _obs(
    classe: str,
    *,
    zona: str = "center",
    distancia: float = 2.0,
    conf: float = 0.8,
    rel: float = 0.5,
):
    return SimpleNamespace(
        class_name=classe,
        zone=zona,
        distance_m=distancia,
        confidence=conf,
        rel_proximity=rel,
        distance_is_metric=False,
    )


def test_detectar_destino_pedido_reconhece_pedidos_e_continuacoes(back_end):
    detectar = back_end.detectar_destino_pedido

    porta = detectar("Eu preciso chegar na porta, me ajude.")
    assert porta is not None and porta["rotulo"] == "porta"
    assert "door" in porta["classes"]

    mesa = detectar("Quero ir para a mesa")
    assert mesa is not None and mesa["rotulo"] == "mesa"
    assert set(mesa["classes"]) >= {"dining table", "desk"}

    banheiro = detectar("me leve até o banheiro")
    assert banheiro is not None and banheiro["rotulo"] == "banheiro"
    assert "toilet" in banheiro["classes"]

    # Continuações usam o destino ativo já guardado.
    for fala in ("e agora?", "e agora Matt?", "tem algo no caminho?", "me ajude"):
        continuacao = detectar(fala, porta)
        assert continuacao is not None, fala
        assert continuacao["rotulo"] == "porta"

    # Frase cotidiana não vira pedido de destino nem puxa o destino ativo.
    assert detectar("Qual a cor da camisa?", porta) is None
    assert detectar("O que você está vendo?", porta) is None
    assert detectar("A porta está aberta", porta) is None
    assert detectar("e agora?", None) is None

    # Encerramento do trajeto limpa o destino ativo.
    assert detectar("cheguei", porta) == {"limpar": True}
    assert detectar("pode parar", porta) == {"limpar": True}
    assert detectar("cancela", porta) == {"limpar": True}


def test_descrever_destino_encontrado_orienta_passo_a_passo(back_end):
    destino = {
        "chave": "porta",
        "rotulo": "porta",
        "classes": ["door"],
    }
    obstaculos = [
        _obs("door", zona="left", distancia=1.5, conf=0.9, rel=0.5),
        _obs("chair", zona="left", distancia=1.0, conf=0.8, rel=0.8),
        _obs("person", zona="center", distancia=2.2, conf=0.8, rel=0.2),
    ]
    texto = back_end.descrever_destino(destino, obstaculos)
    assert "Destino pedido: porta." in texto
    assert "encontrado" in texto
    assert "à esquerda" in texto
    assert "aparentemente perto" in texto
    assert "cadeira" in texto
    assert "gire devagar o corpo para a esquerda" in texto
    assert "bengala ou cão-guia" in texto
    # Nunca promete segurança nem usa termos proibidos.
    for proibido in ("pode seguir", "caminho livre", "é seguro", "muito perto"):
        assert proibido not in texto.lower()


def test_descrever_destino_nao_encontrado_nao_inventa_direcao(back_end):
    destino = {"chave": "porta", "rotulo": "porta", "classes": ["door"]}
    texto = back_end.descrever_destino(
        destino, [_obs("book", zona="right", distancia=1.0)]
    )
    assert "Destino pedido: porta." in texto
    assert "não identificou" in texto
    assert "girar devagar" in texto
    assert "perguntar de novo" in texto
    assert "à esquerda" not in texto and "à direita" not in texto

    # Sem obstáculos ou destino inválido também não inventa nada.
    assert "não identificou" in back_end.descrever_destino(destino, [])
    assert back_end.descrever_destino(None, []) is None


def test_contexto_inclui_destino_ativo_e_regra_de_conducao(back_end):
    estado = back_end.estado
    campos = (
        "camera_ativa",
        "descricao_camera",
        "camera_frame_ts",
        "orientacao_caminho",
        "depth_status",
        "motion_status",
        "destino_ativo",
        "destino_ativo_ts",
        "guia_destino",
        "ultimos_obstaculos",
    )
    salvo = {campo: getattr(estado, campo) for campo in campos}
    try:
        estado.camera_ativa = True
        estado.descricao_camera = (
            "Câmera ativa. Objetos detectados (detecção automática aproximada): "
            "porta à esquerda, aparentemente perto."
        )
        estado.camera_frame_ts = time.time()
        estado.orientacao_caminho = "Há mais espaço aparente à direita."
        estado.depth_status = {"modelo": "dav2_small", "is_metric": False}
        estado.motion_status = {"approaching": False}
        estado.destino_ativo = {
            "chave": "porta",
            "rotulo": "porta",
            "classes": ["door"],
        }
        estado.destino_ativo_ts = time.time()
        estado.ultimos_obstaculos = [
            _obs("door", zona="left", distancia=1.5, rel=0.5)
        ]
        estado.guia_destino = back_end.descrever_destino(
            estado.destino_ativo, estado.ultimos_obstaculos
        )

        texto = back_end._montar_texto_com_contexto("e agora?")
        assert "Pedido de destino ativo: porta." in texto
        assert "Orientação para o destino: " in texto
        assert "gire devagar o corpo para a esquerda" in texto
        assert "Condução a destino:" in texto
        assert "nunca diga que o caminho está livre" in texto
        assert texto.rstrip().endswith("Pedido do usuário: e agora?")

        # Destino expirado não aparece mais no contexto.
        estado.destino_ativo_ts = time.time() - back_end._DESTINO_TTL_S - 1.0
        expirado = back_end._montar_texto_com_contexto("e agora?")
        assert "Pedido de destino ativo" not in expirado
    finally:
        for campo, valor in salvo.items():
            setattr(estado, campo, valor)


def test_falar_ativa_continua_e_encerra_destino(back_end, monkeypatch):
    from fastapi.testclient import TestClient

    estado = back_end.estado
    campos = (
        "camera_ativa",
        "descricao_camera",
        "camera_frame_ts",
        "orientacao_caminho",
        "depth_status",
        "motion_status",
        "frame_limpo",
        "frame_limpo_ts",
        "qualidade_status",
        "destino_ativo",
        "destino_ativo_ts",
        "guia_destino",
        "ultimos_obstaculos",
        "agente",
    )
    salvo = {campo: getattr(estado, campo) for campo in campos}
    falas: list[str] = []

    class _FakeAgente:
        def falar(self, texto, voice_id=None):
            falas.append(texto)
            return True

    try:
        estado.camera_ativa = True
        estado.descricao_camera = (
            "Câmera ativa. Objetos detectados (detecção automática aproximada): "
            "porta à esquerda, aparentemente perto."
        )
        estado.camera_frame_ts = time.time()
        estado.orientacao_caminho = "Há mais espaço aparente à direita."
        estado.depth_status = {"modelo": "dav2_small", "is_metric": False}
        estado.motion_status = {"approaching": False}
        estado.frame_limpo = None
        estado.frame_limpo_ts = 0.0
        estado.qualidade_status = None
        estado.destino_ativo = None
        estado.destino_ativo_ts = 0.0
        estado.guia_destino = None
        estado.ultimos_obstaculos = [
            _obs("door", zona="left", distancia=1.5, rel=0.5)
        ]
        estado.agente = _FakeAgente()
        chamadas_vlm: list = []
        monkeypatch.setattr(
            back_end,
            "_consultar_vlm",
            lambda *a, **k: chamadas_vlm.append(a) or None,
        )
        client = TestClient(back_end.app)

        r1 = client.post(
            "/falar", json={"texto": "Eu preciso chegar na porta, me ajude."}
        )
        assert r1.status_code == 200
        assert chamadas_vlm == []
        assert estado.destino_ativo is not None
        assert estado.destino_ativo["rotulo"] == "porta"
        assert "Pedido de destino ativo: porta." in falas[-1]
        assert "Orientação para o destino: " in falas[-1]
        assert "gire devagar o corpo para a esquerda" in falas[-1]

        dados = json.loads(client.get("/status").content)
        assert dados["destino_ativo"] == "porta"
        assert "Destino pedido: porta." in dados["guia_destino"]

        r2 = client.post("/falar", json={"texto": "e agora?"})
        assert r2.status_code == 200
        assert "Pedido de destino ativo: porta." in falas[-1]
        assert estado.destino_ativo["rotulo"] == "porta"

        r3 = client.post("/falar", json={"texto": "cheguei"})
        assert r3.status_code == 200
        assert estado.destino_ativo is None
        assert estado.guia_destino is None
        assert "Pedido de destino ativo" not in falas[-1]
    finally:
        for campo, valor in salvo.items():
            setattr(estado, campo, valor)
