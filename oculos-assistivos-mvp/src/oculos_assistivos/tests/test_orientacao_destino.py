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


def test_pedido_orientacao_caminho_e_descricao_detalhada(back_end):
    estado = back_end.estado
    salvo = (
        estado.destino_ativo,
        estado.destino_ativo_ts,
        estado.orientacao_ativa_ts,
    )
    try:
        estado.destino_ativo = None
        estado.destino_ativo_ts = 0.0
        estado.orientacao_ativa_ts = 0.0

        for fala in (
            "Para onde eu vou?",
            "Qual o caminho agora?",
            "Tem algo no caminho?",
            "O que tem na minha frente?",
            "Me guie",
            "Como sigo?",
        ):
            assert back_end._eh_pedido_orientacao_caminho(fala) is True, fala
        for fala in (
            "Descreva o ambiente",
            "O que você está vendo?",
            "Qual a cor da camisa?",
            "cheguei",
            "pare",
        ):
            assert back_end._eh_pedido_orientacao_caminho(fala) is False, fala

        # Continuação só vale quando já existe orientação ativa.
        assert back_end._eh_pedido_orientacao_caminho("e agora?") is False
        estado.orientacao_ativa_ts = time.time()
        assert back_end._eh_pedido_orientacao_caminho("e agora?") is True

        assert back_end._pedido_descricao_detalhada(
            "Descreva o ambiente em detalhes"
        ) is True
        assert back_end._pedido_descricao_detalhada(
            "O que você está vendo?"
        ) is True
        assert back_end._pedido_descricao_detalhada(
            "Qual a cor da camisa?"
        ) is False
        assert back_end._pedido_descricao_detalhada(
            "Para onde eu vou?"
        ) is False
    finally:
        (
            estado.destino_ativo,
            estado.destino_ativo_ts,
            estado.orientacao_ativa_ts,
        ) = salvo


def test_contexto_formato_curto_por_padrao_e_detalhado_sob_pedido(back_end):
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
            "Câmera ativa. Pessoas detectadas agora: nenhuma (contagem "
            "aproximada). Outros objetos detectados: cadeira à frente, "
            "aparentemente perto."
        )
        estado.camera_frame_ts = time.time()
        estado.orientacao_caminho = (
            "Objetos por direção: à esquerda nenhum objeto identificado; "
            "à frente há cadeira (aparentemente perto); à direita nenhum "
            "objeto identificado. A câmera indica mais espaço aparente à "
            "direita. Orientação aproximada: use bengala ou cão-guia."
        )
        estado.depth_status = {"modelo": "dav2_small", "is_metric": False}
        estado.motion_status = {"approaching": False}
        estado.destino_ativo = None
        estado.destino_ativo_ts = 0.0
        estado.guia_destino = None
        estado.ultimos_obstaculos = [
            _obs("chair", zona="center", distancia=2.0, rel=0.5)
        ]

        curto = back_end._montar_texto_com_contexto("Para onde eu vou?")
        assert (
            "Formato: responda curto, em até 2 frases curtas (até 25 palavras)"
            in curto
        )
        assert "pediu descrição ou detalhes" not in curto

        detalhado = back_end._montar_texto_com_contexto(
            "Descreva o ambiente em detalhes"
        )
        assert "pediu descrição ou detalhes" in detalhado
        assert "até 3 frases curtas (até 50 palavras)" in detalhado

        proativo = back_end._montar_texto_com_contexto(
            "Atualização automática com detalhes nos bastidores.",
            formato_proativo=True,
        )
        assert "Formato desta atualização proativa" in proativo
        assert "até 18 palavras" in proativo

        apresentacao = back_end._montar_texto_com_contexto(
            "Apresente-se em até três frases.",
            formato_resposta=False,
        )
        assert "- Formato:" not in apresentacao
        assert "Formato desta atualização" not in apresentacao
    finally:
        for campo, valor in salvo.items():
            setattr(estado, campo, valor)


def test_proatividade_respeita_modo_mudanca_cooldown_e_estado(back_end, monkeypatch):
    estado = back_end.estado
    campos = (
        "camera_ativa",
        "camera_frame_ts",
        "nemotron_conectado",
        "agente",
        "descricao_camera",
        "depth_status",
        "motion_status",
        "orientacao_caminho",
        "ultimos_obstaculos",
        "destino_ativo",
        "destino_ativo_ts",
        "guia_destino",
        "orientacao_ativa_ts",
        "ultima_orientacao_proativa",
        "proatividade_em_andamento",
        "proatividade_candidata",
        "proatividade_candidata_desde",
        "ultima_fala_usuario_ts",
        "ultimo_audio_mic_ts",
        "mic_em_transcricao",
        "ultima_fala_guia_ts",
        "voz_falando",
    )
    salvo = {campo: getattr(estado, campo) for campo in campos}
    falas: list[str] = []

    class _Agente:
        def falar(self, texto, voice_id=None):
            falas.append(texto)
            return True

        def esta_conectado(self):
            return True

    base = time.time()
    relogio = {"agora": base}
    monkeypatch.setattr(back_end.time, "time", lambda: relogio["agora"])
    try:
        estado.camera_ativa = True
        estado.camera_frame_ts = base
        estado.nemotron_conectado = True
        estado.agente = _Agente()
        estado.descricao_camera = (
            "Câmera ativa. Pessoas detectadas agora: nenhuma (contagem "
            "aproximada)."
        )
        estado.depth_status = {"modelo": "dav2_small", "is_metric": False}
        estado.motion_status = {"approaching": False}
        estado.orientacao_caminho = (
            "Objetos por direção: à esquerda nenhum objeto identificado; "
            "à frente há cadeira (aparentemente perto); à direita nenhum "
            "objeto identificado. A câmera indica mais espaço aparente à "
            "direita (região mais ocupada: à frente)."
        )
        estado.ultimos_obstaculos = [
            _obs("chair", zona="center", distancia=2.0, rel=0.5)
        ]
        estado.destino_ativo = None
        estado.destino_ativo_ts = 0.0
        estado.guia_destino = None
        estado.orientacao_ativa_ts = 0.0
        estado.ultima_orientacao_proativa = ""
        estado.proatividade_em_andamento = False
        estado.proatividade_candidata = ""
        estado.proatividade_candidata_desde = 0.0
        estado.ultima_fala_usuario_ts = base - 5.0
        estado.ultimo_audio_mic_ts = base - 5.0
        estado.mic_em_transcricao = 0
        estado.ultima_fala_guia_ts = base - 20.0
        estado.voz_falando = False

        # Sem modo de orientação ativo não fala proativamente.
        assert back_end._tentar_atualizacao_proativa() is False
        assert falas == []
        assert estado.proatividade_candidata == ""

        # Modo ativo: 1ª leitura só registra a candidata; após persistir,
        # fala uma vez em formato proativo bem curto.
        estado.orientacao_ativa_ts = base - 1.0
        assert back_end._tentar_atualizacao_proativa() is False
        assert estado.proatividade_candidata
        relogio["agora"] = base + back_end._PROATIVIDADE_ESTABILIDADE_S + 0.1
        estado.camera_frame_ts = relogio["agora"]
        assert back_end._tentar_atualizacao_proativa() is True
        t1 = relogio["agora"]
        assert len(falas) == 1
        assert "Atualização automática de orientação de caminho" in falas[-1]
        assert "Formato desta atualização proativa" in falas[-1]
        assert "uma única frase curta" in falas[-1]
        assert "caminho está livre" in falas[-1].lower()
        assert estado.proatividade_em_andamento is False
        assinatura = estado.ultima_orientacao_proativa
        assert "direcao=à direita" in assinatura

        # Mudança material durante o cooldown ainda espera, mesmo estável.
        estado.orientacao_caminho = estado.orientacao_caminho.replace(
            "mais espaço aparente à direita",
            "mais espaço aparente à esquerda",
        )
        t2 = t1 + 1.0
        relogio["agora"] = t2
        estado.camera_frame_ts = t2
        assert back_end._tentar_atualizacao_proativa() is False
        assert "direcao=à esquerda" in estado.proatividade_candidata
        t3 = t2 + back_end._PROATIVIDADE_ESTABILIDADE_S + 0.5
        relogio["agora"] = t3
        estado.camera_frame_ts = t3
        assert back_end._tentar_atualizacao_proativa() is False
        assert len(falas) == 1

        # Depois do cooldown, a mudança estável dispara nova fala curta.
        t4 = t1 + back_end._PROATIVIDADE_COOLDOWN_S + 0.5
        assert t4 > t3
        relogio["agora"] = t4
        estado.camera_frame_ts = t4
        estado.ultima_fala_usuario_ts = t4 - 10.0
        estado.ultimo_audio_mic_ts = t4 - 10.0
        assert back_end._tentar_atualizacao_proativa() is True
        assert len(falas) == 2
        assert "direcao=à esquerda" in estado.ultima_orientacao_proativa

        # Oscilação passageira (muda e volta) não gera fala.
        t5 = t4 + back_end._PROATIVIDADE_COOLDOWN_S + 1.0
        relogio["agora"] = t5
        estado.camera_frame_ts = t5
        estado.ultima_fala_usuario_ts = t5 - 10.0
        estado.ultimo_audio_mic_ts = t5 - 10.0
        estado.orientacao_caminho = estado.orientacao_caminho.replace(
            "mais espaço aparente à esquerda",
            "mais espaço aparente à frente",
        )
        assert back_end._tentar_atualizacao_proativa() is False
        assert "direcao=à frente" in estado.proatividade_candidata
        t6 = t5 + 0.5
        relogio["agora"] = t6
        estado.camera_frame_ts = t6
        estado.orientacao_caminho = estado.orientacao_caminho.replace(
            "mais espaço aparente à frente",
            "mais espaço aparente à esquerda",
        )
        assert back_end._tentar_atualizacao_proativa() is False
        assert estado.proatividade_candidata == ""
        t7 = t6 + 2.0
        relogio["agora"] = t7
        estado.camera_frame_ts = t7
        estado.ultima_fala_usuario_ts = t7 - 10.0
        estado.ultimo_audio_mic_ts = t7 - 10.0
        assert back_end._tentar_atualizacao_proativa() is False
        assert len(falas) == 2

        # Bloqueios: voz falando, microfone recente, usuário recente,
        # transcrição em andamento, lock ocupado e Nemotron desconectado.
        estado.orientacao_caminho = estado.orientacao_caminho.replace(
            "mais espaço aparente à esquerda",
            "mais espaço aparente à frente",
        )
        t8 = t7 + 0.1
        relogio["agora"] = t8
        estado.camera_frame_ts = t8
        estado.ultima_fala_usuario_ts = t8 - 10.0
        estado.ultimo_audio_mic_ts = t8 - 10.0
        assert back_end._tentar_atualizacao_proativa() is False
        t9 = t8 + back_end._PROATIVIDADE_ESTABILIDADE_S + 0.1
        relogio["agora"] = t9
        estado.camera_frame_ts = t9
        estado.ultima_fala_usuario_ts = t9 - 10.0
        estado.ultimo_audio_mic_ts = t9 - 10.0

        estado.voz_falando = True
        assert back_end._tentar_atualizacao_proativa() is False
        estado.voz_falando = False

        estado.ultimo_audio_mic_ts = t9 - 0.5
        assert back_end._tentar_atualizacao_proativa() is False
        estado.ultimo_audio_mic_ts = t9 - 10.0

        estado.ultima_fala_usuario_ts = t9 - 1.0
        assert back_end._tentar_atualizacao_proativa() is False
        estado.ultima_fala_usuario_ts = t9 - 10.0

        estado.mic_em_transcricao = 1
        assert back_end._tentar_atualizacao_proativa() is False
        estado.mic_em_transcricao = 0

        assert estado.fala_lock.acquire(blocking=False)
        try:
            assert back_end._tentar_atualizacao_proativa() is False
        finally:
            estado.fala_lock.release()

        estado.nemotron_conectado = False
        assert back_end._tentar_atualizacao_proativa() is False
        estado.nemotron_conectado = True

        # Modo expirado (TTL) não fala e descarta a candidata.
        estado.orientacao_ativa_ts = t9 - back_end._ORIENTACAO_ATIVA_TTL_S - 1.0
        assert back_end._tentar_atualizacao_proativa() is False
        assert estado.proatividade_candidata == ""
        estado.orientacao_ativa_ts = t9 - 1.0

        assert back_end._tentar_atualizacao_proativa() is False
        t10 = t9 + back_end._PROATIVIDADE_ESTABILIDADE_S + 0.1
        relogio["agora"] = t10
        estado.camera_frame_ts = t10
        estado.ultima_fala_usuario_ts = t10 - 10.0
        estado.ultimo_audio_mic_ts = t10 - 10.0
        assert back_end._tentar_atualizacao_proativa() is True
        assert len(falas) == 3
    finally:
        if estado.fala_lock.locked():
            estado.fala_lock.release()
        for campo, valor in salvo.items():
            setattr(estado, campo, valor)


def test_proatividade_destino_avisa_quando_destino_aparece(back_end, monkeypatch):
    estado = back_end.estado
    campos = (
        "camera_ativa",
        "camera_frame_ts",
        "nemotron_conectado",
        "agente",
        "descricao_camera",
        "depth_status",
        "motion_status",
        "orientacao_caminho",
        "ultimos_obstaculos",
        "destino_ativo",
        "destino_ativo_ts",
        "guia_destino",
        "orientacao_ativa_ts",
        "ultima_orientacao_proativa",
        "proatividade_em_andamento",
        "proatividade_candidata",
        "proatividade_candidata_desde",
        "ultima_fala_usuario_ts",
        "ultimo_audio_mic_ts",
        "mic_em_transcricao",
        "ultima_fala_guia_ts",
        "voz_falando",
    )
    salvo = {campo: getattr(estado, campo) for campo in campos}
    falas: list[str] = []

    class _Agente:
        def falar(self, texto, voice_id=None):
            falas.append(texto)
            return True

        def esta_conectado(self):
            return True

    base = time.time()
    relogio = {"agora": base}
    monkeypatch.setattr(back_end.time, "time", lambda: relogio["agora"])
    destino = {"chave": "porta", "rotulo": "porta", "classes": ["door"]}
    try:
        estado.camera_ativa = True
        estado.camera_frame_ts = base
        estado.nemotron_conectado = True
        estado.agente = _Agente()
        estado.descricao_camera = (
            "Câmera ativa. Pessoas detectadas agora: nenhuma (contagem "
            "aproximada)."
        )
        estado.depth_status = {"modelo": "dav2_small", "is_metric": False}
        estado.motion_status = {"approaching": False}
        estado.orientacao_caminho = (
            "Objetos por direção: à esquerda nenhum objeto identificado; "
            "à frente nenhum objeto identificado; à direita nenhum objeto "
            "identificado. A câmera indica mais espaço aparente à direita."
        )
        estado.ultimos_obstaculos = []
        estado.destino_ativo = dict(destino)
        estado.destino_ativo_ts = base
        estado.orientacao_ativa_ts = 0.0
        estado.guia_destino = back_end.descrever_destino(destino, [])
        estado.ultima_orientacao_proativa = back_end._assinatura_orientacao_atual()
        estado.proatividade_em_andamento = False
        estado.proatividade_candidata = ""
        estado.proatividade_candidata_desde = 0.0
        estado.ultima_fala_usuario_ts = base - 10.0
        estado.ultimo_audio_mic_ts = base - 10.0
        estado.mic_em_transcricao = 0
        estado.ultima_fala_guia_ts = base - 20.0
        estado.voz_falando = False

        # Destino ainda ausente e mesma assinatura: não repete.
        assert back_end._tentar_atualizacao_proativa() is False
        assert falas == []
        assert "destino=porta:ausente" in estado.ultima_orientacao_proativa

        # Destino aparece à esquerda: 1ª leitura registra a candidata; após
        # persistir, a mudança material gera fala proativa curta.
        t1 = base + 15.0
        relogio["agora"] = t1
        estado.camera_frame_ts = t1
        estado.ultimos_obstaculos = [
            _obs("door", zona="left", distancia=1.5, rel=0.5)
        ]
        estado.guia_destino = back_end.descrever_destino(
            destino, estado.ultimos_obstaculos
        )
        assert back_end._tentar_atualizacao_proativa() is False
        assert falas == []
        assert "destino=porta:left" in estado.proatividade_candidata
        t2 = t1 + back_end._PROATIVIDADE_ESTABILIDADE_S + 0.1
        relogio["agora"] = t2
        estado.camera_frame_ts = t2
        estado.ultima_fala_usuario_ts = t2 - 10.0
        estado.ultimo_audio_mic_ts = t2 - 10.0
        assert back_end._tentar_atualizacao_proativa() is True
        assert len(falas) == 1
        assert "Atualização automática de caminho para o destino porta" in falas[-1]
        assert "Pedido de destino ativo: porta." in falas[-1]
        assert "Orientação para o destino: Destino pedido: porta." in falas[-1]
        assert "Gire devagar o corpo para a esquerda" in falas[-1] or (
            "gire devagar o corpo para a esquerda" in falas[-1]
        )
        assert "destino=porta:left" in estado.ultima_orientacao_proativa
    finally:
        if estado.fala_lock.locked():
            estado.fala_lock.release()
        for campo, valor in salvo.items():
            setattr(estado, campo, valor)


def test_falar_ativa_modo_caminho_e_descricao_detalhada_so_sob_pedido(
    back_end, monkeypatch
):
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
        "nemotron_conectado",
        "orientacao_ativa_ts",
        "ultima_orientacao_proativa",
        "proatividade_em_andamento",
        "proatividade_candidata",
        "proatividade_candidata_desde",
        "mic_em_transcricao",
        "ultima_fala_usuario_ts",
        "ultima_fala_guia_ts",
    )
    salvo = {campo: getattr(estado, campo) for campo in campos}
    falas: list[str] = []
    chamadas_vlm: list = []
    lock_na_fala: list[bool] = []

    class _FakeAgente:
        def falar(self, texto, voice_id=None):
            lock_na_fala.append(estado.fala_lock.locked())
            falas.append(texto)
            return True

        def interromper(self):
            return True

        def esta_conectado(self):
            return True

    def _vlm_fake(*args, **kwargs):
        assert estado.fala_lock.locked()
        chamadas_vlm.append(args)
        return "detalhe visual de teste"

    try:
        estado.camera_ativa = True
        estado.descricao_camera = (
            "Câmera ativa. Pessoas detectadas agora: nenhuma (contagem "
            "aproximada). Outros objetos detectados: cadeira à frente, "
            "aparentemente perto."
        )
        estado.camera_frame_ts = time.time()
        estado.orientacao_caminho = (
            "Objetos por direção: à esquerda nenhum objeto identificado; "
            "à frente há cadeira (aparentemente perto); à direita nenhum "
            "objeto identificado. A câmera indica mais espaço aparente à "
            "direita."
        )
        estado.depth_status = {"modelo": "dav2_small", "is_metric": False}
        estado.motion_status = {"approaching": False}
        estado.frame_limpo = None
        estado.frame_limpo_ts = 0.0
        estado.qualidade_status = None
        estado.destino_ativo = None
        estado.destino_ativo_ts = 0.0
        estado.guia_destino = None
        estado.ultimos_obstaculos = [
            _obs("chair", zona="center", distancia=2.0, rel=0.5)
        ]
        estado.agente = _FakeAgente()
        estado.nemotron_conectado = True
        estado.orientacao_ativa_ts = 0.0
        estado.ultima_orientacao_proativa = ""
        estado.proatividade_em_andamento = False
        estado.proatividade_candidata = ""
        estado.proatividade_candidata_desde = 0.0
        estado.mic_em_transcricao = 0
        estado.ultima_fala_usuario_ts = 0.0
        estado.ultima_fala_guia_ts = 0.0

        monkeypatch.setattr(back_end, "_consultar_vlm", _vlm_fake)
        client = TestClient(back_end.app)

        r1 = client.post("/falar", json={"texto": "Para onde eu vou?"})
        assert r1.status_code == 200
        assert chamadas_vlm == []
        assert lock_na_fala == [True]
        assert "Atualização automática" not in falas[-1]
        assert "Formato: responda curto" in falas[-1]
        assert "Orientação aproximada de caminho pela câmera:" in falas[-1]
        assert estado.orientacao_ativa_ts > 0.0
        assert estado.ultima_orientacao_proativa
        assert estado.ultima_fala_guia_ts > 0.0

        r2 = client.post(
            "/falar", json={"texto": "Descreva o ambiente em detalhes"}
        )
        assert r2.status_code == 200
        assert len(chamadas_vlm) == 1
        assert lock_na_fala == [True, True]
        assert "pediu descrição ou detalhes" in falas[-1]
        assert (
            "Descrição visual detalhada da câmera (VLM): detalhe visual de teste"
            in falas[-1]
        )

        r3 = client.post("/falar", json={"texto": "cheguei"})
        assert r3.status_code == 200
        assert estado.destino_ativo is None
        assert estado.orientacao_ativa_ts == 0.0
        assert estado.ultima_orientacao_proativa == ""
        assert estado.proatividade_candidata == ""
        assert "Pedido de destino ativo" not in falas[-1]
    finally:
        if estado.fala_lock.locked():
            estado.fala_lock.release()
        for campo, valor in salvo.items():
            setattr(estado, campo, valor)


def test_falar_interrompe_proatividade_em_andamento(back_end, monkeypatch):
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
        "nemotron_conectado",
        "proatividade_em_andamento",
        "ultima_fala_usuario_ts",
    )
    salvo = {campo: getattr(estado, campo) for campo in campos}
    eventos: list[str] = []

    class _FakeAgente:
        def falar(self, texto, voice_id=None):
            eventos.append("falar")
            return True

        def interromper(self):
            eventos.append("interromper")
            return True

        def esta_conectado(self):
            return True

    try:
        estado.camera_ativa = False
        estado.destino_ativo = None
        estado.destino_ativo_ts = 0.0
        estado.guia_destino = None
        estado.agente = _FakeAgente()
        estado.nemotron_conectado = True
        estado.proatividade_em_andamento = True
        estado.ultima_fala_usuario_ts = 0.0
        monkeypatch.setattr(back_end, "_consultar_vlm", lambda *a, **k: None)
        client = TestClient(back_end.app)
        r = client.post("/falar", json={"texto": "Qual a cor da camisa?"})
        assert r.status_code == 200
        assert eventos == ["interromper", "falar"]
        assert estado.ultima_fala_usuario_ts > 0.0
    finally:
        if estado.fala_lock.locked():
            estado.fala_lock.release()
        for campo, valor in salvo.items():
            setattr(estado, campo, valor)
