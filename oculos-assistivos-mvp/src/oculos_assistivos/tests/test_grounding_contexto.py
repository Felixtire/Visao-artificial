"""Testes de grounding do contexto do guia e estabilidade das detecções.

Cobrem a correção das alucinações de cena: contexto com campos negativos
explícitos ("não observados"), regra anti-histórico, memória de detecções mais
exigente e linguagem de proximidade aproximada.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from oculos_assistivos.spatial import proximidade_relativa_pt

ROOT = Path(__file__).resolve().parents[3]  # oculos-assistivos-mvp/
BACK_END = ROOT / "scripts" / "semana5" / "back_end_guia.py"


@pytest.fixture(scope="module")
def back_end():
    spec = importlib.util.spec_from_file_location("back_end_guia_teste", BACK_END)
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
    classe: str = "chair",
    *,
    zona: str = "center",
    distancia: float = 2.0,
    conf: float = 0.8,
    rel: float = 0.5,
    metric: bool = False,
    frame_id: int = 0,
    ts: float = 1.0,
):
    return SimpleNamespace(
        class_name=classe,
        zone=zona,
        distance_m=distancia,
        confidence=conf,
        rel_proximity=rel,
        distance_is_metric=metric,
        frame_id=frame_id,
        timestamp=ts,
    )


def test_proximidade_relativa_pt_usa_termos_aproximados():
    assert proximidade_relativa_pt(0.80) == "aparentemente mais perto"
    assert proximidade_relativa_pt(0.50) == "aparentemente perto"
    assert proximidade_relativa_pt(0.30) == "a uma distância intermediária"
    assert proximidade_relativa_pt(0.05) == "mais ao fundo"
    for valor in (0.0, 0.3, 0.6, 1.0):
        assert "muito perto" not in proximidade_relativa_pt(valor)


def test_config_camera_conf_padrao_mais_restritivo(back_end):
    assert back_end.ConfigCamera().conf == pytest.approx(0.30)


def test_memoria_deteccoes_exige_hits_expira_e_usa_observacao_atual(back_end):
    memoria: dict = {}
    o1 = _obs("chair", zona="left", distancia=1.0, frame_id=1)
    assert back_end._atualizar_memoria_deteccoes(memoria, [o1], 1, 100.0) == []
    o2 = _obs("chair", zona="left", distancia=1.1, frame_id=2)
    assert back_end._atualizar_memoria_deteccoes(memoria, [o2], 2, 100.1) == []
    o3 = _obs("chair", zona="right", distancia=0.8, frame_id=3)
    estaveis = back_end._atualizar_memoria_deteccoes(memoria, [o3], 3, 100.2)
    assert len(estaveis) == 1
    assert estaveis[0].zone == "right" and estaveis[0].distance_m == 0.8

    # Nova observação no frame seguinte atualiza zona/proximidade (sem ficar presa à antiga)
    o4 = _obs("chair", zona="center", distancia=2.5, frame_id=4)
    estaveis = back_end._atualizar_memoria_deteccoes(memoria, [o4], 4, 100.3)
    assert estaveis[0].zone == "center" and estaveis[0].distance_m == 2.5

    # Sem novas detecções por mais que o TTL -> objeto some da descrição
    assert back_end._atualizar_memoria_deteccoes(memoria, [], 5, 100.3 + 1.6) == []
    assert memoria == {}


def test_memoria_deteccoes_deduplica_classe_no_mesmo_frame(back_end):
    memoria: dict = {}
    for frame in range(3):
        longe = _obs("person", zona="left", distancia=3.0, frame_id=frame)
        perto = _obs("person", zona="right", distancia=1.2, frame_id=frame)
        estaveis = back_end._atualizar_memoria_deteccoes(
            memoria, [longe, perto], frame, 50.0 + frame * 0.1
        )
    assert len(estaveis) == 1
    assert estaveis[0].zone == "right" and estaveis[0].distance_m == 1.2


def test_memoria_deteccoes_conta_pessoas_por_track_id(back_end):
    memoria: dict = {}
    p1 = _obs("person", zona="center", distancia=2.0, frame_id=0)
    p2 = _obs("person", zona="left", distancia=3.5, frame_id=0)
    for frame in range(3):
        estaveis = back_end._atualizar_memoria_deteccoes(
            memoria, [p1, p2], frame, 10.0 + frame * 0.1, track_ids=[11, 12]
        )
    pessoas = [o for o in estaveis if o.class_name == "person"]
    assert len(pessoas) == 2

    # Uma terceira pessoa só entra na contagem após 3 frames estáveis.
    p3 = _obs("person", zona="right", distancia=1.5, frame_id=3)
    estaveis = back_end._atualizar_memoria_deteccoes(
        memoria, [p1, p2, p3], 3, 10.3, track_ids=[11, 12, 13]
    )
    assert len([o for o in estaveis if o.class_name == "person"]) == 2
    for frame in (4, 5):
        estaveis = back_end._atualizar_memoria_deteccoes(
            memoria, [p1, p2, p3], frame, 10.0 + frame * 0.1,
            track_ids=[11, 12, 13],
        )
    assert len([o for o in estaveis if o.class_name == "person"]) == 3

    # Se uma pessoa some por mais que o TTL, a contagem cai.
    for frame in range(6, 26):
        estaveis = back_end._atualizar_memoria_deteccoes(
            memoria, [p1, p3], frame, 10.0 + frame * 0.1, track_ids=[11, 13]
        )
    restantes = [o for o in estaveis if o.class_name == "person"]
    assert len(restantes) == 2
    assert all(o.zone != "left" for o in restantes)

    # Classes comuns continuam deduplicadas pela classe, mesmo com track_ids.
    memoria_cadeira: dict = {}
    for frame in range(3):
        cadeira = _obs("chair", zona="center", distancia=2.0, frame_id=frame)
        estaveis_c = back_end._atualizar_memoria_deteccoes(
            memoria_cadeira, [cadeira], frame, 80.0 + frame * 0.1,
            track_ids=[frame + 1],
        )
    assert len([o for o in estaveis_c if o.class_name == "chair"]) == 1


def test_descricao_cena_informa_pessoas_e_nao_promete_ausencia(back_end):
    vazio = back_end._descrever_cena([])
    assert "Pessoas detectadas agora: nenhuma" in vazio
    assert "pode não reconhecer" in vazio
    assert "Nenhum outro objeto reconhecido" in vazio

    pessoas = [
        _obs("person", zona="right", distancia=3.0, rel=0.1),
        _obs("person", zona="center", distancia=1.2, rel=0.8),
    ]
    cadeira = _obs("chair", zona="left", distancia=2.0, rel=0.5)
    texto = back_end._descrever_cena([pessoas[0], cadeira, pessoas[1]])
    assert "Pessoas detectadas agora: 2 pessoas" in texto
    assert "contagem aproximada" in texto
    assert "1 à frente, aparentemente mais perto" in texto
    assert "1 à direita, mais ao fundo" in texto
    assert "Outros objetos detectados" in texto
    assert "cadeira à esquerda, aparentemente perto" in texto
    parte_outros = texto.split("Outros objetos detectados", 1)[1]
    assert "pessoa" not in parte_outros
    assert "muito perto" not in texto


def test_status_expoe_pessoas_e_ambiente(back_end):
    estado = back_end.estado
    campos = (
        "camera_ativa",
        "camera_frame_ts",
        "ultimos_obstaculos",
        "descricao_camera",
    )
    salvo = {campo: getattr(estado, campo) for campo in campos}
    try:
        estado.camera_ativa = True
        estado.camera_frame_ts = time.time()
        estado.descricao_camera = (
            "Câmera ativa. Pessoas detectadas agora: 1 pessoa."
        )
        estado.ultimos_obstaculos = [
            _obs("person", zona="center", distancia=1.0, rel=0.8),
            _obs("chair", zona="left", distancia=2.0, rel=0.4),
        ]
        dados = json.loads(back_end.status().body)
        assert dados["pessoas_detectadas"] == 1
        assert dados["ambiente"]["atualizado"] is True
        assert dados["ambiente"]["pessoas"] == [
            {"zona": "à frente", "proximidade": "aparentemente mais perto"}
        ]
        assert dados["ambiente"]["objetos"] == ["cadeira"]
        assert "1 pessoa" in dados["ambiente"]["resumo"]

        estado.camera_frame_ts = time.time() - 10.0
        dados_stale = json.loads(back_end.status().body)
        assert dados_stale["ambiente"]["atualizado"] is False
        assert dados_stale["pessoas_detectadas"] == 0
    finally:
        for campo, valor in salvo.items():
            setattr(estado, campo, valor)


def test_descricao_cena_nao_afirma_muito_perto_nem_cores(back_end):
    obstaculos = [
        _obs("door", zona="left", distancia=1.0, rel=0.85),
        _obs("person", zona="center", distancia=2.0, rel=0.5),
    ]
    texto = back_end._descrever_cena(obstaculos)
    assert "aparentemente mais perto" in texto
    assert "aparentemente perto" in texto
    assert "muito perto" not in texto
    assert "detecção automática aproximada" in texto
    for cor in ("marrom", "branca", "azul", "listrada"):
        assert cor not in texto.lower()


def test_contexto_sem_vlm_declara_nao_observados_e_regra_anti_historico(back_end):
    estado = back_end.estado
    salvo = (
        estado.camera_ativa,
        estado.descricao_camera,
        estado.camera_frame_ts,
        estado.orientacao_caminho,
        estado.depth_status,
        estado.motion_status,
    )
    try:
        estado.camera_ativa = True
        estado.descricao_camera = (
            "Câmera ativa. Objetos detectados (detecção automática aproximada, "
            "do aparentemente mais perto para o mais ao fundo): cadeira à frente, "
            "aparentemente perto."
        )
        estado.camera_frame_ts = time.time()
        estado.orientacao_caminho = "Objetos por direção: ..."
        estado.depth_status = {"modelo": "dav2_small", "is_metric": False}
        estado.motion_status = {"approaching": False}

        texto = back_end._montar_texto_com_contexto("O que você está vendo?")
        assert "Contexto atual da câmera dos óculos:" in texto
        assert "cadeira à frente" in texto
        assert "Informações do ambiente disponíveis pela câmera:" in texto
        assert "não há sensores de temperatura, som, cheiro ou gás" in texto
        assert "Cores, roupas, textos, expressões e aparência: não observados" in texto
        assert "respostas anteriores" in texto
        assert "Descrição visual detalhada da câmera (VLM)" not in texto
        assert "Profundidade: estimativa relativa aproximada ativa" in texto
        assert "Orientação aproximada de caminho pela câmera:" in texto
        assert texto.rstrip().endswith("Pedido do usuário: O que você está vendo?")

        com_vlm = back_end._montar_texto_com_contexto(
            "Qual a cor da camisa?", "Uma pessoa de camisa azul."
        )
        assert "use somente o bloco" in com_vlm
        assert "Descrição visual detalhada da câmera (VLM): Uma pessoa de camisa azul." in com_vlm
        assert "não observados" not in com_vlm

        estado.camera_ativa = False
        inativa = back_end._montar_texto_com_contexto("O que tem à frente?")
        assert "câmera desativada no momento" in inativa
        assert "não observados" in inativa
    finally:
        (
            estado.camera_ativa,
            estado.descricao_camera,
            estado.camera_frame_ts,
            estado.orientacao_caminho,
            estado.depth_status,
            estado.motion_status,
        ) = salvo


def test_pergunta_visual_reconhece_variacoes_de_asr(back_end):
    assert back_end._pergunta_visual("Mate, o que você está vendo?") is True
    assert back_end._pergunta_visual("MATE O QUE VOCE ESTA VINDO") is True
    assert back_end._pergunta_visual("O que você está olhando?") is True
    assert back_end._pergunta_visual("Tem alguém aqui no ambiente?") is True
    assert back_end._pergunta_visual("Estou sozinho?") is True
    assert back_end._pergunta_visual("Que horas são?") is False


def test_vlm_visual_prompt_restritivo_e_temperatura_zero(monkeypatch):
    from oculos_assistivos.voice import vlm_visual

    capturado: dict = {}

    class _Resposta:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps({"message": {"content": "Vejo uma porta."}}).encode()

    def _abrir(req, timeout):
        capturado["payload"] = json.loads(req.data.decode("utf-8"))
        return _Resposta()

    vlm = vlm_visual.VLMVisual(model="lfm3-vl:2b", base_url="http://local", timeout_s=1.0)
    monkeypatch.setattr(vlm, "_modelo_instalado", lambda: True)
    monkeypatch.setattr(vlm_visual, "_abrir_sem_proxy", _abrir)

    assert vlm.descrever(b"jpeg", "O que tem na imagem?") == "Vejo uma porta."
    payload = capturado["payload"]
    assert payload["options"]["temperature"] == 0.0
    prompt = payload["messages"][0]["content"]
    assert "Não adivinhe" in prompt
    assert "não dá para identificar" in prompt
    assert "Nunca afirme que o caminho está livre" in prompt
