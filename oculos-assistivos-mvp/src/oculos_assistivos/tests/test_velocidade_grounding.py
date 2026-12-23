"""Testes de grounding fora do eixo, ASR rápido e configs de latência."""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]  # oculos-assistivos-mvp/
BACK_END = ROOT / "scripts" / "semana5" / "back_end_guia.py"


@pytest.fixture(scope="module")
def back_end():
    spec = importlib.util.spec_from_file_location(
        "back_end_guia_velocidade", BACK_END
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


# ---------------------------------------------------------------- fora do eixo
def test_pedido_fora_do_eixo_reconhece_conversa_geral_e_preserva_camera(
    back_end,
):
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
        for frase in (
            "Qual a capital da França?",
            "Me conta uma piada",
            "Que horas são?",
            "Quanto é 7 vezes 8?",
            "Quem descobriu o Brasil?",
            "Quantos planetas tem o sistema solar?",
            "Obrigado",
            "Quem é você?",
        ):
            assert back_end._pedido_fora_do_eixo(frase) is True, frase
        for frase in (
            "O que você está vendo?",
            "Qual a cor da camisa?",
            "Para onde eu vou?",
            "Leia a placa",
            "Descreva o ambiente em detalhes",
            "Tem alguém aqui no ambiente?",
            "Estou sozinho?",
            "Onde fica o banheiro?",
        ):
            assert back_end._pedido_fora_do_eixo(frase) is False, frase

        # Continuação só permanece no eixo quando há destino/orientação ativo.
        assert back_end._pedido_fora_do_eixo("e agora?") is True
        estado.destino_ativo = {
            "chave": "porta", "rotulo": "porta", "classes": ["door"]
        }
        estado.destino_ativo_ts = time.time()
        assert back_end._pedido_fora_do_eixo("e agora?") is False
    finally:
        (
            estado.destino_ativo,
            estado.destino_ativo_ts,
            estado.orientacao_ativa_ts,
        ) = salvo


def test_contexto_fora_do_eixo_omite_camera_e_historico(back_end):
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
    )
    salvo = {campo: getattr(estado, campo) for campo in campos}
    try:
        estado.camera_ativa = True
        estado.descricao_camera = (
            "Câmera ativa. Objetos detectados: cadeira à frente, "
            "aparentemente perto."
        )
        estado.camera_frame_ts = time.time()
        estado.orientacao_caminho = "Mais espaço aparente à direita."
        estado.depth_status = {"modelo": "dav2_small", "is_metric": False}
        estado.motion_status = {"approaching": False}
        estado.destino_ativo = None
        estado.destino_ativo_ts = 0.0
        estado.guia_destino = None

        texto = back_end._montar_texto_com_contexto(
            "Qual a capital da França?"
        )
        assert "NÃO usar neste pedido" in texto
        assert "cadeira à frente" not in texto
        assert "Mais espaço aparente" not in texto
        assert "não observados" not in texto
        assert "Formato: responda curto" in texto
        assert texto.rstrip().endswith(
            "Pedido do usuário: Qual a capital da França?"
        )

        # Proatividade continua recebendo o contexto completo da câmera.
        proativo = back_end._montar_texto_com_contexto(
            "Atualização automática de orientação de caminho.",
            formato_proativo=True,
        )
        assert "cadeira à frente" in proativo
        assert "Formato desta atualização proativa" in proativo
        assert "NÃO usar neste pedido" not in proativo
    finally:
        for campo, valor in salvo.items():
            setattr(estado, campo, valor)


def test_falar_fora_do_eixo_envia_contexto_minimo_e_nao_chama_vlm(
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
        "destino_ativo",
        "destino_ativo_ts",
        "guia_destino",
        "agente",
        "nemotron_conectado",
        "orientacao_ativa_ts",
    )
    salvo = {campo: getattr(estado, campo) for campo in campos}
    falas: list[str] = []
    chamadas_vlm: list = []

    class _FakeAgente:
        def falar(self, texto, voice_id=None):
            falas.append(texto)
            return True

        def interromper(self):
            return True

        def esta_conectado(self):
            return True

    try:
        estado.camera_ativa = True
        estado.descricao_camera = (
            "Câmera ativa. Pessoas detectadas agora: nenhuma. "
            "Outros objetos detectados: cadeira à frente, aparentemente perto."
        )
        estado.camera_frame_ts = time.time()
        estado.orientacao_caminho = "Mais espaço aparente à direita."
        estado.depth_status = {"modelo": "dav2_small", "is_metric": False}
        estado.motion_status = {"approaching": False}
        estado.frame_limpo = None
        estado.frame_limpo_ts = 0.0
        estado.destino_ativo = None
        estado.destino_ativo_ts = 0.0
        estado.guia_destino = None
        estado.agente = _FakeAgente()
        estado.nemotron_conectado = True
        estado.orientacao_ativa_ts = 0.0
        monkeypatch.setattr(
            back_end,
            "_consultar_vlm",
            lambda *a, **k: chamadas_vlm.append(a) or "descrição",
        )
        client = TestClient(back_end.app)
        r = client.post(
            "/falar", json={"texto": "Me conta uma piada curta."}
        )
        assert r.status_code == 200
        assert chamadas_vlm == []
        assert len(falas) == 1
        assert "NÃO usar neste pedido" in falas[0]
        assert "cadeira à frente" not in falas[0]
        assert falas[0].rstrip().endswith(
            "Pedido do usuário: Me conta uma piada curta."
        )
    finally:
        if estado.fala_lock.locked():
            estado.fala_lock.release()
        for campo, valor in salvo.items():
            setattr(estado, campo, valor)


# ---------------------------------------------------------------- ASR
def _limpar_env_asr(monkeypatch):
    for nome in (
        "OCULOS_ASR_MODEL",
        "OCULOS_ASR_DEVICE",
        "OCULOS_ASR_BEAM_SIZE",
        "OCULOS_ASR_BEST_OF",
        "OCULOS_ASR_VAD_FILTER",
    ):
        monkeypatch.delenv(nome, raising=False)


def test_limpar_texto_asr_remove_ecos_do_prompt_e_preserva_fala():
    from oculos_assistivos.voice import asr_local as asr

    assert asr._limpar_texto_asr(asr.PROMPT_DOMINIO) == ""
    assert asr._limpar_texto_asr(
        "Perguntas em português do Brasil para óculos assistivos de pessoas "
        "cegas ou com baixa visão: o que está escrito"
    ) == "o que está escrito"
    assert asr._limpar_texto_asr(
        asr.PROMPT_DOMINIO + " Para onde eu vou?"
    ) == "Para onde eu vou?"
    assert asr._limpar_texto_asr("Para onde eu vou?") == "Para onde eu vou?"
    assert asr._limpar_texto_asr("Qual a capital da França?") == (
        "Qual a capital da França?"
    )


def test_transcritor_local_usa_decodificacao_gulosa(monkeypatch):
    from oculos_assistivos.voice.asr_local import PROMPT_DOMINIO, TranscritorLocal

    _limpar_env_asr(monkeypatch)
    transcritor = TranscritorLocal()
    assert transcritor.beam_size == 1
    assert transcritor.best_of == 1
    assert transcritor.vad_filter is True

    capturado: dict = {}

    class _Segmento:
        def __init__(self, text):
            self.text = text

    class _ModeloFake:
        def transcribe(self, amostras, **kwargs):
            capturado.update(kwargs)
            return [_Segmento(" olá guia ")], None

    transcritor._model = _ModeloFake()
    amostras = np.full(8000, 0.1, dtype=np.float32)
    assert transcritor.transcrever(amostras) == "olá guia"
    assert capturado["language"] == "pt"
    assert capturado["beam_size"] == 1
    assert capturado["best_of"] == 1
    assert capturado["temperature"] == 0.0
    assert capturado["vad_filter"] is True
    assert capturado["condition_on_previous_text"] is False
    assert capturado["initial_prompt"] == PROMPT_DOMINIO
    assert capturado["without_timestamps"] is True
    assert capturado["compression_ratio_threshold"] == 2.2
    assert capturado["log_prob_threshold"] == -1.0
    assert capturado["no_speech_threshold"] == 0.6


def test_transcritor_local_permite_ajustar_env(monkeypatch):
    from oculos_assistivos.voice.asr_local import TranscritorLocal

    _limpar_env_asr(monkeypatch)
    monkeypatch.setenv("OCULOS_ASR_BEAM_SIZE", "2")
    monkeypatch.setenv("OCULOS_ASR_BEST_OF", "2")
    monkeypatch.setenv("OCULOS_ASR_VAD_FILTER", "0")
    transcritor = TranscritorLocal()
    assert transcritor.beam_size == 2
    assert transcritor.best_of == 2
    assert transcritor.vad_filter is False


# ---------------------------------------------------------------- VLM / Nemotron
def test_vlm_visual_aquecimento_usa_mesmo_contexto_da_pergunta(monkeypatch):
    from oculos_assistivos.voice import vlm_visual

    for nome in (
        "OCULOS_VLM_TIMEOUT_S",
        "OCULOS_VLM_MAX_TOKENS",
        "OCULOS_VLM_NUM_CTX",
        "OCULOS_VLM_NUM_GPU",
        "OCULOS_VLM_KEEP_ALIVE",
        "OCULOS_VLM_MODEL",
        "OCULOS_OLLAMA_URL",
    ):
        monkeypatch.delenv(nome, raising=False)
    capturados: list[dict] = []

    class _Resposta:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps({"message": {"content": "Vejo uma porta."}}).encode()

    def _abrir(req, timeout):
        capturados.append(json.loads(req.data.decode("utf-8")))
        return _Resposta()

    vlm = vlm_visual.VLMVisual(model="lfm3-vl:2b", base_url="http://local")
    assert vlm.timeout_s == 15.0
    assert vlm.max_tokens == 64
    assert vlm.num_ctx == 4096
    monkeypatch.setattr(vlm, "_modelo_instalado", lambda: True)
    monkeypatch.setattr(vlm_visual, "_abrir_sem_proxy", _abrir)

    assert vlm.aquecer() is True
    assert vlm.descrever(b"jpeg", "O que tem na imagem?") == "Vejo uma porta."
    aquecimento, pergunta = capturados
    assert aquecimento["options"]["num_ctx"] == 4096
    assert pergunta["options"]["num_ctx"] == 4096
    assert pergunta["options"]["num_predict"] == 64
    assert pergunta["options"]["temperature"] == 0.0


def test_nemotron_agente_expoe_limites_de_resposta_por_env(monkeypatch):
    from oculos_assistivos.voice.nemotron_agente import NemotronAgenteVoz

    monkeypatch.delenv("OCULOS_NEMOTRON_MAX_TOKENS", raising=False)
    monkeypatch.delenv("OCULOS_NEMOTRON_TEMPERATURE", raising=False)
    padrao = NemotronAgenteVoz()
    assert padrao.max_output_tokens == 120
    assert padrao.temperature == pytest.approx(0.2)

    monkeypatch.setenv("OCULOS_NEMOTRON_MAX_TOKENS", "80")
    monkeypatch.setenv("OCULOS_NEMOTRON_TEMPERATURE", "0.1")
    por_env = NemotronAgenteVoz()
    assert por_env.max_output_tokens == 80
    assert por_env.temperature == pytest.approx(0.1)

    explicito = NemotronAgenteVoz(max_output_tokens=60, temperature=0.05)
    assert explicito.max_output_tokens == 60
    assert explicito.temperature == pytest.approx(0.05)
