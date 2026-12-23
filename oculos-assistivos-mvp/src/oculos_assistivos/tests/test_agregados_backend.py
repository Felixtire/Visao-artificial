"""Integração dos módulos agregados no back-end (contexto, VLM e status)."""

from __future__ import annotations

import base64
import importlib.util
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from oculos_assistivos.agregados import QualidadeImagem, avaliar_qualidade

ROOT = Path(__file__).resolve().parents[3]
BACK_END = ROOT / "scripts" / "semana5" / "back_end_guia.py"


@pytest.fixture(scope="module")
def back_end():
    spec = importlib.util.spec_from_file_location("back_end_guia_agregados", BACK_END)
    if spec is None or spec.loader is None:  # pragma: no cover
        pytest.skip("back_end_guia.py indisponível")
    modulo = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = modulo
    try:
        spec.loader.exec_module(modulo)
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"back_end_guia.py não importável: {exc}")
    return modulo


@pytest.fixture
def estado_camera(back_end):
    estado = back_end.estado
    salvo = {
        "camera_ativa": estado.camera_ativa,
        "descricao_camera": estado.descricao_camera,
        "camera_frame_ts": estado.camera_frame_ts,
        "orientacao_caminho": estado.orientacao_caminho,
        "depth_status": estado.depth_status,
        "motion_status": estado.motion_status,
        "frame_limpo": estado.frame_limpo,
        "frame_limpo_ts": estado.frame_limpo_ts,
        "qualidade_status": estado.qualidade_status,
    }
    estado.camera_ativa = True
    estado.descricao_camera = (
        "Câmera ativa. Objetos detectados (detecção automática aproximada): "
        "porta ao centro, aparentemente perto."
    )
    estado.camera_frame_ts = time.time()
    estado.orientacao_caminho = None
    estado.depth_status = {"modelo": "dav2_small", "is_metric": False}
    estado.motion_status = {"approaching": False}
    estado.qualidade_status = None
    yield estado
    for chave, valor in salvo.items():
        setattr(estado, chave, valor)


def test_contexto_inclui_ocr_deterministico_e_alerta_de_qualidade(back_end, estado_camera):
    qualidade = QualidadeImagem(
        ok=False, nitidez=10.0, brilho=120.0, contraste=30.0,
        motivo="desfocado",
        mensagem_pt="A imagem está desfocada; segure a câmera firme.",
    )
    texto = back_end._montar_texto_com_contexto(
        "Leia a placa", texto_ocr="SAIDA 12", qualidade=qualidade
    )
    assert "Texto lido pela câmera (OCR determinístico): SAIDA 12" in texto
    assert "use exatamente o texto do OCR" in texto
    assert "nenhum texto legível" not in texto
    assert "A imagem está desfocada" in texto
    assert "Não descreva detalhes finos" in texto
    assert "Cores, roupas, expressões e aparência: não observados" in texto
    assert texto.rstrip().endswith("Pedido do usuário: Leia a placa")


def test_contexto_ocr_vazio_declara_nenhum_texto(back_end, estado_camera):
    texto = back_end._montar_texto_com_contexto("Leia isso", texto_ocr="")
    assert "nenhum texto legível encontrado" in texto
    assert "Texto lido pela câmera (OCR determinístico):" not in texto


def test_pedido_leitura_reconhece_variacoes(back_end):
    assert back_end._pedido_leitura("Leia o texto à minha frente.") is True
    assert back_end._pedido_leitura("O que está escrito na placa?") is True
    assert back_end._pedido_leitura("Qual a cor da camisa?") is False


def test_vlm_e_ignorado_quando_quadro_esta_desfocado(back_end, estado_camera, monkeypatch):
    estado = estado_camera
    base = np.full((480, 640, 3), 128, dtype=np.uint8)
    base[200:280, 280:360] = 255
    estado.frame_limpo = cv2.GaussianBlur(base, (31, 31), 12)
    estado.frame_limpo_ts = time.time()

    chamou = {"vlm": False}

    def _nao_chamar(*args, **kwargs):
        chamou["vlm"] = True
        return "descrição inventada"

    monkeypatch.setattr(estado.vlm, "descrever", _nao_chamar)
    resultado = back_end._consultar_vlm("O que você está vendo?")
    assert resultado is None
    assert chamou["vlm"] is False
    assert estado.qualidade_status is not None
    assert estado.qualidade_status.ok is False
    assert estado.qualidade_status.motivo in ("desfocado", "baixo_contraste")


def test_status_expoe_agregados(back_end):
    resposta = back_end.status()
    dados = json.loads(resposta.body)
    assert "agregados" in dados
    assert "ocr" in dados["agregados"] and "vad" in dados["agregados"]
    assert dados["agregados"]["denoise"]["backend"] != "nenhum"
    assert dados["agregados"]["denoise"]["disponivel"] is True
    assert dados["agregados"]["denoise"]["ativo"] is True
    assert "qualidade_imagem" in dados
    assert "ocr_pronto" in dados and "vad_metodo" in dados


def test_ws_mic_aplica_foco_na_voz_antes_do_asr(back_end, monkeypatch):
    from fastapi.testclient import TestClient

    from oculos_assistivos.agregados import ResultadoDenoise

    estado = back_end.estado
    chamadas: dict = {}

    class _FakeDenoiser:
        def processar(self, pcm, sample_rate=16000):
            chamadas["sr"] = sample_rate
            chamadas["pcm_entrada"] = pcm
            return ResultadoDenoise(
                audio=pcm,
                aplicado=True,
                disponivel=True,
                backend="rnnoise",
                ganho_db=-2.5,
            )

    class _FakeAsr:
        pronto = True
        erro = None
        carregando = False

        def transcrever(self, pcm):
            chamadas["pcm_asr"] = pcm
            return "olá guia"

    monkeypatch.setattr(estado, "denoiser", _FakeDenoiser())
    monkeypatch.setattr(estado, "asr", _FakeAsr())
    monkeypatch.setattr(back_end, "denoise_ativo", lambda: True)
    monkeypatch.setattr(back_end, "vad_ativo", lambda: False)

    pcm = b"\x01\x00" * 1600
    client = TestClient(back_end.app)
    with client.websocket_connect("/ws/mic") as ws:
        inicial = ws.receive_json()
        assert inicial["type"] == "status"
        ws.send_json({
            "type": "audio",
            "audio": base64.b64encode(pcm).decode("ascii"),
        })
        ws.send_json({"type": "commit"})
        msg = ws.receive_json()

    assert msg["type"] == "transcript" and msg["text"] == "olá guia"
    assert chamadas["sr"] == 16000
    assert chamadas["pcm_entrada"] == pcm
    assert chamadas["pcm_asr"] == pcm
    assert msg["denoise"]["aplicado"] is True
    assert msg["denoise"]["backend"] == "rnnoise"
    assert msg["denoise"]["ganho_db"] == -2.5


def test_ws_mic_usa_denoise_em_streaming_quando_disponivel(
    back_end, monkeypatch
):
    from fastapi.testclient import TestClient

    from oculos_assistivos.agregados import ResultadoDenoise

    estado = back_end.estado
    chamadas: dict = {"chunks": []}
    pcm1 = b"\x01\x00" * 800
    pcm2 = b"\x02\x00" * 800
    pcm_limpo = b"\x09\x00" * 1600

    class _FakeSessao:
        def alimentar(self, chunk):
            chamadas["chunks"].append(chunk)

        def finalizar(self):
            chamadas["finalizou"] = True
            return ResultadoDenoise(
                audio=pcm_limpo,
                aplicado=True,
                disponivel=True,
                backend="rnnoise",
                ganho_db=1.5,
            )

    class _FakeDenoiser:
        def abrir_stream(self, sample_rate=16000):
            chamadas["stream_sr"] = sample_rate
            return _FakeSessao()

        def processar(self, pcm, sample_rate=16000):
            raise AssertionError("não deve processar em lote quando há stream")

    class _FakeAsr:
        pronto = True
        erro = None
        carregando = False

        def transcrever(self, pcm):
            chamadas["pcm_asr"] = pcm
            return "olá em streaming"

    monkeypatch.setattr(estado, "denoiser", _FakeDenoiser())
    monkeypatch.setattr(estado, "asr", _FakeAsr())
    monkeypatch.setattr(back_end, "denoise_ativo", lambda: True)
    monkeypatch.setattr(back_end, "vad_ativo", lambda: False)

    client = TestClient(back_end.app)
    with client.websocket_connect("/ws/mic") as ws:
        assert ws.receive_json()["type"] == "status"
        ws.send_json({
            "type": "audio", "audio": base64.b64encode(pcm1).decode("ascii"),
        })
        ws.send_json({
            "type": "audio", "audio": base64.b64encode(pcm2).decode("ascii"),
        })
        ws.send_json({"type": "commit"})
        msg = ws.receive_json()

    assert msg["type"] == "transcript" and msg["text"] == "olá em streaming"
    assert chamadas["stream_sr"] == 16000
    assert chamadas["chunks"] == [pcm1, pcm2]
    assert chamadas["finalizou"] is True
    assert chamadas["pcm_asr"] == pcm_limpo
    assert msg["denoise"]["aplicado"] is True
    assert msg["denoise"]["backend"] == "rnnoise"
    assert msg["denoise"]["ganho_db"] == 1.5
