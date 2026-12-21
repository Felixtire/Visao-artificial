"""Fonte de câmera configurável: webcam por índice ou celular por URL."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import cv2
import pytest

ROOT = Path(__file__).resolve().parents[3]
BACK_END = ROOT / "scripts" / "semana5" / "back_end_guia.py"


@pytest.fixture(scope="module")
def back_end():
    spec = importlib.util.spec_from_file_location(
        "back_end_guia_camera_fonte", BACK_END
    )
    if spec is None or spec.loader is None:  # pragma: no cover
        pytest.skip("back_end_guia.py indisponível")
    modulo = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = modulo
    try:
        spec.loader.exec_module(modulo)
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"back_end_guia.py não importável: {exc}")
    return modulo


def test_normalizar_fonte_camera_aceita_indices_e_urls(back_end):
    norm = back_end.normalizar_fonte_camera
    assert norm(None) == 0
    assert norm("") == 0
    assert norm(0) == 0
    assert norm("1") == 1
    assert norm(" 2 ") == 2
    assert norm(3) == 3
    assert norm("http://192.168.0.10:8080/video") == (
        "http://192.168.0.10:8080/video"
    )
    assert norm(" https://cam.local/video ") == "https://cam.local/video"
    assert norm("rtsp://192.168.0.10:8080/h264") == (
        "rtsp://192.168.0.10:8080/h264"
    )


@pytest.mark.parametrize(
    "valor",
    [-1, 17, "99", "webcam", "ftp://192.168.0.10/video", True],
)
def test_normalizar_fonte_camera_rejeita_valores_invalidos(back_end, valor):
    with pytest.raises(ValueError):
        back_end.normalizar_fonte_camera(valor)


def test_config_camera_aceita_indice_ou_url(back_end):
    assert back_end.ConfigCamera().camera == 0
    assert back_end.ConfigCamera(camera=1).camera == 1
    assert back_end.ConfigCamera(
        camera="http://192.168.0.10:8080/video"
    ).camera == "http://192.168.0.10:8080/video"


def test_abrir_captura_camera_url_usa_ffmpeg(back_end, monkeypatch):
    chamadas = {}

    class _FakeCap:
        def __init__(self, aberto=True):
            self.aberto = aberto
            self.props = {}

        def isOpened(self):
            return self.aberto

        def set(self, chave, valor):
            self.props[chave] = valor
            return True

        def release(self):
            chamadas["release"] = chamadas.get("release", 0) + 1

    def _fake_capture(fonte, backend=None):
        chamadas["args"] = (fonte, backend)
        return _FakeCap(True)

    monkeypatch.setattr(back_end.cv2, "VideoCapture", _fake_capture)
    cap = back_end._abrir_captura_camera("http://192.168.0.10:8080/video")
    assert cap is not None
    assert chamadas["args"] == (
        "http://192.168.0.10:8080/video",
        cv2.CAP_FFMPEG,
    )
    assert cap.props[cv2.CAP_PROP_BUFFERSIZE] == 1


def test_abrir_captura_camera_indice_tenta_dshow_e_fallback(
    back_end, monkeypatch
):
    tentativas = []

    class _FakeCap:
        def __init__(self, aberto):
            self.aberto = aberto
            self.released = False

        def isOpened(self):
            return self.aberto

        def release(self):
            self.released = True

    primeiro = _FakeCap(False)
    segundo = _FakeCap(True)

    def _fake_capture(fonte, backend=None):
        tentativas.append((fonte, backend))
        return primeiro if len(tentativas) == 1 else segundo

    monkeypatch.setattr(back_end.cv2, "VideoCapture", _fake_capture)
    cap = back_end._abrir_captura_camera(1)
    assert cap is segundo
    assert tentativas[0] == (1, cv2.CAP_DSHOW)
    assert tentativas[1] == (1, None)
    assert primeiro.released is True


def test_configurar_camera_normaliza_fonte(back_end, monkeypatch):
    from fastapi.testclient import TestClient

    estado = back_end.estado
    salvos = (
        estado.camera_ativa,
        estado.camera_fonte,
        estado.captura_thread,
    )

    class _FakeThread:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            pass

    monkeypatch.setattr(back_end.threading, "Thread", _FakeThread)
    client = TestClient(back_end.app)
    estado.camera_ativa = False
    estado.camera_fonte = None
    try:
        ruim = client.post(
            "/configurar-camera", json={"camera": "ftp://celular/video"}
        )
        assert ruim.status_code == 400
        assert "Fonte de câmera inválida" in ruim.json()["erro"]
        assert estado.camera_ativa is False

        url = "http://192.168.0.10:8080/video"
        ok = client.post("/configurar-camera", json={"camera": url})
        assert ok.status_code == 200
        assert ok.json()["camera_fonte"] == url
        assert estado.camera_ativa is True
        assert estado.camera_fonte == url

        dados = json.loads(client.get("/status").content)
        assert dados["camera_ativa"] is True
        assert dados["camera_fonte"] == url

        parada = client.post("/parar-camera")
        assert parada.status_code == 200
        assert estado.camera_ativa is False
        assert estado.camera_fonte is None
    finally:
        (
            estado.camera_ativa,
            estado.camera_fonte,
            estado.captura_thread,
        ) = salvos
        estado._stop_event.clear()
