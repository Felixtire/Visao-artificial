"""Testes para o módulo de permissão de câmera."""

import sys
from unittest.mock import MagicMock

import pytest

from oculos_assistivos.capture import permission


def test_request_camera_permission_accepts_yes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    mock_msgbox = MagicMock(return_value=6)  # IDYES
    monkeypatch.setattr(permission.ctypes.windll.user32, "MessageBoxW", mock_msgbox)

    assert permission.request_camera_permission("Teste câmera", "Câmera 0") is True
    mock_msgbox.assert_called_once()


def test_require_camera_permission_exits_on_no(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    mock_msgbox = MagicMock(return_value=7)  # IDNO
    monkeypatch.setattr(permission.ctypes.windll.user32, "MessageBoxW", mock_msgbox)

    with pytest.raises(SystemExit) as exc:
        permission.require_camera_permission("Teste câmera")
    assert exc.value.code == 1
