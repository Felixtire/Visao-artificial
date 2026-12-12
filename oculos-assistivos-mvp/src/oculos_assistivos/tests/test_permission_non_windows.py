"""Regression: permissao de camera em plataformas nao-Windows (caminho input())."""
import sys

import pytest

from oculos_assistivos.capture import permission


def test_request_camera_permission_non_windows_yes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr("builtins.input", lambda prompt: "s")
    assert permission.request_camera_permission("Acao", "detalhe") is True


def test_request_camera_permission_non_windows_no(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr("builtins.input", lambda prompt: "n")
    assert permission.request_camera_permission("Acao", "detalhe") is False


def test_require_camera_permission_non_windows_exits_on_no(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr("builtins.input", lambda prompt: "n")
    with pytest.raises(SystemExit) as exc:
        permission.require_camera_permission("Acao")
    assert exc.value.code == 1
