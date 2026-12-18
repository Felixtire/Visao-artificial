"""Controle de permissão por pop-up antes de acessar câmera ou YOLO."""

import ctypes
import os
import sys

_MB_YESNO = 0x00000004
_MB_ICONQUESTION = 0x00000020
_MB_TOPMOST = 0x00040000
_IDYES = 6

_SKIP_PERMISSION = os.environ.get("OCULOS_SKIP_PERMISSION", "").lower() in {
    "1", "true", "yes", "y",
}


def request_camera_permission(action: str, detail: str = "") -> bool:
    """Exibe um pop-up Sim/Não pedindo autorização antes de abrir câmera/YOLO."""
    if _SKIP_PERMISSION:
        return True

    message = f"Permitir execução: {action}?"
    if detail:
        message = f"{message}\n\n{detail}"

    if sys.platform == "win32":
        flags = _MB_YESNO | _MB_ICONQUESTION | _MB_TOPMOST
        result = ctypes.windll.user32.MessageBoxW(
            None, message, "Projeto-V.IA — Permissão de Câmera", flags
        )
        return result == _IDYES

    answer = input(f"[Permissão] {message} [s/N]: ").strip().lower()
    return answer in {"s", "sim", "y", "yes"}


def require_camera_permission(action: str, detail: str = "") -> None:
    """Exige autorização do usuário via pop-up; encerra com código 1 se negada."""
    if not request_camera_permission(action, detail):
        print(f"Execução cancelada pelo usuário: {action}", file=sys.stderr)
        raise SystemExit(1)
