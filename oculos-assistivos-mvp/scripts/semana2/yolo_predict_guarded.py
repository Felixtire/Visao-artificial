"""yolo_predict_guarded.py — Semana 2

Executa `yolo predict` com visualização ao vivo somente após autorização
explícita via pop-up de permissão.
"""

import argparse
import os
import subprocess
import sys

from oculos_assistivos.capture import require_camera_permission


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Executa yolo predict com pop-up de permissão"
    )
    parser.add_argument(
        "--model", type=str, default="yolo11n.pt", help="Modelo YOLO (default: yolo11n.pt)"
    )
    parser.add_argument(
        "--source", type=str, default="0", help="Fonte de vídeo/câmera (default: 0)"
    )
    parser.add_argument(
        "--device", type=str, default="cpu", help="Dispositivo (default: cpu)"
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cmd_args = [
        "predict",
        f"model={args.model}",
        f"source={args.source}",
        "show=True",
        f"device={args.device}",
    ]

    require_camera_permission(
        "Execução do yolo predict",
        f"Comando: yolo {' '.join(cmd_args)}",
    )

    yolo_exe = os.path.join(os.path.dirname(sys.executable), "yolo.exe")
    cmd = [yolo_exe, *cmd_args] if os.path.exists(yolo_exe) else ["yolo", *cmd_args]
    return subprocess.run(cmd).returncode


if __name__ == "__main__":
    sys.exit(main())
