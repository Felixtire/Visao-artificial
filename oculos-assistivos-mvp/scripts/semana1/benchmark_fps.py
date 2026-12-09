"""benchmark_fps.py — Semana 1

Executa a captura de linha de base por N segundos e imprime um resumo
de métricas (FPS, latência, VRAM, CPU) salvo em JSON.
"""

import argparse
import datetime
import json
import os
import subprocess
import sys
import time

import psutil

try:
    import torch
except ImportError:
    torch = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark de FPS e latência")
    parser.add_argument(
        "--camera", type=int, default=0, help="Índice da câmera (default: 0)"
    )
    parser.add_argument(
        "--fps", type=int, default=15, help="FPS alvo (default: 15)"
    )
    parser.add_argument(
        "--duration",
        type=int,
        default=120,
        help="Duração do benchmark em segundos (default: 120)",
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        default="data/logs",
        help="Diretório de logs (default: data/logs)",
    )
    return parser.parse_args()


def get_vram_mb() -> float | None:
    if torch is not None and torch.cuda.is_available():
        return torch.cuda.memory_allocated() / (1024 * 1024)
    return None


def get_cpu_percent() -> float | None:
    if psutil is not None:
        return psutil.cpu_percent(interval=0.1)
    return None


def main() -> int:
    args = parse_args()
    os.makedirs(args.log_dir, exist_ok=True)

    script_path = os.path.join(
        "scripts", "semana1", "capture_baseline.py"
    )
    cmd = [
        sys.executable,
        script_path,
        "--camera",
        str(args.camera),
        "--fps",
        str(args.fps),
        "--duration",
        str(args.duration),
        "--log-dir",
        args.log_dir,
    ]

    print(f"Iniciando benchmark por {args.duration}s...")
    start = time.perf_counter()
    result = subprocess.run(cmd, capture_output=True, text=True)
    end = time.perf_counter()

    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr, file=sys.stderr)
        return result.returncode

    timestamp_file = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    summary = {
        "benchmark_duration_s": round(end - start, 3),
        "target_duration_s": args.duration,
        "camera": args.camera,
        "target_fps": args.fps,
        "vram_mb": round(get_vram_mb(), 2) if get_vram_mb() is not None else None,
        "cpu_percent": get_cpu_percent(),
        "log_dir": args.log_dir,
        "timestamp": timestamp_file,
    }

    summary_path = os.path.join(
        args.log_dir, f"benchmark_{timestamp_file}.json"
    )
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Resumo salvo em: {summary_path}")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())