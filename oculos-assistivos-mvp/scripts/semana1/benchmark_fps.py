"""benchmark_fps.py — Semana 1

Executa a captura de linha de base por N segundos e imprime um resumo
de métricas (FPS, latência, VRAM, CPU) salvo em JSON.
"""

import argparse
import csv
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


def summarize_capture_csv(csv_path: str) -> dict:
    """Calcula métricas de FPS, latência e frames dropados a partir do CSV."""
    latencies: list[float] = []
    fps_values: list[float] = []
    dropped = 0
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            latencies.append(float(row["latencia_ms"]))
            fps_values.append(float(row["fps_instante"]))
            dropped = int(row["dropped"])

    if not latencies:
        return {"frames_captured": 0, "dropped_frames": dropped}

    sorted_lat = sorted(latencies)
    p95_idx = min(int(0.95 * len(sorted_lat)), len(sorted_lat) - 1)
    return {
        "frames_captured": len(latencies),
        "dropped_frames": dropped,
        "fps_avg": round(sum(fps_values) / len(fps_values), 2),
        "fps_min": round(min(fps_values), 2),
        "fps_max": round(max(fps_values), 2),
        "latency_avg_ms": round(sum(latencies) / len(latencies), 3),
        "latency_p95_ms": round(sorted_lat[p95_idx], 3),
        "latency_max_ms": round(max(latencies), 3),
    }


def main() -> int:
    args = parse_args()
    os.makedirs(args.log_dir, exist_ok=True)
    existing_csvs = set(os.listdir(args.log_dir))

    script_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "capture_baseline.py"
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

    new_csvs = sorted(
        f for f in set(os.listdir(args.log_dir)) - existing_csvs if f.endswith(".csv")
    )
    csv_stats: dict = {}
    csv_path = os.path.join(args.log_dir, new_csvs[-1]) if new_csvs else None
    if csv_path:
        csv_stats = summarize_capture_csv(csv_path)

    timestamp_file = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    if not csv_path:
        summary_status = "incomplete"
        print(
            "ERRO: nenhum CSV de captura foi gerado; benchmark sem métricas. "
            "Verifique permissão de câmera/pop-up.",
            file=sys.stderr,
        )
    elif csv_stats.get("frames_captured", 0) == 0:
        summary_status = "incomplete"
        print(
            f"AVISO: {os.path.basename(csv_path)} não contém frames capturados.",
            file=sys.stderr,
        )
    else:
        summary_status = "ok"

    summary = {
        "benchmark_duration_s": round(end - start, 3),
        "status": summary_status,
        "target_duration_s": args.duration,
        "camera": args.camera,
        "target_fps": args.fps,
        "cuda_available": bool(torch is not None and torch.cuda.is_available()),
        "vram_mb": round(get_vram_mb(), 2) if get_vram_mb() is not None else None,
        "cpu_percent": get_cpu_percent(),
        "csv_path": csv_path,
        **csv_stats,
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