"""capture_baseline.py — Semana 1

Captura vídeo contínuo da câmera, mede FPS e latência captura→exibição,
e grava log em CSV para linha de base de desempenho.
"""

import argparse
import csv
import datetime
import os
import sys
import time

import cv2

from oculos_assistivos.capture import require_camera_permission


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Baseline de captura de câmera")
    parser.add_argument(
        "--camera", type=int, default=0, help="Índice da câmera (default: 0)"
    )
    parser.add_argument(
        "--fps", type=int, default=15, help="FPS alvo (default: 15)"
    )
    parser.add_argument(
        "--duration",
        type=int,
        default=60,
        help="Duração em segundos (0 = infinito, default: 60)",
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        default="data/logs",
        help="Diretório de logs (default: data/logs)",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Rodar sem janela de exibição (headless)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    require_camera_permission(
        "Captura de câmera (capture_baseline)",
        f"Câmera: {args.camera} | FPS alvo: {args.fps} | Duração: {args.duration}s",
    )
    os.makedirs(args.log_dir, exist_ok=True)

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        # Fallback para backend padrão
        cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(
            f"Erro: não foi possível abrir a câmera {args.camera}",
            file=sys.stderr,
        )
        return 1

    cap.set(cv2.CAP_PROP_FPS, args.fps)

    timestamp_file = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(args.log_dir, f"capture_{timestamp_file}.csv")

    frame_id = 0
    start_time = time.perf_counter()
    last_fps_time = start_time
    fps_count = 0
    dropped = 0
    fps_instante = 0.0

    try:
        with open(log_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "frame_id",
                    "timestamp_captura",
                    "timestamp_exibicao",
                    "latencia_ms",
                    "fps_instante",
                    "dropped",
                ]
            )

            while True:
                ret, frame = cap.read()
                if not ret:
                    dropped += 1
                    print("Frame dropado", file=sys.stderr)
                    time.sleep(0.01)
                    if (
                        args.duration > 0
                        and (time.perf_counter() - start_time) > args.duration
                    ):
                        break
                    continue

                capture_ts = time.perf_counter()

                fps_count += 1
                now = time.perf_counter()
                elapsed_fps = now - last_fps_time
                if elapsed_fps >= 1.0:
                    fps_instante = fps_count / elapsed_fps
                    fps_count = 0
                    last_fps_time = now
                else:
                    fps_instante = fps_count / max(elapsed_fps, 0.001)

                should_stop = False
                if not args.no_display:
                    overlay = frame.copy()
                    cv2.putText(
                        overlay,
                        f"FPS: {fps_instante:.1f} | Frame: {frame_id}",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2,
                    )
                    cv2.imshow("Baseline Captura", overlay)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        should_stop = True

                display_ts = time.perf_counter()
                latency_ms = (display_ts - capture_ts) * 1000.0

                writer.writerow(
                    [
                        frame_id,
                        f"{capture_ts:.6f}",
                        f"{display_ts:.6f}",
                        f"{latency_ms:.3f}",
                        f"{fps_instante:.2f}",
                        dropped,
                    ]
                )
                frame_id += 1

                if should_stop or (
                    args.duration > 0
                    and (time.perf_counter() - start_time) > args.duration
                ):
                    break

    finally:
        cap.release()
        if not args.no_display:
            cv2.destroyAllWindows()
        total_time = time.perf_counter() - start_time
        print(f"Concluído. Frames: {frame_id}, Dropped: {dropped}, Tempo: {total_time:.1f}s")
        print(f"Log salvo em: {log_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())