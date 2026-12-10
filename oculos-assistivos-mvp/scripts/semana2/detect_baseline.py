"""detect_baseline.py — Semana 2

Detecção de objetos em tempo real com Ultralytics YOLO sobre o stream da câmera.
Desenha caixas delimitadoras, registra detecções em CSV e mede FPS.
"""

import argparse
import csv
import datetime
import os
import sys
import time

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from oculos_assistivos.capture import require_camera_permission


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detecção YOLO em tempo real sobre câmera"
    )
    parser.add_argument(
        "--camera", type=int, default=0, help="Índice da câmera (default: 0)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolo11n.pt",
        help="Modelo YOLO (default: yolo11n.pt)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Dispositivo de inferência: auto, cpu, cuda ou 0 (default: auto)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Limiar de confiança (default: 0.25)",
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
        "Detecção YOLO na câmera (detect_baseline)",
        f"Câmera: {args.camera} | Modelo: {args.model} | Confiança: {args.conf} | Duração: {args.duration}s",
    )
    os.makedirs(args.log_dir, exist_ok=True)

    # Carrega modelo YOLO (usa CUDA se disponível quando device=auto)
    try:
        model = YOLO(args.model)
        if args.device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            device = args.device
        model.to(device)
        print(f"YOLO rodando em: {device}", flush=True)
    except Exception as exc:
        print(f"Erro ao carregar modelo {args.model}: {exc}", file=sys.stderr)
        return 1

    # Warmup da CUDA (primeira inferência é mais lenta por alocação de GPU)
    print("Aquecendo modelo...", flush=True)
    dummy = np.zeros((480, 640, 3), dtype=np.uint8)
    _ = model(dummy, conf=args.conf, verbose=False)
    print("Aquecimento concluído.", flush=True)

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

    timestamp_file = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(args.log_dir, f"detect_{timestamp_file}.csv")

    frame_id = 0
    start_time = time.perf_counter()
    last_fps_time = start_time
    fps_count = 0
    dropped = 0
    fps_instante = 0.0
    fps_samples: list[float] = []
    inf_ms_samples: list[float] = []

    try:
        with open(log_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "frame_id",
                    "timestamp",
                    "class_id",
                    "class_name",
                    "confidence",
                    "x1",
                    "y1",
                    "x2",
                    "y2",
                ]
            )

            while True:
                ret, frame = cap.read()
                if not ret:
                    dropped += 1
                    print("Frame dropado", file=sys.stderr)
                    if (
                        args.duration > 0
                        and (time.perf_counter() - start_time) > args.duration
                    ):
                        break
                    continue

                timestamp = time.perf_counter()
                t_loop0 = time.perf_counter()

                # Inferência YOLO
                t_inf0 = time.perf_counter()
                results = model(frame, conf=args.conf, verbose=False)
                t_inf1 = time.perf_counter()

                # Processa detecções
                detections = []
                for result in results:
                    boxes = result.boxes
                    if boxes is None:
                        continue
                    for box in boxes:
                        cls_id = int(box.cls[0])
                        cls_name = model.names[cls_id]
                        conf = float(box.conf[0])
                        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
                        detections.append(
                            (cls_id, cls_name, conf, x1, y1, x2, y2)
                        )
                        writer.writerow(
                            [
                                frame_id,
                                f"{timestamp:.6f}",
                                cls_id,
                                cls_name,
                                f"{conf:.4f}",
                                f"{x1:.1f}",
                                f"{y1:.1f}",
                                f"{x2:.1f}",
                                f"{y2:.1f}",
                            ]
                        )

                # Overlay visual
                t_plot0 = time.perf_counter()
                annotated = results[0].plot()
                t_plot1 = time.perf_counter()

                t_loop1 = time.perf_counter()
                print(
                    f"Frame {frame_id}: loop={t_loop1-t_loop0:.3f}s "
                    f"inf={t_inf1-t_inf0:.3f}s plot={t_plot1-t_plot0:.3f}s "
                    f"dets={len(detections)}"
                )

                fps_count += 1
                now = time.perf_counter()
                elapsed_fps = now - last_fps_time
                if elapsed_fps >= 1.0:
                    fps_instante = fps_count / elapsed_fps
                    fps_count = 0
                    last_fps_time = now
                else:
                    fps_instante = fps_count / max(elapsed_fps, 0.001)
                fps_samples.append(fps_instante)
                inf_ms_samples.append((t_inf1 - t_inf0) * 1000.0)

                if not args.no_display:
                    cv2.putText(
                        annotated,
                        f"FPS: {fps_instante:.1f} | Model: {args.model} | Frame: {frame_id}",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2,
                    )
                    cv2.imshow("YOLO Detecção", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                frame_id += 1

                if (
                    args.duration > 0
                    and (time.perf_counter() - start_time) > args.duration
                ):
                    break

    finally:
        cap.release()
        if not args.no_display:
            cv2.destroyAllWindows()
        total_time = time.perf_counter() - start_time
        avg_fps = sum(fps_samples) / len(fps_samples) if fps_samples else 0.0
        avg_inf_ms = sum(inf_ms_samples) / len(inf_ms_samples) if inf_ms_samples else 0.0
        print(
            f"Concluído. Frames: {frame_id}, Dropped: {dropped}, Tempo: {total_time:.1f}s | "
            f"FPS médio: {avg_fps:.2f} | Inferência média: {avg_inf_ms:.1f}ms"
        )
        print(f"Log salvo em: {log_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())