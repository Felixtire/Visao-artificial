"""depth_baseline.py — Semana 3

Estimativa de profundidade monocular com MiDaS sobre o stream da câmera.
Gera mapa de profundidade por frame, normaliza para visualização e mede
tempo de inferência. Salva log em CSV com métricas.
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

from oculos_assistivos.capture import require_camera_permission


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Profundidade monocular com MiDaS sobre câmera"
    )
    parser.add_argument(
        "--camera", type=int, default=0, help="Índice da câmera (default: 0)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="MiDaS_small",
        help="Modelo MiDaS (default: MiDaS_small)",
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


def load_midas_model(model_name: str, device: str):
    """Carrega o modelo MiDaS via torch.hub."""
    try:
        midas = torch.hub.load("intel-isl/MiDaS", model_name, trust_repo=True)
        midas.to(device)
        midas.eval()

        midas_transforms = torch.hub.load(
            "intel-isl/MiDaS", "transforms", trust_repo=True
        )

        if model_name in {"dpt_large", "dpt_hybrid"}:
            transform = midas_transforms.dpt_transform
        else:
            transform = midas_transforms.small_transform

        return midas, transform
    except Exception as exc:
        print(f"Erro ao carregar MiDaS {model_name}: {exc}", file=sys.stderr)
        raise


def main() -> int:
    args = parse_args()
    require_camera_permission(
        "Profundidade monocular MiDaS (depth_baseline)",
        f"Câmera: {args.camera} | Modelo: {args.model} | Duração: {args.duration}s",
    )
    os.makedirs(args.log_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"MiDaS rodando em: {device}", flush=True)

    midas, transform = load_midas_model(args.model, device)

    # Warmup da CUDA
    print("Aquecendo modelo...", flush=True)
    dummy = np.zeros((480, 640, 3), dtype=np.uint8)
    input_batch = transform(dummy).to(device)
    with torch.no_grad():
        _ = midas(input_batch)
    print("Aquecimento concluído.", flush=True)

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(
            f"Erro: não foi possível abrir a câmera {args.camera}",
            file=sys.stderr,
        )
        return 1

    timestamp_file = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(args.log_dir, f"depth_{timestamp_file}.csv")

    frame_id = 0
    start_time = time.perf_counter()
    inf_ms_samples: list[float] = []

    try:
        with open(log_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "frame_id",
                    "timestamp",
                    "inferencia_ms",
                    "depth_min",
                    "depth_max",
                    "depth_mean",
                ]
            )

            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Frame dropado", file=sys.stderr)
                    if (
                        args.duration > 0
                        and (time.perf_counter() - start_time) > args.duration
                    ):
                        break
                    continue

                timestamp = time.perf_counter()

                # Pré-processamento + inferência MiDaS
                t_inf0 = time.perf_counter()
                input_batch = transform(frame).to(device)
                with torch.no_grad():
                    prediction = midas(input_batch)
                t_inf1 = time.perf_counter()

                # Pós-processamento: redimensiona de volta ao tamanho original
                prediction = torch.nn.functional.interpolate(
                    prediction.unsqueeze(1),
                    size=frame.shape[:2],
                    mode="bicubic",
                    align_corners=False,
                ).squeeze()

                depth = prediction.cpu().numpy()
                depth_min = float(depth.min())
                depth_max = float(depth.max())
                depth_mean = float(depth.mean())

                # Normaliza para visualização (0-255)
                depth_norm = cv2.normalize(
                    depth, None, 0, 255, cv2.NORM_MINMAX
                )
                depth_vis = depth_norm.astype(np.uint8)
                depth_colored = cv2.applyColorMap(
                    depth_vis, cv2.COLORMAP_INFERNO
                )

                inf_ms = (t_inf1 - t_inf0) * 1000.0
                inf_ms_samples.append(inf_ms)

                writer.writerow(
                    [
                        frame_id,
                        f"{timestamp:.6f}",
                        f"{inf_ms:.3f}",
                        f"{depth_min:.4f}",
                        f"{depth_max:.4f}",
                        f"{depth_mean:.4f}",
                    ]
                )

                frame_id += 1

                if not args.no_display:
                    # Sobrepõe mapa de profundidade ao lado do frame original
                    combined = np.hstack([frame, depth_colored])
                    elapsed = time.perf_counter() - start_time
                    fps = frame_id / elapsed if elapsed > 0 else 0.0
                    cv2.putText(
                        combined,
                        f"MiDaS {args.model} | {inf_ms:.1f}ms | FPS: {fps:.1f}",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2,
                    )
                    cv2.imshow("MiDaS Profundidade", combined)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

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
        avg_inf = (
            sum(inf_ms_samples) / len(inf_ms_samples) if inf_ms_samples else 0.0
        )
        print(
            f"Concluído. Frames: {frame_id}, Tempo: {total_time:.1f}s | "
            f"Inferência média: {avg_inf:.1f}ms"
        )
        print(f"Log salvo em: {log_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())