"""yolo_midas_juntos.py — YOLO + MiDaS ao mesmo tempo na mesma câmera.

Abre a câmera UMA ÚNICA vez e roda detecção YOLO e estimativa de profundidade
MiDaS sobre cada frame, exibindo ambos na tela (janelas separadas).
"""
import argparse
import builtins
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
        description="YOLO + MiDaS simultâneos sobre câmera"
    )
    parser.add_argument("--camera", type=int, default=0, help="Índice da câmera")
    parser.add_argument(
        "--yolo-model", type=str, default="yolo11n.pt", help="Modelo YOLO"
    )
    parser.add_argument(
        "--midas-model", type=str, default="MiDaS_small", help="Modelo MiDaS"
    )
    parser.add_argument(
        "--conf", type=float, default=0.25, help="Limiar de confiança YOLO"
    )
    parser.add_argument(
        "--duration", type=int, default=60, help="Duração em segundos (0 = infinito)"
    )
    parser.add_argument(
        "--log-dir", type=str, default="data/logs", help="Diretório de logs"
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Rodar sem janela de exibição (headless)",
    )
    return parser.parse_args()


def load_midas(model_name: str, device: str):
    midas = torch.hub.load("intel-isl/MiDaS", model_name, trust_repo=True)
    midas.to(device)
    midas.eval()
    midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
    transform = (
        midas_transforms.dpt_transform
        if model_name in {"dpt_large", "dpt_hybrid"}
        else midas_transforms.small_transform
    )
    return midas, transform


def main() -> int:
    args = parse_args()
    require_camera_permission(
        "YOLO + MiDaS simultâneos na câmera",
        f"Câmera: {args.camera} | YOLO: {args.yolo_model} | MiDaS: {args.midas_model} | Duração: {args.duration}s",
    )
    os.makedirs(args.log_dir, exist_ok=True)

    # Responde automaticamente "y" ao prompt de confiança do torch.hub
    _orig_input = builtins.input
    builtins.input = lambda prompt="": "y"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Dispositivo: {device} (CUDA={torch.cuda.is_available()})", flush=True)

    # Carrega YOLO
    print("Carregando YOLO...", flush=True)
    yolo = YOLO(args.yolo_model)
    yolo_dev = "cuda" if torch.cuda.is_available() else "cpu"
    yolo.to(yolo_dev)
    dummy = np.zeros((480, 640, 3), dtype=np.uint8)
    _ = yolo(dummy, conf=args.conf, verbose=False)
    print("YOLO pronto.", flush=True)

    # Carrega MiDaS (baixa do torch.hub na primeira vez)
    print("Carregando MiDaS (pode demorar na primeira vez)...", flush=True)
    midas, midas_transform = load_midas(args.midas_model, device)
    dummy_t = midas_transform(dummy).to(device)
    with torch.no_grad():
        _ = midas(dummy_t)
    print("MiDaS pronto.", flush=True)

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Erro: não foi possível abrir a câmera {args.camera}", file=sys.stderr)
        return 1

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    det_log = os.path.join(args.log_dir, f"detect_{stamp}.csv")
    depth_log = os.path.join(args.log_dir, f"depth_{stamp}.csv")

    frame_id = 0
    start = time.perf_counter()

    try:
        with open(det_log, "w", newline="", encoding="utf-8") as df, open(
            depth_log, "w", newline="", encoding="utf-8"
        ) as zf:
            det_w = csv.writer(df)
            det_w.writerow(
                ["frame_id", "timestamp", "class_id", "class_name", "confidence",
                 "x1", "y1", "x2", "y2"]
            )
            dep_w = csv.writer(zf)
            dep_w.writerow(
                ["frame_id", "timestamp", "inferencia_ms", "depth_min", "depth_max", "depth_mean"]
            )

            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Frame dropado", file=sys.stderr)
                    if args.duration > 0 and (time.perf_counter() - start) > args.duration:
                        break
                    continue

                ts = time.perf_counter()

                # ---- YOLO ----
                t0 = time.perf_counter()
                results = yolo(frame, conf=args.conf, verbose=False)
                t1 = time.perf_counter()
                yolo_ms = (t1 - t0) * 1000.0
                annotated = results[0].plot()

                detections = []
                for result in results:
                    boxes = result.boxes
                    if boxes is None:
                        continue
                    for box in boxes:
                        cls_id = int(box.cls[0])
                        cls_name = yolo.names[cls_id]
                        conf = float(box.conf[0])
                        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
                        detections.append((cls_id, cls_name, conf, x1, y1, x2, y2))
                        det_w.writerow(
                            [frame_id, f"{ts:.6f}", cls_id, cls_name, f"{conf:.4f}",
                             f"{x1:.1f}", f"{y1:.1f}", f"{x2:.1f}", f"{y2:.1f}"]
                        )

                # ---- MiDaS ----
                t2 = time.perf_counter()
                input_batch = midas_transform(frame).to(device)
                with torch.no_grad():
                    prediction = midas(input_batch)
                prediction = torch.nn.functional.interpolate(
                    prediction.unsqueeze(1),
                    size=frame.shape[:2],
                    mode="bicubic",
                    align_corners=False,
                ).squeeze()
                depth = prediction.cpu().numpy()
                t3 = time.perf_counter()
                midas_ms = (t3 - t2) * 1000.0

                depth_min = float(depth.min())
                depth_max = float(depth.max())
                depth_mean = float(depth.mean())
                dep_w.writerow(
                    [frame_id, f"{ts:.6f}", f"{midas_ms:.3f}",
                     f"{depth_min:.4f}", f"{depth_max:.4f}", f"{depth_mean:.4f}"]
                )

                depth_norm = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX)
                depth_vis = depth_norm.astype(np.uint8)
                depth_colored = cv2.applyColorMap(depth_vis, cv2.COLORMAP_INFERNO)

                # Overlay de texto
                elapsed = time.perf_counter() - start
                fps = frame_id / elapsed if elapsed > 0 else 0.0
                cv2.putText(
                    annotated,
                    f"YOLO {yolo_ms:.0f}ms | FPS {fps:.1f} | Frame {frame_id}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
                )
                cv2.putText(
                    depth_colored,
                    f"MiDaS {midas_ms:.0f}ms | mean {depth_mean:.2f}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
                )

                if not args.no_display:
                    cv2.imshow("YOLO Detecao", annotated)
                    cv2.imshow("MiDaS Profundidade", depth_colored)

                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                else:
                    time.sleep(0.001)

                frame_id += 1
                if args.duration > 0 and (time.perf_counter() - start) > args.duration:
                    break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        total = time.perf_counter() - start
        print(
            f"Concluído. Frames: {frame_id}, Tempo: {total:.1f}s, "
            f"FPS médio: {frame_id/total:.2f}" if total > 0 else "",
        )
        print(f"Log detecções: {det_log}")
        print(f"Log profundidade: {depth_log}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
