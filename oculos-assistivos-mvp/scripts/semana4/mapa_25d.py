"""mapa_25d.py — Semana 4

Mapa 2.5D local e alertas de obstáculos a partir de YOLO + MiDaS.

Dois modos:
- ao vivo (padrão): câmera + YOLO + MiDaS, janela lado a lado, exige pop-up de permissão
- sintético (--synthetic): gera cena artificial (pessoa aproximando-se) sem câmera,
  útil para validar o pipeline de alertas sem hardware nem permissão

Logs:
- alertas_YYYYMMDD_HHMMSS.csv  (um alerta por linha)
- eventos_YYYYMMDD_HHMMSS.csv  (todos os eventos espaciais emitidos)
"""

import argparse
import csv
import datetime
import json
import os
import sys
import time

import cv2
import numpy as np

from oculos_assistivos.capture import require_camera_permission
from oculos_assistivos.spatial import (
    AlertConfig,
    DepthCalibrator,
    Detection,
    SpatialPipeline,
)

ALERT_COLUMNS = [
    "frame_id",
    "timestamp",
    "track_id",
    "severity",
    "class_name",
    "zone",
    "distance_m",
    "distance_is_metric",
    "message",
]
EVENT_COLUMNS = [
    "frame_id",
    "timestamp",
    "type",
    "class_name",
    "confidence",
    "zone",
    "distance_m",
    "distance_is_metric",
    "severity",
    "track_id",
    "approaching",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Mapa 2.5D e alertas de obstáculos (YOLO + MiDaS)"
    )
    parser.add_argument("--camera", type=int, default=0, help="Índice da câmera")
    parser.add_argument("--yolo-model", type=str, default="yolo11n.pt")
    parser.add_argument("--midas-model", type=str, default="MiDaS_small")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--duration", type=int, default=60, help="Segundos (0 = infinito)")
    parser.add_argument("--log-dir", type=str, default="data/logs")
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument(
        "--no-speech",
        action="store_true",
        help="Não falar alertas via TTS (só registrar no log)",
    )
    parser.add_argument(
        "--calibrate-distance",
        type=float,
        default=None,
        metavar="METROS",
        help="Calibra escala métrica: distância real do objeto usado como referência",
    )
    parser.add_argument(
        "--calibrate-raw",
        type=float,
        default=None,
        metavar="VALOR",
        help="Valor cru de profundidade medido no objeto de referência",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Roda cena sintética offline (sem câmera, sem pop-up)",
    )
    parser.add_argument(
        "--synthetic-frames",
        type=int,
        default=90,
        help="Número de frames na cena sintética (default: 90)",
    )
    return parser.parse_args()


def speak(text: str) -> None:
    """TTS best-effort; falha silenciosa se não houver engine disponível."""
    try:
        import pyttsx3

        engine = pyttsx3.init()
        engine.say(text)
        engine.runAndWait()
        engine.stop()
    except Exception:
        try:
            import subprocess
            import platform

            if platform.system() == "Windows":
                ps = (
                    "Add-Type -AssemblyName System.Speech; "
                    f"(New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak({json.dumps(text)})"
                )
                subprocess.Popen(
                    ["powershell", "-NoProfile", "-Command", ps],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
        except Exception:
            pass


def make_calibrator(args: argparse.Namespace) -> DepthCalibrator:
    calib = DepthCalibrator()
    if args.calibrate_distance and args.calibrate_raw:
        calib.calibrate(args.calibrate_raw, args.calibrate_distance)
        print(
            f"Calibração aplicada: raw={args.calibrate_raw} -> {args.calibrate_distance} m (k={calib.k:.4f})",
            flush=True,
        )
    elif args.synthetic:
        # Calibração fictícia só para a cena sintética: raw=150 -> 4 m, raw=900 -> ~0.7 m
        calib.calibrate(150.0, 4.0)
        print("Calibração sintética de demonstração aplicada (não use em medição real).")
    return calib


def open_logs(log_dir: str):
    os.makedirs(log_dir, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    alert_path = os.path.join(log_dir, f"alertas_{stamp}.csv")
    event_path = os.path.join(log_dir, f"eventos_{stamp}.csv")
    return alert_path, event_path, stamp


def write_event(writer, ev) -> None:
    writer.writerow(
        [
            ev.frame_id,
            f"{ev.timestamp:.6f}",
            ev.type,
            ev.class_name,
            f"{ev.confidence:.4f}",
            ev.zone,
            f"{ev.distance_m:.3f}",
            int(ev.distance_is_metric),
            ev.severity,
            ev.track_id if ev.track_id is not None else "",
            int(bool(ev.data.get("approaching"))),
        ]
    )


def write_alert(writer, ev, message: str) -> None:
    writer.writerow(
        [
            ev.frame_id,
            f"{ev.timestamp:.6f}",
            ev.track_id if ev.track_id is not None else "",
            ev.severity,
            ev.class_name,
            ev.zone,
            f"{ev.distance_m:.3f}",
            int(ev.distance_is_metric),
            message,
        ]
    )


def synthetic_scene(frame_id: int, total: int):
    """Gera (detections, depth_map, depth_min, depth_max, width) de uma pessoa
    caminhando em direção à câmera no centro do quadro."""
    width, height = 640, 480
    progress = frame_id / max(total - 1, 1)
    # Pessoa começa longe (área pequena, alto no frame) e aproxima (área grande)
    box_h = int(60 + progress * 320)
    box_w = int(box_h * 0.45)
    cx = width // 2 + int(30 * np.sin(frame_id / 8.0))
    y2 = height - int(20 * (1 - progress))
    y1 = y2 - box_h
    x1 = cx - box_w // 2
    x2 = cx + box_w // 2
    det = Detection(
        frame_id=frame_id,
        timestamp=frame_id / 15.0,  # relógio simulado: 15 FPS
        class_id=0,
        class_name="person",
        confidence=0.90,
        x1=float(x1),
        y1=float(max(0, y1)),
        x2=float(x2),
        y2=float(y2),
    )
    # Profundidade inversa: maior = mais perto. Fundo ~100, pessoa cresce 150 -> 900
    depth = np.full((height, width), 100.0, dtype=np.float32)
    person_depth = 150.0 + progress * 750.0
    depth[max(0, y1) : y2, x1:x2] = person_depth
    return [det], depth, float(depth.min()), float(depth.max()), width


def run_synthetic(args: argparse.Namespace) -> int:
    calib = make_calibrator(args)
    pipeline = SpatialPipeline(source="synthetic", calibrator=calib, alert_config=AlertConfig())
    alert_path, event_path, stamp = open_logs(args.log_dir)
    print(f"Modo sintético: {args.synthetic_frames} frames | alertas -> {alert_path}")

    n_alerts = 0
    with open(alert_path, "w", newline="", encoding="utf-8") as af, open(
        event_path, "w", newline="", encoding="utf-8"
    ) as ef:
        aw, ew = csv.writer(af), csv.writer(ef)
        aw.writerow(ALERT_COLUMNS)
        ew.writerow(EVENT_COLUMNS)
        for frame_id in range(args.synthetic_frames):
            dets, depth, dmin, dmax, width = synthetic_scene(frame_id, args.synthetic_frames)
            result = pipeline.process_frame(
                frame_id,
                frame_id / 15.0,
                dets,
                depth,
                dmin,
                dmax,
                width,
            )
            for ev in result.events:
                write_event(ew, ev)
            for ev, msg in result.alerts:
                write_alert(aw, ev, msg)
                n_alerts += 1
                print(f"[frame {frame_id}] {msg}")
            if frame_id % 15 == 0:
                print(f"frame {frame_id:3d} | {result.map_summary}")

    print(f"Concluído. Alertas: {n_alerts}")
    print(f"Log de eventos: {event_path}")
    print(f"Log de alertas: {alert_path}")
    return 0


def run_live(args: argparse.Namespace) -> int:
    require_camera_permission(
        "Mapa 2.5D ao vivo (YOLO + MiDaS + alertas)",
        f"Câmera: {args.camera} | YOLO: {args.yolo_model} | MiDaS: {args.midas_model} | Duração: {args.duration}s",
    )

    import torch
    from ultralytics import YOLO

    calib = make_calibrator(args)
    pipeline = SpatialPipeline(
        source=f"{args.yolo_model}+{args.midas_model}",
        calibrator=calib,
        alert_config=AlertConfig(),
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Dispositivo: {device}", flush=True)
    print("Carregando YOLO...", flush=True)
    yolo = YOLO(args.yolo_model)
    yolo.to(device)
    dummy = np.zeros((480, 640, 3), dtype=np.uint8)
    _ = yolo(dummy, conf=args.conf, verbose=False)

    print("Carregando MiDaS...", flush=True)
    midas = torch.hub.load("intel-isl/MiDaS", args.midas_model, trust_repo=True)
    midas.to(device)
    midas.eval()
    midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
    transform = (
        midas_transforms.dpt_transform
        if args.midas_model in {"dpt_large", "dpt_hybrid"}
        else midas_transforms.small_transform
    )
    with torch.no_grad():
        _ = midas(transform(dummy).to(device))

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Erro: não foi possível abrir a câmera {args.camera}", file=sys.stderr)
        return 1

    alert_path, event_path, _ = open_logs(args.log_dir)
    print(f"Logs: {alert_path} | {event_path}", flush=True)

    frame_id = 0
    start = time.perf_counter()
    n_alerts = 0
    try:
        with open(alert_path, "w", newline="", encoding="utf-8") as af, open(
            event_path, "w", newline="", encoding="utf-8"
        ) as ef:
            aw, ew = csv.writer(af), csv.writer(ef)
            aw.writerow(ALERT_COLUMNS)
            ew.writerow(EVENT_COLUMNS)
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Frame dropado", file=sys.stderr)
                    if args.duration > 0 and (time.perf_counter() - start) > args.duration:
                        break
                    continue

                ts = time.perf_counter()
                results = yolo(frame, conf=args.conf, verbose=False)
                detections: list[Detection] = []
                for result in results:
                    boxes = result.boxes
                    if boxes is None:
                        continue
                    for box in boxes:
                        cls_id = int(box.cls[0])
                        detections.append(
                            Detection(
                                frame_id=frame_id,
                                timestamp=ts,
                                class_id=cls_id,
                                class_name=yolo.names[cls_id],
                                confidence=float(box.conf[0]),
                                x1=float(box.xyxy[0][0]),
                                y1=float(box.xyxy[0][1]),
                                x2=float(box.xyxy[0][2]),
                                y2=float(box.xyxy[0][3]),
                            )
                        )

                input_batch = transform(frame).to(device)
                with torch.no_grad():
                    prediction = midas(input_batch)
                prediction = torch.nn.functional.interpolate(
                    prediction.unsqueeze(1),
                    size=frame.shape[:2],
                    mode="bicubic",
                    align_corners=False,
                ).squeeze()
                depth = prediction.cpu().numpy()

                result = pipeline.process_frame(
                    frame_id, ts, detections, depth,
                    float(depth.min()), float(depth.max()), frame.shape[1],
                )
                for ev in result.events:
                    write_event(ew, ev)
                for ev, msg in result.alerts:
                    write_alert(aw, ev, msg)
                    n_alerts += 1
                    print(f"[ALERTA] {msg}", flush=True)
                    if not args.no_speech:
                        speak(msg)

                annotated = results[0].plot()
                elapsed = time.perf_counter() - start
                fps = frame_id / elapsed if elapsed > 0 else 0.0
                cv2.putText(
                    annotated,
                    f"FPS {fps:.1f} | {result.map_summary}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
                )
                if result.alerts:
                    cv2.putText(
                        annotated,
                        result.alerts[-1][1][:80],
                        (10, annotated.shape[0] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2,
                    )
                depth_vis = cv2.applyColorMap(
                    cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8),
                    cv2.COLORMAP_INFERNO,
                )
                if not args.no_display:
                    combo = np.hstack(
                        [
                            cv2.resize(annotated, (640, 360)),
                            cv2.resize(depth_vis, (640, 360)),
                        ]
                    )
                    cv2.imshow("Mapa 2.5D — YOLO | MiDaS", combo)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                frame_id += 1
                if args.duration > 0 and (time.perf_counter() - start) > args.duration:
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        total = time.perf_counter() - start
        print(f"Concluído. Frames: {frame_id}, Tempo: {total:.1f}s, Alertas: {n_alerts}")
        print(f"Log de alertas: {alert_path}")
        print(f"Log de eventos: {event_path}")
    return 0


def main() -> int:
    args = parse_args()
    if args.synthetic:
        return run_synthetic(args)
    return run_live(args)


if __name__ == "__main__":
    sys.exit(main())
