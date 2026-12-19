"""guia_ao_vivo.py — Semana 5

Óculos assistivos: câmera + YOLO + MiDaS -> pipeline espacial ->
Nemotron Voice Agent (guia em português do Brasil, resposta de voz em tempo real).

Modos:
- ao vivo (padrão): câmera + YOLO + MiDaS, janela ao vivo, exige pop-up de permissão
- sintético (--synthetic): cena artificial sem câmera, para validar sem hardware

Regras do projeto (GEMINI.md):
- Pop-up de permissão antes de usar a câmera
- Visualização ao vivo sempre aberta (show=True / cv2.imshow)
- Nunca headless por padrão

Exemplos:
    python scripts/semana5/guia_ao_vivo.py --camera 0 --duration 60
    python scripts/semana5/guia_ao_vivo.py --synthetic --synthetic-frames 120 --no-nemotron
    python scripts/semana5/guia_ao_vivo.py --camera 0 --calibrate-distance 2.0 --calibrate-raw 400
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import datetime
import logging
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
from oculos_assistivos.voice.guia_pipeline import GuiaPipeline, falar_localmente
from oculos_assistivos.voice.nemotron_client import NemotronRealtimeClient

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("guia_ao_vivo")

ALERT_COLUMNS = [
    "frame_id", "timestamp", "track_id", "severity", "class_name",
    "zone", "distance_m", "distance_is_metric", "message",
]
EVENT_COLUMNS = [
    "frame_id", "timestamp", "type", "class_name", "confidence",
    "zone", "distance_m", "distance_is_metric", "severity", "track_id", "approaching",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Guia de voz ao vivo — óculos assistivos + Nemotron Voice Agent"
    )
    parser.add_argument("--camera", type=int, default=0, help="Índice da câmera")
    parser.add_argument("--yolo-model", type=str, default="yolo11n.pt")
    parser.add_argument("--midas-model", type=str, default="MiDaS_small")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument(
        "--duration", type=int, default=60, help="Segundos (0 = infinito)"
    )
    parser.add_argument("--log-dir", type=str, default="data/logs")
    parser.add_argument(
        "--no-display", action="store_true", help="Não abrir janela ao vivo (apenas teste)"
    )
    parser.add_argument(
        "--no-nemotron",
        action="store_true",
        help="Não conectar ao Nemotron (só TTS local / log)",
    )
    parser.add_argument(
        "--nemotron-url",
        type=str,
        default="wss://localhost:7860/v1",
        help="URL WebSocket do Nemotron Realtime Gateway",
    )
    parser.add_argument(
        "--calibrate-distance",
        type=float,
        default=None,
        metavar="METROS",
        help="Calibra escala métrica (distância real do objeto referência)",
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
        help="Cena sintética offline (sem câmera, sem pop-up)",
    )
    parser.add_argument(
        "--synthetic-frames", type=int, default=120, help="Frames na cena sintética"
    )
    return parser.parse_args()


def make_calibrator(args: argparse.Namespace) -> DepthCalibrator:
    calib = DepthCalibrator()
    if args.calibrate_distance and args.calibrate_raw:
        calib.calibrate(args.calibrate_raw, args.calibrate_distance)
        logger.info(
            "Calibração aplicada: raw=%.1f -> %.1f m (k=%.4f)",
            args.calibrate_raw, args.calibrate_distance, calib.k,
        )
    elif args.synthetic:
        calib.calibrate(150.0, 4.0)
        logger.info("Calibração sintética de demonstração aplicada.")
    return calib


def open_logs(log_dir: str):
    os.makedirs(log_dir, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    alert_path = os.path.join(log_dir, f"alertas_guia_{stamp}.csv")
    event_path = os.path.join(log_dir, f"eventos_guia_{stamp}.csv")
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
    """Gera cena sintética: pessoa caminhando em direção à câmera no centro."""
    width, height = 640, 480
    progress = frame_id / max(total - 1, 1)
    box_h = int(60 + progress * 320)
    box_w = int(box_h * 0.45)
    cx = width // 2 + int(30 * np.sin(frame_id / 8.0))
    y2 = height - int(20 * (1 - progress))
    y1 = y2 - box_h
    x1 = cx - box_w // 2
    x2 = cx + box_w // 2
    det = Detection(
        frame_id=frame_id,
        timestamp=frame_id / 15.0,
        class_id=0,
        class_name="person",
        confidence=0.90,
        x1=float(x1),
        y1=float(max(0, y1)),
        x2=float(x2),
        y2=float(y2),
    )
    depth = np.full((height, width), 100.0, dtype=np.float32)
    person_depth = 150.0 + progress * 750.0
    depth[max(0, y1):y2, x1:x2] = person_depth
    return [det], depth, float(depth.min()), float(depth.max()), width


async def _connect_nemotron(nemotron_client: NemotronRealtimeClient) -> bool:
    """Tenta conectar ao Nemotron. Retorna True se sucesso."""
    try:
        await nemotron_client.connect()
        return True
    except Exception as exc:
        logger.warning("Nemotron não disponível: %s", exc)
        return False


async def run_synthetic(args: argparse.Namespace) -> int:
    calib = make_calibrator(args)
    pipeline = SpatialPipeline(
        source="synthetic", calibrator=calib, alert_config=AlertConfig()
    )
    guia = GuiaPipeline(nemotron=None, alert_cooldown_s=6.0)
    alert_path, event_path, stamp = open_logs(args.log_dir)
    logger.info(
        "Modo sintético: %d frames | alertas -> %s", args.synthetic_frames, alert_path
    )

    nemotron_client = NemotronRealtimeClient(base_url=args.nemotron_url)
    nemotron_ready = not args.no_nemotron
    if nemotron_ready:
        nemotron_ready = await _connect_nemotron(nemotron_client)
        if nemotron_ready:
            guia.nemotron = nemotron_client
        else:
            logger.warning("Usando TTS local como fallback")

    n_alerts = 0
    nemotron_task = None
    if nemotron_ready:
        nemotron_task = asyncio.create_task(nemotron_client.listen())

    try:
        with open(alert_path, "w", newline="", encoding="utf-8") as af, open(
            event_path, "w", newline="", encoding="utf-8"
        ) as ef:
            aw, ew = csv.writer(af), csv.writer(ef)
            aw.writerow(ALERT_COLUMNS)
            ew.writerow(EVENT_COLUMNS)
            for frame_id in range(args.synthetic_frames):
                dets, depth, dmin, dmax, width = synthetic_scene(
                    frame_id, args.synthetic_frames
                )
                result = pipeline.process_frame(
                    frame_id, frame_id / 15.0, dets, depth, dmin, dmax, width
                )
                for ev in result.events:
                    write_event(ew, ev)
                for ev, msg in result.alerts:
                    write_alert(aw, ev, msg)
                    n_alerts += 1
                    logger.info("[frame %d] %s", frame_id, msg)
                    if nemotron_ready:
                        try:
                            await guia.process_frame_result(result)
                        except Exception as exc:
                            logger.warning("Falha no Nemotron, TTS local: %s", exc)
                            falar_localmente(msg)
                    else:
                        falar_localmente(msg)
                if frame_id % 15 == 0:
                    logger.info("frame %3d | %s", frame_id, result.map_summary)

        logger.info("Concluído. Alertas: %d", n_alerts)
        logger.info("Log de eventos: %s", event_path)
        logger.info("Log de alertas: %s", alert_path)
    finally:
        if nemotron_task:
            nemotron_task.cancel()
        if nemotron_ready:
            try:
                await nemotron_client.close()
            except Exception:
                pass
    return 0


def run_live(args: argparse.Namespace) -> int:
    require_camera_permission(
        "Guia de voz ao vivo (óculos assistivos + Nemotron)",
        (
            f"Câmera: {args.camera} | YOLO: {args.yolo_model} | MiDaS: {args.midas_model} | "
            f"Duração: {args.duration}s | Nemotron: {args.nemotron_url}"
        ),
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
    logger.info("Dispositivo: %s", device)
    logger.info("Carregando YOLO...")
    yolo = YOLO(args.yolo_model)
    yolo.to(device)
    dummy = np.zeros((480, 640, 3), dtype=np.uint8)
    _ = yolo(dummy, conf=args.conf, verbose=False)

    logger.info("Carregando MiDaS...")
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
        logger.error("Não foi possível abrir a câmera %d", args.camera)
        return 1

    alert_path, event_path, _ = open_logs(args.log_dir)
    logger.info("Logs: %s | %s", alert_path, event_path)

    # Cliente Nemotron (opcional, com reconexão)
    nemotron_client = NemotronRealtimeClient(base_url=args.nemotron_url)
    nemotron_ready = not args.no_nemotron
    guia = GuiaPipeline(nemotron=nemotron_client if nemotron_ready else None, alert_cooldown_s=6.0)

    # Cria UM event loop persistente para todo o ciclo do Nemotron.
    # Isso evita o erro "Event bound to a different event loop" que ocorria
    # quando asyncio.run() era chamado repetidamente, criando loops distintos.
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    if nemotron_ready:
        try:
            nemotron_ready = loop.run_until_complete(_connect_nemotron(nemotron_client))
            if nemotron_ready:
                guia.nemotron = nemotron_client
                logger.info("Nemotron conectado — respostas de voz via agente na nuvem")
            else:
                logger.warning("Nemotron indisponível, usando TTS local")
        except Exception as exc:
            logger.warning("Falha ao conectar Nemotron: %s", exc)
            nemotron_ready = False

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
                    logger.warning("Frame dropado")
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
                    logger.info("[ALERTA] %s", msg)

                    # Envia para o Nemotron (assíncrono, usa o loop persistente)
                    if nemotron_ready:
                        try:
                            loop.run_until_complete(guia.process_frame_result(result))
                        except Exception as exc:
                            logger.warning("Falha no Nemotron, TTS local: %s", exc)
                            falar_localmente(msg)
                    else:
                        falar_localmente(msg)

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
                    cv2.imshow("Guia de voz — YOLO | MiDaS | Nemotron", combo)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                frame_id += 1
                if args.duration > 0 and (time.perf_counter() - start) > args.duration:
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if nemotron_ready:
            try:
                loop.run_until_complete(nemotron_client.close())
            except Exception:
                pass
        total = time.perf_counter() - start
        logger.info(
            "Concluído. Frames: %d, Tempo: %.1fs, Alertas: %d", frame_id, total, n_alerts
        )
        logger.info("Log de alertas: %s", alert_path)
        logger.info("Log de eventos: %s", event_path)
    return 0


def main() -> int:
    args = parse_args()
    if args.synthetic:
        return asyncio.run(run_synthetic(args))
    return run_live(args)


if __name__ == "__main__":
    sys.exit(main())
