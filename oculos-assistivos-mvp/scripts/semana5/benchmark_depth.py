"""benchmark_depth.py — Etapa 0 do plano de profundidade 3D gratuita.

Compara modelos locais de profundidade monocular (sem custo, sem nuvem):
  - midas_small                 (baseline/fallback, relativo)
  - dav2_small                  (Depth Anything V2 Small relativo, Apache-2.0)
  - dav2_metric_indoor_small    (Depth Anything V2 Metric Indoor Small, metros aproximados)
  - dav2_metric_outdoor_small   (opcional, metros aproximados para externo)

Mede latência (ms), p95, FPS teórico, VRAM pico, ordenação de profundidade por
terços (esquerda/frente/direita) e concordância entre modelos. Salva CSV por
inferência em `data/logs/benchmark_depth_<timestamp>.csv` e resumo JSON em
`data/logs/resumo_depth_<timestamp>.json` (prefixo diferente de
`benchmark_*.json`, usado pelo benchmark de FPS da semana 1).

Uso:
    python scripts/semana5/benchmark_depth.py --images "data/samples/*.jpg" --frames 20
    python scripts/semana5/benchmark_depth.py --camera 0 --frames 20 --com-yolo

Observação: as distâncias de modelos métricos são aproximadas; o benchmark
serve para comparar custo/desempenho, não para atestar segurança.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import gc
import glob
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from oculos_assistivos.depth import criar_depth_source  # noqa: E402
from oculos_assistivos.depth.base import resolver_device  # noqa: E402

MODELOS_PADRAO = ["midas_small", "dav2_small", "dav2_metric_indoor_small"]
ZONAS = ("left", "center", "right")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark de modelos de profundidade locais")
    origem = parser.add_mutually_exclusive_group(required=False)
    origem.add_argument(
        "--images",
        nargs="+",
        help="Arquivos, diretório ou padrão glob de imagens (ex.: pasta/*.jpg)",
    )
    origem.add_argument(
        "--camera", type=int, default=None, help="Índice da câmera para capturar frames"
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=MODELOS_PADRAO,
        help=f"Modelos a comparar (padrão: {' '.join(MODELOS_PADRAO)})",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=20,
        help="Inferências cronometradas por modelo (padrão: 20)",
    )
    parser.add_argument("--warmup", type=int, default=3, help="Inferências de aquecimento (padrão: 3)")
    parser.add_argument(
        "--device",
        default=None,
        help="Dispositivo: auto | cuda | cpu (padrão: OCULOS_DEPTH_DEVICE ou auto)",
    )
    parser.add_argument(
        "--com-yolo",
        action="store_true",
        help="Carrega YOLOE-26s-seg junto e mede latência/VRAM combinadas",
    )
    parser.add_argument(
        "--yolo-model",
        default="yoloe-26s-seg.pt",
        help="Detector usado com --com-yolo (padrão: yoloe-26s-seg.pt)",
    )
    parser.add_argument(
        "--log-dir",
        default=str(ROOT / "data" / "logs"),
        help="Diretório de saída (padrão: data/logs)",
    )
    return parser.parse_args()


def _carregar_frames(args: argparse.Namespace) -> tuple[list[np.ndarray], list[str]]:
    caminhos: list[str] = []
    if args.images:
        for entrada in args.images:
            p = Path(entrada)
            if p.is_dir():
                for padrao in ("*.jpg", "*.jpeg", "*.png"):
                    caminhos.extend(sorted(str(x) for x in p.glob(padrao)))
            elif p.is_file():
                caminhos.append(str(p))
            else:
                caminhos.extend(sorted(glob.glob(entrada)))
    elif args.camera is not None:
        try:
            from oculos_assistivos.capture import require_camera_permission

            require_camera_permission(
                "Benchmark de profundidade",
                "Acesso à câmera para capturar frames do benchmark de profundidade.",
            )
        except Exception as exc:
            print(f"Aviso: permissão de câmera não confirmada ({exc}); tentando abrir.", file=sys.stderr)
        cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(args.camera)
        if not cap.isOpened():
            raise RuntimeError(f"Não foi possível abrir a câmera {args.camera}")
        frames: list[np.ndarray] = []
        try:
            for _ in range(5):  # descarta exposição inicial
                cap.read()
            for _ in range(max(args.frames, 1)):
                ok, frame = cap.read()
                if ok and frame is not None:
                    frames.append(frame)
                    caminhos.append(f"camera{args.camera}")
        finally:
            cap.release()
        return frames, caminhos
    else:
        raise SystemExit(
            "Informe --images (arquivos/diretório/glob) ou --camera N para capturar frames."
        )

    frames = []
    nomes = []
    for caminho in caminhos:
        img = cv2.imread(caminho)
        if img is None:
            print(f"Ignorando imagem ilegível: {caminho}", file=sys.stderr)
            continue
        frames.append(img)
        nomes.append(Path(caminho).name)
    if not frames:
        raise SystemExit("Nenhuma imagem válida carregada para o benchmark.")
    return frames, nomes


def _medir_tercos(mapa: np.ndarray) -> tuple[tuple[str, ...], dict[str, float]]:
    """Mediana por terço na faixa central (35-80% da altura), sem teto/chão.

    Convenção canônica: menor valor = mais perto. Devolve a ordem do terço mais
    próximo ao mais distante e as medianas por zona.
    """
    h, w = mapa.shape[:2]
    y0, y1 = int(h * 0.35), max(int(h * 0.80), int(h * 0.35) + 1)
    terco = max(1, w // 3)
    faixas = {
        "left": mapa[y0:y1, :terco],
        "center": mapa[y0:y1, terco : 2 * terco],
        "right": mapa[y0:y1, 2 * terco :],
    }
    medianas = {
        z: float(np.median(rec)) if rec.size else float("nan")
        for z, rec in faixas.items()
    }
    ordem = tuple(sorted(ZONAS, key=lambda z: medianas[z]))
    return ordem, medianas


def _kendall_tau_3(a: tuple[str, ...], b: tuple[str, ...]) -> float:
    """Tau de Kendall entre duas ordenações de 3 zonas (1 = igual, -1 = reversa)."""
    pos_a = {z: i for i, z in enumerate(a)}
    concord = discord = 0
    for i in range(len(ZONAS)):
        for j in range(i + 1, len(ZONAS)):
            za, zb = ZONAS[i], ZONAS[j]
            sa = pos_a[za] - pos_a[zb]
            sb = b.index(za) - b.index(zb)
            if sa * sb > 0:
                concord += 1
            elif sa * sb < 0:
                discord += 1
    return (concord - discord) / 3.0


def _percentil(valores: list[float], p: float) -> float:
    if not valores:
        return float("nan")
    ordenados = sorted(valores)
    idx = min(int(p * len(ordenados)), len(ordenados) - 1)
    return float(ordenados[idx])


def _sincronizar(device: str) -> None:
    if str(device).startswith("cuda"):
        import torch

        torch.cuda.synchronize()


def _vram_mb() -> tuple[float | None, float | None]:
    try:
        import torch

        if not torch.cuda.is_available():
            return None, None
        return (
            round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1),
            round(torch.cuda.max_memory_reserved() / (1024 * 1024), 1),
        )
    except Exception:
        return None, None


def _carregar_yolo(args: argparse.Namespace, device: str):
    from ultralytics import YOLOE

    caminho = ROOT / args.yolo_model
    modelo = YOLOE(str(caminho) if caminho.is_file() else args.yolo_model)
    npz = ROOT / "yoloe_classes_oculos.npz"
    if npz.is_file():
        modelo.load_prompt_embeddings(str(npz))
    modelo.to(device)
    dummy = np.zeros((480, 640, 3), dtype=np.uint8)
    modelo(dummy, conf=0.12, imgsz=640, verbose=False)
    return modelo


def main() -> int:
    args = _parse_args()
    if args.frames < 1:
        print("--frames deve ser >= 1", file=sys.stderr)
        return 2
    device = resolver_device(args.device)
    frames, nomes = _carregar_frames(args)
    print(
        f"Benchmark de profundidade | device={device} | {len(frames)} imagem(ns) | "
        f"{args.frames} inferências/modelo | modelos={args.models}",
        flush=True,
    )

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = log_dir / f"benchmark_depth_{stamp}.csv"
    json_path = log_dir / f"resumo_depth_{stamp}.json"

    import torch

    yolo = None
    yolo_erro = None
    if args.com_yolo:
        try:
            yolo = _carregar_yolo(args, device)
            print("YOLOE carregado junto para medir convivência (VRAM/latência).", flush=True)
        except Exception as exc:
            yolo_erro = f"{type(exc).__name__}: {exc}"
            print(f"Aviso: YOLOE não pôde ser carregado ({yolo_erro}); seguindo só com profundidade.", file=sys.stderr)

    linhas: list[dict] = []
    resumo_modelos: dict[str, dict] = {}
    ordens_por_modelo: dict[str, list[tuple[str, ...]]] = {}
    erros: dict[str, str] = {}

    for nome in args.models:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        try:
            source = criar_depth_source(nome, device=device, permitir_fallback=False)
            source.aquecer()
            _sincronizar(device)
        except Exception as exc:
            erros[nome] = f"{type(exc).__name__}: {exc}"
            print(f"\n[{nome}] FALHOU: {erros[nome]}", flush=True)
            continue
        carga_ms = (time.perf_counter() - t0) * 1000.0

        # Aquecimento adicional (kernels/realocações) sem cronometrar.
        for _ in range(args.warmup):
            source.ler(frames[0])
        _sincronizar(device)

        latencias: list[float] = []
        infer_ms_lista: list[float] = []
        latencias_yolo: list[float] = []
        ordens: list[tuple[str, ...]] = []
        is_metric = False
        source_nome = nome
        for i in range(args.frames):
            frame = frames[i % len(frames)]
            img_nome = nomes[i % len(nomes)]
            yolo_ms = None
            if yolo is not None:
                _sincronizar(device)
                ty = time.perf_counter()
                yolo(frame, conf=0.12, imgsz=640, verbose=False)
                _sincronizar(device)
                yolo_ms = (time.perf_counter() - ty) * 1000.0
                latencias_yolo.append(yolo_ms)
            _sincronizar(device)
            t_inf = time.perf_counter()
            df = source.ler(frame, timestamp=float(i))
            _sincronizar(device)
            lat_ms = (time.perf_counter() - t_inf) * 1000.0
            latencias.append(lat_ms)
            infer_ms_lista.append(float(df.infer_ms))
            is_metric = bool(df.is_metric)
            source_nome = df.source
            mapa = df.depth_m if df.is_metric else df.depth_rel
            ordem, medianas = _medir_tercos(mapa)
            ordens.append(ordem)
            linhas.append(
                {
                    "timestamp": stamp,
                    "modelo": nome,
                    "source": source_nome,
                    "frame_indice": i,
                    "imagem": img_nome,
                    "latencia_ms": round(lat_ms, 2),
                    "infer_ms": round(float(df.infer_ms), 2),
                    "is_metric": is_metric,
                    "terco_mais_perto": ordem[0],
                    "ordem_tercos": ">".join(ordem),
                    "mediana_left": round(medianas["left"], 5),
                    "mediana_center": round(medianas["center"], 5),
                    "mediana_right": round(medianas["right"], 5),
                    "yolo_ms": round(yolo_ms, 2) if yolo_ms is not None else None,
                }
            )

        vram_pico, vram_reservada = _vram_mb()
        media = sum(latencias) / len(latencias)
        terco_moda = max(set(o[0] for o in ordens), key=[o[0] for o in ordens].count)
        entrada = {
            "modelo": nome,
            "source": source_nome,
            "is_metric": is_metric,
            "carregamento_ms": round(carga_ms, 1),
            "n_inferencias": len(latencias),
            "latencia_media_ms": round(media, 2),
            "latencia_mediana_ms": round(_percentil(latencias, 0.5), 2),
            "latencia_p95_ms": round(_percentil(latencias, 0.95), 2),
            "latencia_max_ms": round(max(latencias), 2),
            "fps_teorico": round(1000.0 / media, 1) if media > 0 else None,
            "vram_pico_mb": vram_pico,
            "vram_reservada_pico_mb": vram_reservada,
            "terco_mais_perto_mais_comum": terco_moda,
            "infer_ms_medio": round(sum(infer_ms_lista) / len(infer_ms_lista), 2),
        }
        if latencias_yolo:
            media_yolo = sum(latencias_yolo) / len(latencias_yolo)
            entrada.update(
                {
                    "yolo_media_ms": round(media_yolo, 2),
                    "yolo_p95_ms": round(_percentil(latencias_yolo, 0.95), 2),
                    "total_media_ms": round(media_yolo + media, 2),
                    "fps_teorico_total": round(1000.0 / (media_yolo + media), 1),
                }
            )
        resumo_modelos[nome] = entrada
        ordens_por_modelo[nome] = ordens
        print(
            f"[{nome}] {entrada['latencia_media_ms']:.1f} ms (p95 {entrada['latencia_p95_ms']:.1f}) | "
            f"FPS teórico {entrada['fps_teorico']} | VRAM pico {vram_pico} MB | "
            f"métrico={is_metric} | terço mais perto (moda)={terco_moda}",
            flush=True,
        )
        del source
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Concordância de ordenação entre pares de modelos (mesmos frames).
    concordancia: dict[str, dict] = {}
    nomes_ok = list(ordens_por_modelo)
    for i, a in enumerate(nomes_ok):
        for b in nomes_ok[i + 1 :]:
            n = min(len(ordens_por_modelo[a]), len(ordens_por_modelo[b]))
            if n == 0:
                continue
            taus = [
                _kendall_tau_3(ordens_por_modelo[a][k], ordens_por_modelo[b][k])
                for k in range(n)
            ]
            acordo_perto = sum(
                1 for k in range(n) if ordens_por_modelo[a][k][0] == ordens_por_modelo[b][k][0]
            ) / n
            acordo_longe = sum(
                1 for k in range(n) if ordens_por_modelo[a][k][-1] == ordens_por_modelo[b][k][-1]
            ) / n
            concordancia[f"{a}_vs_{b}"] = {
                "frames": n,
                "tau_kendall_medio": round(sum(taus) / n, 3),
                "acordo_terco_mais_perto": round(acordo_perto, 3),
                "acordo_terco_mais_longe": round(acordo_longe, 3),
            }

    campos = [
        "timestamp",
        "modelo",
        "source",
        "frame_indice",
        "imagem",
        "latencia_ms",
        "infer_ms",
        "is_metric",
        "terco_mais_perto",
        "ordem_tercos",
        "mediana_left",
        "mediana_center",
        "mediana_right",
        "yolo_ms",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=campos)
        escritor.writeheader()
        for linha in linhas:
            escritor.writerow(linha)

    resumo = {
        "timestamp": stamp,
        "device": device,
        "cuda_available": bool(torch.cuda.is_available()),
        "n_imagens": len(frames),
        "imagens": sorted(set(nomes)),
        "frames_por_modelo": args.frames,
        "com_yolo": bool(args.com_yolo and yolo is not None),
        "yolo_erro": yolo_erro,
        "modelos": resumo_modelos,
        "erros": erros,
        "concordancia_entre_modelos": concordancia,
        "csv_path": str(csv_path),
        "nota": (
            "Latências/VRAM medidas localmente; distâncias de modelos métricos "
            "são aproximadas e não garantem segurança do caminho."
        ),
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(resumo, f, indent=2, ensure_ascii=False)

    print("\nConcordância de ordenação entre terços:")
    for par, dados in concordancia.items():
        print(
            f"  {par}: tau={dados['tau_kendall_medio']:+.3f} "
            f"acordo_mais_perto={dados['acordo_terco_mais_perto']:.2f} "
            f"acordo_mais_longe={dados['acordo_terco_mais_longe']:.2f}"
        )
    print(f"\nCSV: {csv_path}")
    print(f"Resumo JSON: {json_path}")
    if erros:
        print(f"Modelos com erro: {', '.join(erros)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
