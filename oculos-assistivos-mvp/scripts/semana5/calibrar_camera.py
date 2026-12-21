"""Calibração opcional da câmera por tabuleiro de xadrez (OpenCV).

Gera `data/calibracao_camera.json` (matriz intrínseca K, distorção e FOV
horizontal efetivo), usado por `oculos_assistivos.depth.intrinsics` para a
retroprojeção 3D. É opcional: sem o arquivo, o sistema assume FOV horizontal de
65° (webcam típica) e pixels quadrados.

Uso:
    python scripts/semana5/calibrar_camera.py
    python scripts/semana5/calibrar_camera.py --cols 9 --rows 6 --square 0.025 --samples 15

Instruções:
- Imprima um tabuleiro de xadrez com `cols × rows` cantos internos (ex.: 9×6) e
  meça o lado do quadrado em metros (`--square`).
- Mostre o tabuleiro à câmera em ângulos e distâncias variados.
- Pressione `c` ou ENTER para gravar cada amostra; `q` ou ESC para cancelar
  (ou use `--auto` para gravar automaticamente a cada 0,7 s).
- São necessárias pelo menos 5 amostras (recomendado 12–20).

A calibração melhora a retroprojeção, mas não transforma a profundidade
monocular em medição exata nem em garantia de segurança.
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

RAIZ_PROJETO = Path(__file__).resolve().parents[2]
SAIDA_PADRAO = RAIZ_PROJETO / "data" / "calibracao_camera.json"


def _encontrar_cantos(cinza: np.ndarray, cols: int, rows: int):
    """Tenta detectar os cantos internos do tabuleiro (SB e clássico)."""
    padrao = (int(cols), int(rows))
    if hasattr(cv2, "findChessboardCornersSB"):
        try:
            flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_ACCURACY
            ok, cantos = cv2.findChessboardCornersSB(cinza, padrao, flags=flags)
            if ok and cantos is not None:
                return True, np.asarray(cantos, dtype=np.float32)
        except Exception:
            pass
    try:
        ok, cantos = cv2.findChessboardCorners(cinza, padrao, None)
    except Exception:
        return False, None
    if not ok or cantos is None:
        return False, None
    criterio = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        30,
        0.001,
    )
    try:
        cantos = cv2.cornerSubPix(cinza, cantos, (11, 11), (-1, -1), criterio)
    except Exception:
        pass
    return True, np.asarray(cantos, dtype=np.float32)


def _abrir_camera(indice: int, largura: int = 0, altura: int = 0):
    cap = cv2.VideoCapture(int(indice), cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(int(indice))
    if not cap.isOpened():
        return None
    if largura > 0:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(largura))
    if altura > 0:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(altura))
    return cap


def calibrar(
    camera: int = 0,
    cols: int = 9,
    rows: int = 6,
    square_m: float = 0.025,
    samples: int = 15,
    saida: Path = SAIDA_PADRAO,
    largura: int = 0,
    altura: int = 0,
    timeout_s: float = 300.0,
    auto: bool = False,
) -> int:
    """Captura amostras do tabuleiro e grava o JSON de calibração."""
    if cols < 3 or rows < 3:
        print("Erro: --cols e --rows devem ser >= 3.", file=sys.stderr)
        return 2
    if square_m <= 0:
        print("Erro: --square deve ser > 0 (metros).", file=sys.stderr)
        return 2
    if samples < 5:
        print("Erro: --samples deve ser >= 5.", file=sys.stderr)
        return 2

    cap = _abrir_camera(camera, largura, altura)
    if cap is None:
        print(
            f"Erro: não foi possível abrir a câmera {camera}. "
            "Feche outros programas que a usem e tente de novo.",
            file=sys.stderr,
        )
        return 1

    objp = np.zeros((rows * cols, 3), dtype=np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * float(square_m)
    objpoints: list[np.ndarray] = []
    imgpoints: list[np.ndarray] = []
    frame_shape: tuple[int, int] | None = None

    inicio = time.monotonic()
    ultimo_auto = 0.0
    ultimo_aviso = 0.0
    print(
        f"Tabuleiro {cols}x{rows} cantos internos, quadrado {square_m:.4f} m. "
        f"Alvo: {samples} amostras (mínimo 5)."
    )
    print("Mostre o tabuleiro em ângulos variados. 'c'/ENTER grava, 'q'/ESC sai.")
    try:
        while True:
            if timeout_s > 0 and (time.monotonic() - inicio) > timeout_s:
                print("Tempo esgotado.", file=sys.stderr)
                break
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.02)
                continue
            if frame_shape is None:
                frame_shape = (int(frame.shape[1]), int(frame.shape[0]))
                print(f"Resolução capturada: {frame_shape[0]}x{frame_shape[1]}")
            cinza = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            encontrado, cantos = _encontrar_cantos(cinza, cols, rows)
            vis = frame.copy()
            if encontrado and cantos is not None:
                cv2.drawChessboardCorners(vis, (cols, rows), cantos, True)
                cv2.putText(
                    vis,
                    "TABULEIRO OK - 'c' grava | 'q' sai",
                    (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 220, 0),
                    2,
                )
                agora = time.monotonic()
                if auto and (agora - ultimo_auto) >= 0.7:
                    objpoints.append(objp.copy())
                    imgpoints.append(cantos.reshape(-1, 1, 2).copy())
                    ultimo_auto = agora
                    print(f"Amostra {len(objpoints)}/{samples} gravada (auto).")
            else:
                cv2.putText(
                    vis,
                    "Procure o tabuleiro de xadrez",
                    (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 220),
                    2,
                )
            cv2.putText(
                vis,
                f"Amostras: {len(objpoints)}/{samples}",
                (10, vis.shape[0] - 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            if len(objpoints) >= samples:
                cv2.putText(
                    vis,
                    "Alvo atingido! ENTER para calibrar e salvar",
                    (10, 56),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 255),
                    2,
                )
            try:
                cv2.imshow("Calibracao da camera", vis)
            except Exception:
                # Ambiente sem GUI: segue coletando até timeout/auto.
                if not auto:
                    print(
                        "Sem janela gráfica; use --auto --timeout para coleta automática.",
                        file=sys.stderr,
                    )
                    break
            tecla = cv2.waitKey(1) & 0xFF
            if tecla in (ord("q"), 27):
                break
            if encontrado and cantos is not None and tecla in (ord("c"), 13, 10):
                objpoints.append(objp.copy())
                imgpoints.append(cantos.reshape(-1, 1, 2).copy())
                print(f"Amostra {len(objpoints)}/{samples} gravada.")
                if len(objpoints) >= samples:
                    break
            if tecla in (13, 10) and len(objpoints) >= samples:
                break
            if (time.monotonic() - ultimo_aviso) > 5.0:
                ultimo_aviso = time.monotonic()
    finally:
        cap.release()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass

    if frame_shape is None or len(objpoints) < 5:
        print(
            f"Erro: amostras insuficientes ({len(objpoints)}; mínimo 5). "
            "Nada foi salvo.",
            file=sys.stderr,
        )
        return 1

    w, h = frame_shape
    try:
        rms, k, dist, _rvecs, _tvecs = cv2.calibrateCamera(
            objpoints, imgpoints, (w, h), None, None
        )
    except Exception as exc:
        print(f"Erro: cv2.calibrateCamera falhou: {exc}", file=sys.stderr)
        return 1
    k = np.asarray(k, dtype=np.float64)
    dist = np.asarray(dist, dtype=np.float64).ravel()
    if not np.all(np.isfinite(k)) or k[0, 0] <= 0 or k[1, 1] <= 0:
        print("Erro: matriz intrínseca inválida.", file=sys.stderr)
        return 1
    fov_h = float(np.degrees(2.0 * np.arctan(w / (2.0 * k[0, 0]))))
    if not (10.0 < fov_h < 170.0):
        print(f"Erro: FOV horizontal calculado fora do esperado ({fov_h:.1f}°).", file=sys.stderr)
        return 1

    payload = {
        "camera_matrix": k.tolist(),
        "dist_coeffs": dist.tolist(),
        "width": int(w),
        "height": int(h),
        "fov_h_deg": round(fov_h, 3),
        "rms_reproj_px": round(float(rms), 4),
        "n_amostras": len(objpoints),
        "square_m": float(square_m),
        "pattern_inner_corners": [int(cols), int(rows)],
        "camera_index": int(camera),
        "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "observacao": (
            "Calibração para retroprojeção aproximada; a profundidade monocular "
            "continua sendo estimativa, não medição exata nem garantia."
        ),
    }
    destino = Path(saida)
    destino.parent.mkdir(parents=True, exist_ok=True)
    with open(destino, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(
        f"Calibração salva em {destino}\n"
        f"  resolução={w}x{h} | FOV horizontal={fov_h:.1f}° | "
        f"RMS={rms:.3f} px | amostras={len(objpoints)}"
    )
    if rms > 1.5:
        print(
            "Aviso: RMS alto (>1,5 px). Repita com mais amostras/ângulos variados.",
            file=sys.stderr,
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Calibra a câmera com tabuleiro de xadrez (OpenCV) -> data/calibracao_camera.json"
    )
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--cols", type=int, default=9, help="cantos internos na horizontal")
    parser.add_argument("--rows", type=int, default=6, help="cantos internos na vertical")
    parser.add_argument("--square", type=float, default=0.025, help="lado do quadrado em metros")
    parser.add_argument("--samples", type=int, default=15, help="amostras alvo (mín. 5)")
    parser.add_argument("--largura", type=int, default=0)
    parser.add_argument("--altura", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=300.0, help="segundos (0 = sem limite)")
    parser.add_argument("--auto", action="store_true", help="grava amostras automaticamente")
    parser.add_argument("--saida", type=Path, default=SAIDA_PADRAO)
    args = parser.parse_args(argv)
    return calibrar(
        camera=args.camera,
        cols=args.cols,
        rows=args.rows,
        square_m=args.square,
        samples=args.samples,
        saida=args.saida,
        largura=args.largura,
        altura=args.altura,
        timeout_s=args.timeout,
        auto=args.auto,
    )


if __name__ == "__main__":
    raise SystemExit(main())
