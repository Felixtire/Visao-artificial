"""Validação de campo da profundidade (Etapa 4) — coleta e análise.

A validação física (fita métrica + referência manual de ordenação) precisa ser
feita presencialmente pelo usuário; este script organiza a coleta e analisa o
CSV resultante. Nada aqui é garantia de segurança: a profundidade monocular é
uma estimativa aproximada.

Modos:
    distancia   — para cada alvo centralizado, o usuário informa a distância
                  medida com fita (m); o script captura N frames, estima a
                  distância do alvo (se o modelo for métrico) e grava uma linha.
    ordenacao   — o usuário informa a ordem manual das zonas (esquerda, frente,
                  direita) da mais próxima para a mais distante; o script
                  calcula a ordem prevista pelo modelo e grava a comparação.
    analisar    — lê um CSV coletado, calcula erro métrico (mediana/% ≤30% na
                  faixa 0,7–3 m), concordância de ordenação (≥80% meta) e
                  monotonicidade; imprime e grava um JSON de resumo.
    modelo-csv  — cria um CSV vazio com o cabeçalho padrão.

Exemplos (rodar do root do projeto):
    python scripts/semana5/validar_profundidade_campo.py --modo modelo-csv
    python scripts/semana5/validar_profundidade_campo.py --modo distancia \\
        --modelo dav2_metric_indoor_small --csv data/logs/validacao_campo.csv
    python scripts/semana5/validar_profundidade_campo.py --modo ordenacao \\
        --modelo dav2_small --csv data/logs/validacao_campo.csv
    python scripts/semana5/validar_profundidade_campo.py --modo analisar \\
        --csv data/logs/validacao_campo.csv

Para o modo `distancia` com modelos relativos (midas_small, dav2_small), a
distância estimada em metros fica vazia (o modelo não tem escala); ainda assim
a profundidade bruta é gravada e a análise calcula monotonicidade vs fita.
Protocolo recomendado em `monitoramento/validacao_campo_profundidade.md`.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

RAIZ_PROJETO = Path(__file__).resolve().parents[2]

from oculos_assistivos.depth import (  # noqa: E402
    MODELOS_DEPTH,
    DepthFrame,
    criar_depth_source,
)
from oculos_assistivos.depth.validation import (  # noqa: E402
    COLUNAS_VALIDACAO,
    formatar_ordem,
    formatar_resumo_pt,
    ordenar_zonas_por_proximidade,
    parse_ordem_zonas,
    resumir_validacao,
)
from oculos_assistivos.spatial.guidance import (  # noqa: E402
    mapa_proximidade_legado,
)


def _agora_iso() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def _timestamp_arquivo() -> str:
    return dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def garantir_csv(caminho: Path) -> None:
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    if not caminho.exists() or caminho.stat().st_size == 0:
        with open(caminho, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=COLUNAS_VALIDACAO).writeheader()


def anexar_linha(caminho: Path, linha: dict) -> None:
    garantir_csv(caminho)
    with open(caminho, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=COLUNAS_VALIDACAO, extrasaction="ignore"
        )
        writer.writerow({c: linha.get(c, "") for c in COLUNAS_VALIDACAO})


def ler_csv(caminho: Path) -> list[dict]:
    with open(caminho, "r", newline="", encoding="utf-8-sig") as f:
        return [dict(r) for r in csv.DictReader(f)]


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


def medir_quadro_central(
    depth_frame: DepthFrame, fracao: float = 0.5
) -> tuple[float | None, float | None]:
    """Mede o alvo no recorte central do mapa de profundidade.

    Retorna `(distancia_estimada_m, profundidade_bruta_canonica)`:
    - métrico: mediana de `depth_m` no recorte central (m) e a mesma mediana;
    - relativo: `None` para metros e mediana de `depth_rel` (0..1, maior=mais
      longe) como profundidade bruta canônica.
    """
    rel = np.asarray(depth_frame.depth_rel, dtype=np.float32)
    if rel.ndim != 2 or rel.size == 0:
        return None, None
    h, w = rel.shape
    half_w = max(1, int(round(w * float(fracao) / 2.0)))
    half_h = max(1, int(round(h * float(fracao) / 2.0)))
    cx, cy = w // 2, h // 2
    x0, x1 = max(0, cx - half_w), min(w, cx + half_w)
    y0, y1 = max(0, cy - half_h), min(h, cy + half_h)
    if x1 <= x0 or y1 <= y0:
        return None, None
    if depth_frame.is_metric and depth_frame.depth_m is not None:
        roi_m = np.asarray(depth_frame.depth_m, dtype=np.float32)[y0:y1, x0:x1]
        if roi_m.size == 0:
            return None, None
        mediana = float(np.median(roi_m))
        if not np.isfinite(mediana) or mediana <= 0:
            return None, None
        return mediana, mediana
    bruto = float(np.median(rel[y0:y1, x0:x1]))
    if not np.isfinite(bruto):
        return None, None
    return None, max(0.0, min(1.0, bruto))


def capturar_medicao_distancia(
    cap,
    depth_source,
    n_frames: int = 5,
    fracao: float = 0.5,
) -> tuple[float | None, float | None, bool]:
    """Captura `n_frames` e devolve (estimada_m, bruta, is_metric)."""
    estimadas: list[float] = []
    brutos: list[float] = []
    metrico = False
    for _ in range(max(1, int(n_frames))):
        ok, frame = cap.read()
        if not ok or frame is None:
            time.sleep(0.01)
            continue
        ts = time.perf_counter()
        df = depth_source.ler(frame, ts)
        metrico = bool(df.is_metric)
        est, bruto = medir_quadro_central(df, fracao=fracao)
        if est is not None:
            estimadas.append(est)
        if bruto is not None:
            brutos.append(bruto)
        time.sleep(0.03)
    if not brutos:
        return None, None, metrico
    est_final = float(np.median(estimadas)) if estimadas else None
    bruto_final = float(np.median(brutos))
    return est_final, bruto_final, metrico


def capturar_ordem_zonas(
    cap, depth_source, n_frames: int = 3
) -> tuple[list[str] | None, bool]:
    """Captura `n_frames` e devolve a ordem de zonas modal do modelo."""
    ordens: list[tuple[str, ...]] = []
    metrico = False
    for _ in range(max(1, int(n_frames))):
        ok, frame = cap.read()
        if not ok or frame is None:
            time.sleep(0.01)
            continue
        df = depth_source.ler(frame, time.perf_counter())
        metrico = bool(df.is_metric)
        prox = mapa_proximidade_legado(df)
        ordem = ordenar_zonas_por_proximidade(prox)
        if ordem:
            ordens.append(tuple(ordem))
        time.sleep(0.03)
    if not ordens:
        return None, metrico
    contagem = Counter(ordens)
    mais_comum = max(contagem.items(), key=lambda kv: (kv[1], kv[0]))
    return list(mais_comum[0]), metrico


def _prompt(msg: str) -> str:
    try:
        return input(msg).strip()
    except EOFError:
        return ""


def modo_modelo_csv(saida: Path | None) -> int:
    destino = (
        Path(saida)
        if saida
        else RAIZ_PROJETO
        / "data"
        / "logs"
        / f"validacao_campo_{_timestamp_arquivo()}.csv"
    )
    garantir_csv(destino)
    print(f"Cabeçalho criado em {destino}")
    return 0


def modo_distancia(args) -> int:
    csv_path = (
        Path(args.csv)
        if args.csv
        else RAIZ_PROJETO
        / "data"
        / "logs"
        / f"validacao_campo_{_timestamp_arquivo()}.csv"
    )
    garantir_csv(csv_path)
    cap = _abrir_camera(args.camera, args.largura, args.altura)
    if cap is None:
        print(f"Erro: não foi possível abrir a câmera {args.camera}.", file=sys.stderr)
        return 1
    try:
        print(f"Carregando modelo {args.modelo} ({args.device})...")
        source = criar_depth_source(
            args.modelo, device=args.device, permitir_fallback=True, aquecer=True
        )
        nome_modelo = getattr(source, "nome", args.modelo)
        print(
            f"Modelo ativo: {nome_modelo} | métrico={getattr(source, 'metrico', False)} | "
            f"CSV: {csv_path}"
        )
        print(
            "Protocolo: centralize o alvo no quadrado central da câmera, afira a "
            "distância com fita métrica e digite o valor. Enter vazio no trajeto encerra.\n"
        )
        while True:
            trajeto = _prompt("Trajeto (ex.: T01) [Enter vazio encerra]: ")
            if not trajeto:
                break
            fita_txt = _prompt("Distância medida com fita (m): ").replace(",", ".")
            try:
                fita_m = float(fita_txt)
                if not np.isfinite(fita_m) or fita_m <= 0:
                    raise ValueError
            except ValueError:
                print("Valor inválido; tente novamente.")
                continue
            obs = _prompt("Observação (opcional): ")
            if args.preparar > 0:
                print(f"Capturando em {args.preparar:.1f} s... mantenha o alvo parado.")
                time.sleep(float(args.preparar))
            estimada, bruto, metrico = capturar_medicao_distancia(
                cap, source, n_frames=args.frames
            )
            if bruto is None:
                print("Falha ao capturar frames; linha não gravada.")
                continue
            erro_abs = erro_rel = ""
            if estimada is not None:
                erro_abs = f"{abs(estimada - fita_m):.3f}"
                erro_rel = f"{abs(estimada - fita_m) / fita_m * 100.0:.2f}"
            bruto_registrado = estimada if estimada is not None else bruto
            linha = {
                "data_hora": _agora_iso(),
                "trajeto": trajeto,
                "modelo": nome_modelo,
                "is_metric": str(bool(metrico)).lower(),
                "tipo": "distancia",
                "distancia_fita_m": f"{fita_m:.3f}",
                "distancia_estimada_m": (
                    f"{estimada:.3f}" if estimada is not None else ""
                ),
                "profundidade_bruta": f"{bruto_registrado:.4f}",
                "erro_abs_m": erro_abs,
                "erro_rel_pct": erro_rel,
                "ordem_manual": "",
                "ordem_modelo": "",
                "observacao": obs,
            }
            anexar_linha(csv_path, linha)
            if estimada is not None:
                print(
                    f"Gravado: fita={fita_m:.2f} m | estimado={estimada:.2f} m | "
                    f"erro={abs(estimada - fita_m) / fita_m * 100.0:.1f}% "
                    "(estimativa aproximada)."
                )
            else:
                print(
                    f"Gravado: fita={fita_m:.2f} m | modelo relativo sem metros "
                    f"(profundidade bruta={bruto_registrado:.3f})."
                )
    finally:
        cap.release()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
    return 0


def modo_ordenacao(args) -> int:
    csv_path = (
        Path(args.csv)
        if args.csv
        else RAIZ_PROJETO
        / "data"
        / "logs"
        / f"validacao_campo_{_timestamp_arquivo()}.csv"
    )
    garantir_csv(csv_path)
    cap = _abrir_camera(args.camera, args.largura, args.altura)
    if cap is None:
        print(f"Erro: não foi possível abrir a câmera {args.camera}.", file=sys.stderr)
        return 1
    try:
        print(f"Carregando modelo {args.modelo} ({args.device})...")
        source = criar_depth_source(
            args.modelo, device=args.device, permitir_fallback=True, aquecer=True
        )
        nome_modelo = getattr(source, "nome", args.modelo)
        print(f"Modelo ativo: {nome_modelo} | CSV: {csv_path}")
        print(
            "Protocolo: posicione objetos/referências em distâncias diferentes nos "
            "terços esquerda/frente/direita e informe a ordem manual da zona mais "
            "próxima para a mais distante. Enter vazio no trajeto encerra.\n"
        )
        while True:
            trajeto = _prompt("Trajeto/cena (ex.: C01) [Enter vazio encerra]: ")
            if not trajeto:
                break
            while True:
                manual_txt = _prompt(
                    "Ordem manual (mais próxima -> mais distante; ex.: "
                    "esquerda,frente,direita): "
                )
                manual = parse_ordem_zonas(manual_txt)
                if manual is not None:
                    break
                print(
                    "Ordem inválida. Use as três zonas: esquerda, frente, direita "
                    "(ou left, center, right)."
                )
            obs = _prompt("Observação (opcional): ")
            if args.preparar > 0:
                time.sleep(float(args.preparar))
            ordem_modelo, metrico = capturar_ordem_zonas(
                cap, source, n_frames=args.frames
            )
            if ordem_modelo is None:
                print("Falha ao calcular a ordem do modelo; linha não gravada.")
                continue
            linha = {
                "data_hora": _agora_iso(),
                "trajeto": trajeto,
                "modelo": nome_modelo,
                "is_metric": str(bool(metrico)).lower(),
                "tipo": "ordenacao",
                "distancia_fita_m": "",
                "distancia_estimada_m": "",
                "profundidade_bruta": "",
                "erro_abs_m": "",
                "erro_rel_pct": "",
                "ordem_manual": formatar_ordem(manual),
                "ordem_modelo": formatar_ordem(ordem_modelo),
                "observacao": obs,
            }
            anexar_linha(csv_path, linha)
            print(
                f"Gravado: manual={formatar_ordem(manual)} | "
                f"modelo={formatar_ordem(ordem_modelo)} | "
                f"{'confere' if manual == ordem_modelo else 'divergente'}."
            )
    finally:
        cap.release()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
    return 0


def modo_analisar(args) -> int:
    if not args.csv:
        print("Erro: informe --csv no modo analisar.", file=sys.stderr)
        return 2
    caminho = Path(args.csv)
    if not caminho.is_file():
        print(f"Erro: CSV não encontrado: {caminho}", file=sys.stderr)
        return 1
    linhas = ler_csv(caminho)
    resumo = resumir_validacao(linhas)
    print(formatar_resumo_pt(resumo))
    destino = (
        Path(args.json)
        if args.json
        else RAIZ_PROJETO
        / "data"
        / "logs"
        / f"resumo_validacao_campo_{_timestamp_arquivo()}.json"
    )
    destino.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "gerado_em": _agora_iso(),
        "csv_origem": str(caminho),
        "resumo": resumo,
    }
    with open(destino, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"\nResumo JSON salvo em {destino}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Coleta e análise da validação de campo da profundidade (Etapa 4). "
            "Requer coleta presencial com fita métrica."
        )
    )
    parser.add_argument(
        "--modo",
        choices=("distancia", "ordenacao", "analisar", "modelo-csv"),
        default="distancia",
    )
    parser.add_argument("--csv", type=Path, default=None, help="CSV de coleta/análise")
    parser.add_argument("--json", type=Path, default=None, help="saída do resumo (analisar)")
    parser.add_argument("--saida", type=Path, default=None, help="CSV do modo modelo-csv")
    parser.add_argument(
        "--modelo",
        default="dav2_metric_indoor_small",
        choices=sorted(MODELOS_DEPTH),
        help="fonte de profundidade local",
    )
    parser.add_argument("--device", default="auto", help="auto | cuda | cpu")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--largura", type=int, default=0)
    parser.add_argument("--altura", type=int, default=0)
    parser.add_argument("--frames", type=int, default=5, help="frames por medição")
    parser.add_argument(
        "--preparar",
        type=float,
        default=1.0,
        help="segundos de espera após os prompts antes de capturar",
    )
    args = parser.parse_args(argv)
    if args.modo == "modelo-csv":
        return modo_modelo_csv(args.saida)
    if args.modo == "analisar":
        return modo_analisar(args)
    if args.modo == "distancia":
        return modo_distancia(args)
    return modo_ordenacao(args)


if __name__ == "__main__":
    raise SystemExit(main())
