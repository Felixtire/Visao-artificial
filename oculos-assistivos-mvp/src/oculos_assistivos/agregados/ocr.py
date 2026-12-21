"""Leitura de texto (OCR) offline com RapidOCR.

O OCR é determinístico e local: ele lê placas, rótulos, números de porta e
avisos sem passar pelo VLM. Isso reduz alucinação de texto e dá ao guia uma
fonte confiável para "leia isso".

A implementação aceita tanto o pacote `rapidocr_onnxruntime` (API clássica)
quanto o `rapidocr` mais novo, sem importar nenhum dos dois na carga do módulo.
"""

from __future__ import annotations

import importlib.util
import re
import threading
import unicodedata
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class LinhaOCR:
    texto: str
    confianca: float
    caixa: tuple[float, float, float, float] | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ResultadoOCR:
    linhas: tuple[LinhaOCR, ...]
    disponivel: bool
    erro: str | None = None

    @property
    def texto(self) -> str:
        return " | ".join(linha.texto for linha in self.linhas)

    def to_dict(self) -> dict:
        return {
            "texto": self.texto,
            "linhas": [linha.to_dict() for linha in self.linhas],
            "disponivel": self.disponivel,
            "erro": self.erro,
        }


def _modulo_ocr() -> str | None:
    for nome in ("rapidocr_onnxruntime", "rapidocr"):
        try:
            if importlib.util.find_spec(nome) is not None:
                return nome
        except (ImportError, ValueError):
            continue
    return None


def _bbox_de_caixa(caixa: Any) -> tuple[float, float, float, float] | None:
    """Converte os 4 pontos do RapidOCR (ou xyxy) em uma bbox simples."""
    if caixa is None:
        return None
    try:
        arr = np.asarray(caixa, dtype=float).reshape(-1)
        if arr.size == 4:
            x1, y1, x2, y2 = arr.tolist()
            return (float(min(x1, x2)), float(min(y1, y2)),
                    float(max(x1, x2)), float(max(y1, y2)))
        if arr.size >= 8:
            pts = arr[: 2 * (arr.size // 2)].reshape(-1, 2)
            return (
                float(pts[:, 0].min()),
                float(pts[:, 1].min()),
                float(pts[:, 0].max()),
                float(pts[:, 1].max()),
            )
    except Exception:
        return None
    return None


def _itens_do_resultado(bruto: Any) -> list[Any]:
    """Normaliza os formatos antigo (tupla) e novo (objeto com .txts)."""
    if bruto is None:
        return []
    # API clássica: (resultado, tempos)
    if isinstance(bruto, tuple) and len(bruto) == 2 and isinstance(bruto[0], (list, tuple)):
        bruto = bruto[0]
    if hasattr(bruto, "txts"):
        textos = list(getattr(bruto, "txts") or [])
        scores = list(getattr(bruto, "scores") or [])
        caixas = list(getattr(bruto, "boxes") or [])
        itens = []
        for i, texto in enumerate(textos):
            score = scores[i] if i < len(scores) else 0.0
            caixa = caixas[i] if i < len(caixas) else None
            itens.append([caixa, texto, score])
        return itens
    if isinstance(bruto, (list, tuple)):
        return list(bruto)
    return []


def _normalizar_texto(texto: str) -> str:
    texto = unicodedata.normalize("NFKC", texto or "")
    return re.sub(r"\s+", " ", texto).strip()


class LeitorOCR:
    """Carrega o RapidOCR sob demanda e lê o quadro atual."""

    def __init__(self, engine: Any | None = None) -> None:
        self._engine = engine
        self._erro: str | None = None
        self._lock = threading.Lock()

    @property
    def disponivel(self) -> bool:
        return self._engine is not None or _modulo_ocr() is not None

    @property
    def pronto(self) -> bool:
        return self._engine is not None

    @property
    def erro(self) -> str | None:
        return self._erro

    def _carregar(self) -> Any:
        if self._engine is not None:
            return self._engine
        with self._lock:
            if self._engine is not None:
                return self._engine
            nome = _modulo_ocr()
            if nome is None:
                raise RuntimeError("RapidOCR não instalado")
            if nome == "rapidocr_onnxruntime":
                from rapidocr_onnxruntime import RapidOCR  # type: ignore
            else:
                from rapidocr import RapidOCR  # type: ignore
            self._engine = RapidOCR()
            return self._engine

    def aquecer(self) -> bool:
        """Carrega o modelo em segundo plano (idempotente)."""
        try:
            self._carregar()
            return True
        except Exception as exc:
            self._erro = f"{type(exc).__name__}: {exc}"
            return False

    def ler(
        self,
        frame: np.ndarray | None,
        *,
        conf_min: float = 0.5,
        max_linhas: int = 12,
    ) -> ResultadoOCR:
        """Lê o texto do quadro e devolve linhas ordenadas de cima para baixo."""
        if frame is None or getattr(frame, "size", 0) == 0:
            return ResultadoOCR((), self.disponivel, "sem imagem")
        if not self.disponivel:
            return ResultadoOCR((), False, "RapidOCR não instalado")
        try:
            engine = self._carregar()
            with self._lock:
                bruto = engine(frame)
        except Exception as exc:
            self._erro = f"{type(exc).__name__}: {exc}"
            return ResultadoOCR((), False, self._erro)

        candidatos: list[LinhaOCR] = []
        vistos: set[str] = set()
        for item in _itens_do_resultado(bruto):
            try:
                if isinstance(item, dict):
                    caixa = item.get("box") or item.get("boxes")
                    texto = item.get("text") or item.get("txt")
                    score = item.get("score", item.get("confidence", 0.0))
                else:
                    caixa, texto, score = item[0], item[1], item[2]
                texto = _normalizar_texto(str(texto))
                score = float(score)
            except (TypeError, ValueError, IndexError):
                continue
            if not texto or score < conf_min:
                continue
            chave = texto.casefold()
            if chave in vistos:
                continue
            vistos.add(chave)
            candidatos.append(LinhaOCR(texto, round(score, 3), _bbox_de_caixa(caixa)))

        def _ordenar(linha: LinhaOCR):
            if linha.caixa is None:
                return (0.0, 0.0)
            return (linha.caixa[1], linha.caixa[0])

        candidatos.sort(key=_ordenar)
        return ResultadoOCR(tuple(candidatos[:max_linhas]), True, None)


def texto_para_fala(resultado: ResultadoOCR) -> str:
    """Frase curta para o guia falar o texto lido (sem inventar o resto)."""
    if not resultado.linhas:
        return "Não encontrei texto legível na imagem."
    partes = [linha.texto for linha in resultado.linhas]
    return "Texto lido: " + "; ".join(partes) + "."
