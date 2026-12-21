"""Gate de qualidade de imagem.

Motivação: o VLM local às vezes inventa cores/roupas quando o quadro está
desfocado, escuro ou estourado. Antes de pedir uma descrição visual, medimos
nitidez (variância do Laplaciano), brilho e contraste; se a imagem não serve,
o guia recebe uma instrução explícita para não afirmar detalhes finos.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class QualidadeImagem:
    ok: bool
    nitidez: float
    brilho: float
    contraste: float
    motivo: str | None = None
    mensagem_pt: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _reduzir_para_medicao(frame: np.ndarray, largura_max: int = 640) -> np.ndarray:
    """Reduz o quadro para estabilizar a métrica entre resoluções diferentes."""
    altura, largura = frame.shape[:2]
    if largura <= largura_max:
        return frame
    escala = largura_max / float(largura)
    novo = (largura_max, max(1, int(round(altura * escala))))
    return cv2.resize(frame, novo, interpolation=cv2.INTER_AREA)


def avaliar_qualidade(
    frame: np.ndarray | None,
    *,
    nitidez_min: float = 45.0,
    brilho_min: float = 35.0,
    brilho_max: float = 225.0,
    contraste_min: float = 10.0,
) -> QualidadeImagem:
    """Mede a qualidade do quadro e devolve motivo/mensagem em pt-BR.

    Os limites são heurísticos e conservadores. A função nunca afirma que a
    cena está boa para navegação; ela só diz se a imagem serve para descrever
    detalhes visuais.
    """
    if frame is None or getattr(frame, "size", 0) == 0:
        return QualidadeImagem(
            ok=False,
            nitidez=0.0,
            brilho=0.0,
            contraste=0.0,
            motivo="sem_imagem",
            mensagem_pt="Não há imagem da câmera para avaliar.",
        )

    img = _reduzir_para_medicao(frame)
    if img.ndim == 3:
        cinza = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        cinza = img

    nitidez = float(cv2.Laplacian(cinza, cv2.CV_64F).var())
    brilho = float(cinza.mean())
    contraste = float(cinza.std())

    motivo: str | None = None
    mensagem: str | None = None
    if brilho < brilho_min:
        motivo = "escuro"
        mensagem = (
            "O ambiente está escuro; aproxime-se de uma fonte de luz ou acenda "
            "uma luz e tente de novo."
        )
    elif brilho > brilho_max:
        motivo = "claro_demais"
        mensagem = (
            "A imagem está clara demais; evite apontar a câmera para uma luz "
            "forte e tente de novo."
        )
    elif nitidez < nitidez_min:
        motivo = "desfocado"
        mensagem = (
            "A imagem está desfocada; segure a câmera firme ou limpe a lente "
            "por um instante."
        )
    elif contraste < contraste_min:
        motivo = "baixo_contraste"
        mensagem = (
            "A imagem tem pouco contraste; aponte a câmera para o ambiente à "
            "frente e tente de novo."
        )

    return QualidadeImagem(
        ok=motivo is None,
        nitidez=round(nitidez, 2),
        brilho=round(brilho, 2),
        contraste=round(contraste, 2),
        motivo=motivo,
        mensagem_pt=mensagem,
    )


def descrever_qualidade_pt(qualidade: QualidadeImagem) -> str:
    """Linha curta para o contexto do LLM, sem prometer nitidez que não existe."""
    if qualidade.ok:
        return "Qualidade da imagem: nítida e com iluminação suficiente."
    return (
        f"Qualidade da imagem: {qualidade.mensagem_pt} "
        "Não descreva detalhes finos (cores, roupas, textos) como se estivessem nítidos."
    )
