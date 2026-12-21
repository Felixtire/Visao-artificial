"""Intrínsecos da câmera para retroprojeção 3D (Etapa 2).

Sem calibração por tabuleiro, assume webcam com campo de visão horizontal
típico (65°) e pixels quadrados (fy = fx). Se `data/calibracao_camera.json`
existir (gerado por `scripts/semana5/calibrar_camera.py`), ele tem precedência.

Modelo pinhole (OpenCV): coordenadas de câmera x para a direita, y para baixo
e z para frente, em metros aproximados quando a profundidade é métrica.

A escala métrica de modelos monoculares é uma estimativa: nunca tratar como
medição exata nem como garantia de segurança.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger("depth.intrinsics")

FOV_H_PADRAO_GRAUS = 65.0
CAMINHO_CALIBRACAO_PADRAO = (
    Path(__file__).resolve().parents[3] / "data" / "calibracao_camera.json"
)


@dataclass(frozen=True)
class CameraIntrinsics:
    """Parâmetros intrínsecos de uma câmera pinhole (resolução width×height)."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    dist_coeffs: tuple[float, ...] = ()
    fov_h_deg: float | None = None
    source: str = "fov_padrao"

    def __post_init__(self) -> None:
        if self.width < 1 or self.height < 1:
            raise ValueError("width/height devem ser >= 1")
        if not (self.fx > 0 and self.fy > 0):
            raise ValueError("fx/fy devem ser > 0")

    @classmethod
    def padrao(
        cls,
        width: int,
        height: int,
        fov_h_deg: float = FOV_H_PADRAO_GRAUS,
        source: str | None = None,
    ) -> CameraIntrinsics:
        """Constrói intrínsecos a partir do FOV horizontal (graus)."""
        w, h = int(width), int(height)
        if w < 1 or h < 1:
            raise ValueError("width/height devem ser >= 1")
        fov = float(fov_h_deg)
        if not (10.0 <= fov < 170.0):
            raise ValueError("fov_h_deg deve estar entre 10 e 170 graus")
        fx = (w / 2.0) / math.tan(math.radians(fov) / 2.0)
        return cls(
            fx=float(fx),
            fy=float(fx),
            cx=w / 2.0,
            cy=h / 2.0,
            width=w,
            height=h,
            fov_h_deg=fov,
            source=source or f"fov_{fov:g}",
        )

    @property
    def fov_h_efetivo_deg(self) -> float:
        """FOV horizontal efetivo (graus) derivado de fx e width."""
        return float(math.degrees(2.0 * math.atan((self.width / 2.0) / self.fx)))

    def escalar_para(self, width: int, height: int) -> CameraIntrinsics:
        """Reescala os intrínsecos para outra resolução mantendo o FOV."""
        w, h = int(width), int(height)
        if w == self.width and h == self.height:
            return self
        sx = w / float(self.width)
        sy = h / float(self.height)
        return CameraIntrinsics(
            fx=self.fx * sx,
            fy=self.fy * sy,
            cx=self.cx * sx,
            cy=self.cy * sy,
            width=w,
            height=h,
            dist_coeffs=self.dist_coeffs,
            fov_h_deg=self.fov_h_deg,
            source=self.source,
        )

    def backproject(
        self, u: np.ndarray | float, v: np.ndarray | float, z: np.ndarray | float
    ) -> np.ndarray:
        """Retroprojeta pixels (u, v) com profundidade z (m) para (x, y, z).

        x = (u - cx) * z / fx (direita)
        y = (v - cy) * z / fy (para baixo, convenção OpenCV)
        """
        u_arr = np.asarray(u, dtype=np.float32)
        v_arr = np.asarray(v, dtype=np.float32)
        z_arr = np.asarray(z, dtype=np.float32)
        x = (u_arr - self.cx) * z_arr / self.fx
        y = (v_arr - self.cy) * z_arr / self.fy
        return np.stack([x, y, z_arr], axis=-1).astype(np.float32)

    @classmethod
    def de_dict(cls, dados: dict, source: str = "json") -> CameraIntrinsics:
        """Lê intrínsecos de um dicionário (formato do script de calibração)."""
        if "camera_matrix" in dados:
            k = np.asarray(dados["camera_matrix"], dtype=np.float64)
            if k.shape != (3, 3):
                raise ValueError("camera_matrix deve ser 3x3")
            fx, fy = float(k[0, 0]), float(k[1, 1])
            cx, cy = float(k[0, 2]), float(k[1, 2])
        else:
            fx = float(dados["fx"])
            fy = float(dados["fy"])
            cx = float(dados["cx"])
            cy = float(dados["cy"])
        width = int(dados["width"])
        height = int(dados["height"])
        dist = tuple(float(x) for x in dados.get("dist_coeffs", []) or [])
        fov = dados.get("fov_h_deg")
        return cls(
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            width=width,
            height=height,
            dist_coeffs=dist,
            fov_h_deg=float(fov) if fov is not None else None,
            source=source,
        )

    @classmethod
    def de_arquivo(cls, caminho: str | Path) -> CameraIntrinsics:
        """Carrega `data/calibracao_camera.json` (formato do OpenCV/script)."""
        p = Path(caminho)
        with open(p, "r", encoding="utf-8") as f:
            dados = json.load(f)
        return cls.de_dict(dados, source=f"calibracao:{p.name}")

    @classmethod
    def de_arquivo_ou_padrao(
        cls,
        width: int,
        height: int,
        fov_h_deg: float = FOV_H_PADRAO_GRAUS,
        caminho: str | Path | None = None,
    ) -> CameraIntrinsics:
        """Usa calibração por tabuleiro se existir; senão FOV padrão."""
        p = Path(caminho) if caminho is not None else CAMINHO_CALIBRACAO_PADRAO
        if p.is_file():
            try:
                calib = cls.de_arquivo(p).escalar_para(width, height)
                logger.info(
                    "Intrínsecos carregados de %s (FOV %.1f°, fx=%.1f)",
                    p.name,
                    calib.fov_h_efetivo_deg,
                    calib.fx,
                )
                return calib
            except Exception as exc:  # arquivo inválido não deve derrubar o loop
                logger.warning(
                    "Falha ao ler calibração %s (%s); usando FOV padrão %.1f°.",
                    p,
                    exc,
                    fov_h_deg,
                )
        return cls.padrao(width, height, fov_h_deg)
