"""Fonte de profundidade MiDaS (torch.hub) — baseline e fallback local.

O MiDaS prevê profundidade *inversa* relativa (maior = mais perto). O wrapper
inverte para a convenção canônica do pacote `depth` (maior = mais longe) e
normaliza para 0..1. Não tem escala métrica (`metrico=False`).
"""

from __future__ import annotations

import logging
import time

import numpy as np

from .base import DepthFrame, montar_depth_frame, resolver_device

logger = logging.getLogger("depth.midas")

# Modelos MiDaS com transform DPT (maior custo); o restante usa small_transform.
_MIDAS_DPT = {"dpt_large", "dpt_hybrid", "dpt_hybrid_midas", "dpt_large_384"}


class MiDaSSource:
    """Envolve o MiDaS (torch.hub) como `DepthSource` não métrico."""

    metrico = False

    def __init__(
        self,
        model_name: str = "MiDaS_small",
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.nome = model_name.strip().lower()
        self._device_pref = device
        self._model = None
        self._transform = None
        self._device: str | None = None

    @property
    def carregado(self) -> bool:
        return self._model is not None

    def carregar(self) -> None:
        if self._model is not None:
            return
        import torch

        self._device = resolver_device(self._device_pref)
        t0 = time.perf_counter()
        self._model = torch.hub.load(
            "intel-isl/MiDaS", self.model_name, trust_repo=True
        )
        self._model.to(self._device)
        self._model.eval()
        transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
        self._transform = (
            transforms.dpt_transform
            if self.model_name in _MIDAS_DPT
            else transforms.small_transform
        )
        logger.info(
            "MiDaS %s carregado em %s em %.2fs",
            self.model_name,
            self._device,
            time.perf_counter() - t0,
        )

    def aquecer(self) -> None:
        self.carregar()
        dummy = np.zeros((480, 640, 3), dtype=np.uint8)
        self.ler(dummy, timestamp=0.0)

    def ler(self, frame_bgr: np.ndarray, timestamp: float = 0.0) -> DepthFrame:
        if self._model is None:
            self.carregar()
        import torch

        t0 = time.perf_counter()
        entrada = self._transform(frame_bgr).to(self._device)
        with torch.no_grad():
            prediction = self._model(entrada)
        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=frame_bgr.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze()
        raw = prediction.detach().cpu().numpy().astype(np.float32)
        # MiDaS: maior = mais perto (disparidade). Inverte para maior = mais longe.
        distancia = float(np.max(raw)) - raw
        infer_ms = (time.perf_counter() - t0) * 1000.0
        return montar_depth_frame(
            distancia,
            is_metric=False,
            source=self.nome,
            timestamp=timestamp,
            infer_ms=infer_ms,
        )
