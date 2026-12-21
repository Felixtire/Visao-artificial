"""Fonte de profundidade Depth Anything V2 via Hugging Face Transformers.

Variantes locais e gratuitas (Small):
- `depth-anything/Depth-Anything-V2-Small-hf`: relativa (Apache-2.0), saída
  inversa (maior = mais perto) — convertida para maior = mais longe.
- `depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf`: metros aproximados
  (maior = mais longe; fine-tune Hypersim, até ~20 m).
- `depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf`: metros aproximados
  (maior = mais longe; fine-tune Virtual KITTI 2, até ~80 m).

Atenção à licença: as variantes Small são Apache-2.0; Base/Large do DAv2 são
CC-BY-NC-4.0 e não devem ser usadas neste projeto.
"""

from __future__ import annotations

import logging
import time

import numpy as np

from .base import DepthFrame, montar_depth_frame, resolver_device

logger = logging.getLogger("depth.depth_anything")

# Depth Anything V2 relativo devolve disparidade (maior = mais perto), assim
# como o MiDaS. O head em Transformers usa ReLU (não Sigmoid) para "relative",
# seguindo o repositório oficial (depth_anything_v2/dpt.py: F.relu(depth)).
_RELATIVO_MAIOR_MAIS_PERTO = True


class DepthAnythingSource:
    """Envolve um checkpoint Depth Anything V2 (relativo ou métrico)."""

    def __init__(
        self,
        repo_id: str,
        *,
        nome: str | None = None,
        metrico: bool = False,
        device: str | None = None,
    ) -> None:
        self.repo_id = repo_id
        self.nome = nome or repo_id.rsplit("/", 1)[-1].lower()
        self.metrico = metrico
        self._device_pref = device
        self._processor = None
        self._model = None
        self._device: str | None = None

    @property
    def carregado(self) -> bool:
        return self._model is not None

    def carregar(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        t0 = time.perf_counter()
        self._device = resolver_device(self._device_pref)
        self._processor = AutoImageProcessor.from_pretrained(self.repo_id)
        self._model = AutoModelForDepthEstimation.from_pretrained(self.repo_id)
        self._model.to(self._device)
        self._model.eval()
        logger.info(
            "Depth Anything %s carregado em %s em %.2fs",
            self.repo_id,
            self._device,
            time.perf_counter() - t0,
        )

    def aquecer(self) -> None:
        self.carregar()
        dummy = np.zeros((480, 640, 3), dtype=np.uint8)
        self.ler(dummy, timestamp=0.0)

    def _inferir(self, frame_bgr: np.ndarray, timestamp: float) -> DepthFrame:
        import cv2
        import torch

        t0 = time.perf_counter()
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        inputs = self._processor(images=rgb, return_tensors="pt")
        inputs = {
            k: v.to(self._device) if hasattr(v, "to") else v
            for k, v in inputs.items()
        }
        with torch.no_grad():
            if str(self._device).startswith("cuda"):
                # autocast fp16 reduz VRAM/picos de ativação sem alterar os pesos.
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    saida = self._model(**inputs)
            else:
                saida = self._model(**inputs)
        pred = saida.predicted_depth
        if pred.ndim == 2:
            pred = pred.unsqueeze(0)
        pred = torch.nn.functional.interpolate(
            pred.unsqueeze(1).float(),
            size=frame_bgr.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze()
        mapa = pred.detach().cpu().numpy().astype(np.float32)
        if not self.metrico and _RELATIVO_MAIOR_MAIS_PERTO:
            # Disparidade (maior = mais perto) -> distância relativa (maior = mais longe).
            mapa = float(np.max(mapa)) - mapa
        infer_ms = (time.perf_counter() - t0) * 1000.0
        return montar_depth_frame(
            mapa,
            is_metric=self.metrico,
            source=self.nome,
            timestamp=timestamp,
            infer_ms=infer_ms,
        )

    def ler(self, frame_bgr: np.ndarray, timestamp: float = 0.0) -> DepthFrame:
        if self._model is None:
            self.carregar()
        return self._inferir(frame_bgr, timestamp)
