"""Mapa 2.5D local: grid de ocupação estimada a partir de profundidade + detecções.

Não é SLAM. É um snapshot por frame: para cada célula do grid (x lateral,
z profundidade), registra o obstáculo de classe mais próximo/confiante. Serve
para visualização e para o agente responder "o que tem à minha frente/direita/esquerda".
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .alerts import proximidade_relativa_pt
from .obstacles import ObstacleObservation


@dataclass
class GridCell:
    row: int
    col: int
    class_name: str
    distance_m: float
    confidence: float
    track_id: int | None
    distance_is_metric: bool = False
    rel_proximity: float = 0.0


@dataclass
class LocalMap2D5:
    width_m: float = 6.0  # largura total coberta (metros)
    depth_m: float = 6.0  # profundidade máxima coberta
    cols: int = 12
    rows: int = 12
    cells: dict[tuple[int, int], GridCell] = field(default_factory=dict)

    def clear(self) -> None:
        self.cells.clear()

    def _cell_for(self, obs: ObstacleObservation) -> tuple[int, int]:
        # x lateral: centro do frame = 0, bordas = ±width/2
        lateral = (obs.center_x_norm - 0.5) * self.width_m
        col = int((lateral + self.width_m / 2) / self.width_m * self.cols)
        col = max(0, min(self.cols - 1, col))
        depth = max(0.05, min(obs.distance_m, self.depth_m))
        row = int(depth / self.depth_m * self.rows)
        row = max(0, min(self.rows - 1, row))
        return row, col

    def update(self, observations: list[tuple[ObstacleObservation, int | None]]) -> None:
        self.clear()
        for obs, track_id in observations:
            key = self._cell_for(obs)
            current = self.cells.get(key)
            # Mantém o mais próximo; em empate, o mais confiante
            if (
                current is None
                or obs.distance_m < current.distance_m
                or (obs.distance_m == current.distance_m and obs.confidence > current.confidence)
            ):
                self.cells[key] = GridCell(
                    row=key[0],
                    col=key[1],
                    class_name=obs.class_name,
                    distance_m=obs.distance_m,
                    confidence=obs.confidence,
                    track_id=track_id,
                    distance_is_metric=obs.distance_is_metric,
                    rel_proximity=obs.rel_proximity,
                )

    def nearest_in_zone(self, zone: str) -> GridCell | None:
        col_range = {
            "left": range(0, self.cols // 3),
            "center": range(self.cols // 3, 2 * self.cols // 3),
            "right": range(2 * self.cols // 3, self.cols),
        }[zone]
        best: GridCell | None = None
        for cell in self.cells.values():
            if cell.col in col_range and (best is None or cell.distance_m < best.distance_m):
                best = cell
        return best

    def summary_pt(self) -> str:
        if not self.cells:
            return "Nenhum obstáculo mapeado."
        parts = []
        for zone in ("left", "center", "right"):
            cell = self.nearest_in_zone(zone)
            if cell:
                label = {"left": "esquerda", "center": "frente", "right": "direita"}[zone]
                if cell.distance_is_metric:
                    parts.append(
                        f"{label}: {cell.class_name} a ~{cell.distance_m:.1f} m (aprox.)"
                    )
                else:
                    quali = proximidade_relativa_pt(cell.rel_proximity)
                    parts.append(f"{label}: {cell.class_name} {quali}")
        return "; ".join(parts) if parts else "Nenhum obstáculo mapeado."
