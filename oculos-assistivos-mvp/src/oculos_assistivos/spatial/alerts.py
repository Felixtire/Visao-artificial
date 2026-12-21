"""Regras de alerta espacial com supressão de repetição e cooldown.

Premissas de segurança (PDF §9): nunca afirmar segurança/travessia; alertar o
observado, com incerteza. Alertas são curtos e priorizados por severidade.
"""

from __future__ import annotations

from dataclasses import dataclass

from .events import SpatialEvent

# Distâncias em metros (quando calibrado) / proximidade relativa caso contrário.
CRITICAL_DISTANCE_M = 1.0
WARNING_DISTANCE_M = 2.5
CRITICAL_PROXIMITY = 0.75
WARNING_PROXIMITY = 0.45

_ZONE_PT = {"left": "à esquerda", "center": "à frente", "right": "à direita"}
_CLASS_PT = {
    # Classes COCO/YOLO mais comuns em ambientes internos e externos
    "person": "pessoa",
    "bicycle": "bicicleta",
    "car": "carro",
    "motorcycle": "moto",
    "airplane": "avião",
    "bus": "ônibus",
    "train": "trem",
    "truck": "caminhão",
    "boat": "barco",
    "traffic light": "semáforo",
    "fire hydrant": "hidrante",
    "stop sign": "placa de pare",
    "parking meter": "parquímetro",
    "bench": "banco",
    "bird": "pássaro",
    "cat": "gato",
    "dog": "cachorro",
    "horse": "cavalo",
    "sheep": "ovelha",
    "cow": "vaca",
    "elephant": "elefante",
    "bear": "urso",
    "zebra": "zebra",
    "giraffe": "girafa",
    "backpack": "mochila",
    "umbrella": "guarda-chuva",
    "handbag": "bolsa",
    "tie": "gravata",
    "suitcase": "mala",
    "skateboard": "skate",
    "bottle": "garrafa",
    "wine glass": "taça",
    "cup": "copo",
    "fork": "garfo",
    "knife": "faca",
    "spoon": "colher",
    "bowl": "tigela",
    "banana": "banana",
    "apple": "maçã",
    "sandwich": "sanduíche",
    "orange": "laranja",
    "broccoli": "brócolis",
    "carrot": "cenoura",
    "pizza": "pizza",
    "cake": "bolo",
    "chair": "cadeira",
    "couch": "sofá",
    "potted plant": "planta",
    "bed": "cama",
    "dining table": "mesa",
    "toilet": "vaso sanitário",
    "tv": "televisão",
    "laptop": "notebook",
    "mouse": "mouse",
    "remote": "controle remoto",
    "keyboard": "teclado",
    "cell phone": "celular",
    "microwave": "micro-ondas",
    "oven": "forno",
    "toaster": "torradeira",
    "sink": "pia",
    "refrigerator": "geladeira",
    "book": "livro",
    "clock": "relógio",
    "vase": "vaso",
    "scissors": "tesoura",
    "teddy bear": "ursinho de pelúcia",
    "hair drier": "secador de cabelo",
    "toothbrush": "escova de dentes",
    "door": "porta",
    # Vocabulário aberto do YOLOE (objetos relevantes para orientação)
    "wheelchair": "cadeira de rodas",
    "cane": "bengala",
    "stairs": "escada",
    "step": "degrau",
    "ramp": "rampa",
    "railing": "corrimão",
    "desk": "escrivaninha",
    "traffic cone": "cone de trânsito",
    "crosswalk": "faixa de pedestres",
    "box": "caixa",
    "trash can": "lixeira",
}


@dataclass
class AlertConfig:
    cooldown_s: float = 5.0  # suprime repetição do mesmo (track_id, severity)
    min_confidence: float = 0.35
    only_center_critical: bool = False  # se True, critical só na zona central


def class_pt(name: str) -> str:
    return _CLASS_PT.get(name.lower(), name)


def zone_pt(zone: str) -> str:
    return _ZONE_PT.get(zone, zone)


def proximidade_relativa_pt(rel_proximity: float) -> str:
    """Termo qualitativo honesto para proximidade sem escala métrica.

    Profundidade monocular relativa é normalizada por frame: os limiares
    indicam ordem aparente dentro da cena, não metros nem risco. Por isso os
    termos evitam "muito perto" e deixam claro que é uma aparência aproximada.
    """
    prox = float(rel_proximity)
    if prox >= 0.75:
        return "aparentemente mais perto"
    if prox >= 0.45:
        return "aparentemente perto"
    if prox >= 0.2:
        return "a uma distância intermediária"
    return "mais ao fundo"


def severity_for(distance_m: float, rel_proximity: float, distance_is_metric: bool) -> str | None:
    """Classifica severidade. Retorna None se fora de alcance de alerta."""
    if distance_is_metric:
        if distance_m <= CRITICAL_DISTANCE_M:
            return "critical"
        if distance_m <= WARNING_DISTANCE_M:
            return "warning"
        return None
    if rel_proximity >= CRITICAL_PROXIMITY:
        return "critical"
    if rel_proximity >= WARNING_PROXIMITY:
        return "warning"
    return None


def build_message(class_name: str, zone: str, severity: str, distance_m: float, is_metric: bool) -> str:
    obj = class_pt(class_name)
    onde = zone_pt(zone)
    if severity == "critical":
        prefix = "Atenção"
    else:
        prefix = "Aviso"
    if is_metric:
        return f"{prefix}: {obj} {onde}, cerca de {distance_m:.1f} metro(s)."
    return f"{prefix}: {obj} {onde}, aparentemente perto (estimativa aproximada)."


class AlertEngine:
    def __init__(self, config: AlertConfig | None = None) -> None:
        self.config = config or AlertConfig()
        self._last_spoken: dict[tuple[int | None, str], float] = {}

    def evaluate(self, event: SpatialEvent) -> str | None:
        """Retorna a mensagem a falar, ou None se suprimido/sem alerta."""
        if event.confidence < self.config.min_confidence:
            return None
        key = (event.track_id, event.severity)
        last = self._last_spoken.get(key)
        if last is not None and (event.timestamp - last) < self.config.cooldown_s:
            return None
        msg = build_message(
            event.class_name,
            event.zone,
            event.severity,
            event.distance_m,
            event.distance_is_metric,
        )
        self._last_spoken[key] = event.timestamp
        return msg
