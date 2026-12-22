# Óculos Assistivos com Percepção Espacial 3D — MVP

Projeto de TCC • Engenharia de Software

## Ideia

Protótipo vestível experimental que captura vídeo em primeira pessoa, entende o espaço ao redor (detecção de objetos + profundidade) e devolve orientações faladas em português brasileiro, ajudando pessoa com baixa visão a se locomover com mais autonomia em ambientes controlados.

## Objetivo do MVP

- Capturar vídeo da câmera e medir FPS/latência (linha de base)
- Detectar objetos em tempo real com YOLO
- Estimar profundidade com MiDaS e montar mapa 2.5D do ambiente
- Gerar alertas de proximidade por zona (esquerda / centro / direita)
- Oferecer guia de voz em tempo real (Nemotron Voice Agent + VLM local + ASR local com faster-whisper)
- Tudo com pop-up de permissão de câmera e visualização ao vivo obrigatória

Não entra no MVP: navegação autônoma em vias públicas, substituição de bengala/cão-guia, reconstrução 3D fotorealista, execução embarcada nos óculos.

## Desenvolvimento

O projeto é desenvolvido com apoio de duas ferramentas de IA em pair-programming:

- **Opencode:** geração de código, scripts e ajustes de implementação (câmera, detecção, profundidade, pipeline espacial).
- **Hermes:** orquestração de tarefas, revisão de código, planejamento e execução dos passos de desenvolvimento.

O humano define o rumo, as ferramentas escrevem e revisam o código, e o humano valida cada entrega com testes e execução real.

## Tecnologias e libs principais

- Python 3.11+
- OpenCV (`opencv-python==4.10.0.84`) — câmera e exibição ao vivo
- NumPy — processamento de arrays
- PyTorch + Ultralytics YOLO — detecção de objetos
- MiDaS (via `torch.hub`) — estimativa de profundidade monocular
- faster-whisper — transcrição de áudio local (pt-BR)
- FastAPI + uvicorn + websockets — back-end do guia de voz
- pyttsx3 / PowerShell `System.Speech` — síntese de voz (TTS)
- pytest — testes automatizados
- pandas, matplotlib — métricas e logs

Execução rápida:

```bash
python -m venv .venv
source .venv/Scripts/activate   # Git Bash no Windows
pip install -e .
python scripts/semana2/yolo_predict_guarded.py
```

## Estrutura resumida

```
oculos-assistivos-mvp/
├── src/oculos_assistivos/  # núcleo: capture, spatial (obstáculos, tracker, alertas, mapa 2.5D, pipeline)
├── scripts/                # semana1..semana5 (captura, YOLO, MiDaS, mapa 2.5D, guia de voz)
├── data/logs/              # CSVs/JSONs de métricas e alertas
├── monitoramento/          # relatórios de falhas e análise de profundidade 3D
└── pyproject.toml
```

---

*Demonstrações apenas em ambiente controlado, com participante vidente ou acompanhado por profissional de orientação e mobilidade. Nunca usar o protótipo como único meio de locomoção.*
