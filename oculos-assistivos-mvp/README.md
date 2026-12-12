# Óculos Assistivos com Percepção Espacial 3D — MVP

Projeto de TCC • Engenharia de Software

## Visão geral

Protótipo vestível experimental que captura vídeo em primeira pessoa, constrói uma representação espacial simplificada do ambiente, reconhece obstáculos e fornece orientações faladas em português brasileiro.

**Não é objetivo do MVP:** navegação autônoma confiável em vias públicas, substituição de bengala/cão-guia, reconstrução 3D fotorealista, execução embarcada nos óculos desde o primeiro protótipo.

## Estrutura

```
oculos-assistivos-mvp/
├── pyproject.toml
├── README.md
├── src/
│   └── oculos_assistivos/
│       ├── __init__.py
│       ├── capture/        # câmera, FPS, latência (semana 1)
│       ├── vision/         # detecção YOLO (semana 2+)
│       ├── spatial/        # profundidade, mapa 2.5D (semana 3+)
│       ├── voice/          # agente de voz (semana 6+)
│       ├── api/            # FastAPI/WebSocket (orquestração)
│       └── tests/          # testes por camada
├── scripts/
│   ├── semana1/
│   │   ├── capture_baseline.py
│   │   └── benchmark_fps.py
│   └── semana2/
│       └── detect_baseline.py   # detecção YOLO em tempo real
├── data/
│   └── logs/               # CSVs/JSONs de métricas
└── docs/
```

## Semana 1 — Ambiente e linha de base de câmera

### Pré-requisitos

- Python 3.11+
- CUDA Toolkit (opcional, para aceleração GPU no RTX 4050)
- Webcam ou câmera USB acessível pelo sistema

### Instalação

```bash
# 1. Criar e ativar ambiente virtual
python -m venv .venv
# Windows (Git Bash):
source .venv/Scripts/activate
# ou .venv\Scripts\activate.bat no cmd/PowerShell

# 2. Atualizar pip
pip install --upgrade pip

# 3. Instalar dependências
pip install -e .

# 4. Verificar instalação
python -c "import cv2; print('OpenCV', cv2.__version__)"
python -c "import torch; print('PyTorch', torch.__version__, 'CUDA:', torch.cuda.is_available())"
```

### Executar captura e detecção ao vivo (padrão do projeto)

> **Regra obrigatória:** sempre que usar a câmera ou `yolo predict`, um pop-up de permissão é exibido para liberar a execução, e a visualização ao vivo (`show=True` / janela OpenCV) deve ser aberta para acompanhar o que está sendo capturado.

```bash
# Comando padrão do projeto (com pop-up de permissão + detecção YOLO ao vivo)
python scripts/semana2/yolo_predict_guarded.py
# (executa: yolo predict model=yolo11n.pt source=0 show=True device=cpu)

# Captura de linha de base por 60 segundos na câmera índice 0 (com janela)
python scripts/semana1/capture_baseline.py --camera 0 --fps 15 --duration 60

# Captura infinita (aperte 'q' para sair)
python scripts/semana1/capture_baseline.py --camera 0 --fps 15
```

### Executar benchmark

```bash
python scripts/semana1/benchmark_fps.py --camera 0 --duration 120
```

Os logs são salvos em `data/logs/` (CSV por execução, JSON para o resumo do benchmark).

## Critérios de aceitação Semana 1

- [ ] Ambiente virtual ativado, dependências instaladas
- [ ] `import cv2` e `import torch` funcionam sem erro
- [ ] Câmera aberta com sucesso (índice 0 ou alternativo)
- [ ] FPS sustentado ≥ 10 (ou justificado se inferior)
- [ ] Latência captura→exibição < 200 ms em boa iluminação
- [ ] Log CSV gerado com todas as colunas especificada
- [ ] Benchmark JSON gerado com resumo de métricas
- [ ] `pytest` coleta testes (mesmo que vazios inicialmente)

## O que NÃO entra na Semana 1

YOLO, modelo de profundidade, FastAPI/WebSocket, áudio/voz, mapas espaciais.

## Segurança e ética

Demonstrações apenas em ambiente controlado, com participante vidente ou acompanhado por profissional de orientação e mobilidade. Nunca usar o protótipo como único meio de locomoção.

## Semana 2 — Detecção YOLO em tempo real

### Script

`scripts/semana2/detect_baseline.py` — detecta objetos com Ultralytics YOLO sobre o stream da câmera, desenha caixas delimitadoras, registra detecções em CSV e mede FPS/inferência.

### Execução

```bash
# Detecção por 60s, modelo YOLOv8 Nano, confiança 0.25
python scripts/semana2/detect_baseline.py --camera 0 --model yolov8n.pt --conf 0.25 --duration 60

# Sem janela de exibição (headless)
python scripts/semana2/detect_baseline.py --camera 0 --no-display --duration 60

# Modelo maior (mais preciso, mais lento)
python scripts/semana2/detect_baseline.py --camera 0 --model yolov8s.pt --duration 60
```

### Log de detecções

Salvo em `data/logs/detect_YYYYMMDD_HHMMSS.csv` com colunas:
`frame_id, timestamp, class_id, class_name, confidence, x1, y1, x2, y2`

### Resultados esperados (RTX 4050 + CUDA, após warmup)

- YOLOv8n: ~30–50 ms/inferência (~20–30 FPS puro), ~7–10 FPS com overlay e captura
- YOLOv8s: ~60–100 ms/inferência

### Critérios de aceitação Semana 2

- [ ] `import ultralytics` e `from ultralytics import YOLO` funcionam
- [ ] Modelo YOLOv8n carrega e infere na câmera
- [ ] Log CSV de detecções gerado com todas as colunas
- [ ] FPS de processamento ≥ 7 (com overlay) ou ≥ 15 (inferência pura, sem overlay)
- [ ] Detecções visíveis com classes e confiança

## Semana 3 — Profundidade monocular

### Script

`scripts/semana3/depth_baseline.py` — estimativa de profundidade com MiDaS sobre o stream da câmera. Gera mapa de profundidade por frame, normaliza para visualização (colormap Inferno) e mede tempo de inferência. Salva log em CSV.

### Execução

```bash
# Profundidade por 60s, modelo MiDaS Small (leve, RTX 4050)
python scripts/semana3/depth_baseline.py --camera 0 --model MiDaS_small --duration 60

# Sem janela de exibição (headless)
python scripts/semana3/depth_baseline.py --camera 0 --no-display --duration 60

# Modelo maior (DPT híbrido, mais preciso, mais lento)
python scripts/semana3/depth_baseline.py --camera 0 --model dpt_hybrid --duration 60
```

### Log de profundidade

Salvo em `data/logs/depth_YYYYMMDD_HHMMSS.csv` com colunas:
`frame_id, timestamp, inferencia_ms, depth_min, depth_max, depth_mean`

### Resultados esperados (RTX 4050 + CUDA, após warmup)

- MiDaS v21 Small: ~30–60 ms/inferência (~15–25 FPS com overlay)
- DPT Hybrid: ~80–150 ms/inferência (~6–10 FPS com overlay)

### Critérios de aceitação Semana 3

- [x] `import torch` e `torch.hub.load("intel-isl/MiDaS", ...)` funcionam
- [x] Modelo MiDaS carrega e infere na câmera
- [x] Log CSV de profundidade gerado com todas as colunas
- [x] Mapa de profundidade visualizado (frame original + mapa colorido lado a lado)
- [x] Inferência média ≤ 100 ms (modelo small)

### Validação (2026-12-10)

- Execução ao vivo: `python scripts/semana3/depth_baseline.py --camera 0 --model MiDaS_small --duration 60`
  - Gerou `data/logs/depth_20261210_190109.csv`: 878 frames em 60.7s, inferência média 56.0 ms (min 24.9, max 382.6), timestamps monotonicamente crescentes.
- `pytest`: 21 testes passam (incluindo 2 novos testes de log de profundidade: colunas e valores válidos).
- Validação offline (entrada sintética, sem câmera): média 58.8 ms — confirma que o ≤100 ms não é artefato da câmera.

> Nota: uma execução anterior (`depth_20261209_212638.csv`) mediu 170.6 ms média (33 frames, CPU-related). A re-execução em CUDA desta sessão atende ao critério.
## Semana 4 — Mapa 2.5D e alertas (próxima)

Conversão do mapa de profundidade em nuvem de pontos 2.5D simples, detecção de obstáculos próximos e geração de alertas espaciais.