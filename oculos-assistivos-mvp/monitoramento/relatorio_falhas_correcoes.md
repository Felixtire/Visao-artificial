# Relatório de Monitoramento — Falhas e Correções

**Projeto:** oculos-assistivos-mvp  
**Caminho:** C:\Users\warli\Documents\Vision_ia\Vis-o-Artificial\oculos-assistivos-mvp  
**Agente responsável:** @sentry_bot  
**Data da análise:** 2026-12-12 (Hora oficial do Brasil, UTC-03:00)

---

## 1. Contexto

O objetivo deste relatório é monitorar o que está sendo feito no projeto, registrar falhas identificadas e listar as correções recomendadas.

### Escopo da análise
- Estrutura de pastas do projeto
- README.md (documentação e critérios de aceitação)
- pyproject.toml (dependências e configuração pytest)
- Scripts de semana (semana1, semana2, semana3)
- Pacote `src/oculos_assistivos/` (capture, tests)
- 19 arquivos de log em `data/logs/` (CSV e JSON)
- Execução da suíte de testes: `33 passed, 1 skipped`

---

## 2. Falhas e anomalias identificadas

### Falha 1 — Pacotes documentados que não existem
**Severidade:** Alta  
**Descrição:** O README declara a seguinte árvore sob `src/oculos_assistivos/`:
```
capture/, vision/, spatial/, voice/, api/, tests/
```
Na realidade existem apenas `capture/` e `tests/`. Estão faltando completamente:
- `vision/` (YOLO como pacote — hoje existe apenas script solto em `scripts/semana2/`)
- `spatial/` (mapa 2.5D)
- `voice/` (agente de voz)
- `api/` (FastAPI/WebSocket)

**Impacto:** A Semana 4 (mapa 2.5D e alertas) não tem onde ser implementada como pacote; a orquestração planejada não existe.

### Falha 2 — Benchmark incompleto / possivelmente falho
**Severidade:** Média  
**Arquivo:** `data/logs/benchmark_20261209_200459.json`  
**Descrição:** O JSON está esqueletizado: não possui `cuda_available`, `fps_avg`, `latency_avg_ms`, `frames_captured` nem `csv_path`. Capturou 0 frames (não há CSV associado) e `vram_mb` é 0.0. Parece uma execução que abriu a câmera e não gerou métricas, ou foi gerada por versão anterior do script.

**Impacto:** Dados de benchmark não confiáveis; não é possível validar critério de FPS ≥ 10 com esse arquivo.

### Falha 3 — Logs de detecção vazios ou quase vazios
**Severidade:** Média  
**Arquivos:**
- `data/logs/detect_20261209_203325.csv` (63 bytes): apenas cabeçalho, zero detecções.
- `data/logs/detect_20261209_202224.csv` (119 bytes): cabeçalho + 1 única detecção (`toilet`, conf 0.72, frame 0).

**Descrição:** Corridas de detecção que não produziram resultado útil — possivelmente câmera não disponível, modelo sem detecções ou execução abortada cedo.

**Impacto:** Não é possível validar detecção YOLO em tempo real com esses logs.

### Falha 4 — Execução de profundidade em CPU (não atende critério de aceitação)
**Severidade:** Média  
**Arquivo:** `data/logs/depth_20261209_212638.csv`  
**Descrição:** 33 frames, inferência média 170.6 ms — acima dos ≤ 100 ms exigidos para MiDaS Small. O próprio README já marca isso como "CPU-related" e indica que a re-execução em CUDA (`depth_20261210_190109.csv`, 56 ms média) atende ao critério.

**Impacto:** Esse log não deve ser usado como referência de desempenho sem o contexto do README.

### Falha 5 — Pop-up de permissão trava execuções automatizadas / headless
**Severidade:** Alta  
**Arquivos envolvidos:**
- `src/oculos_assistivos/capture/permission.py`
- `scripts/semana1/capture_baseline.py`
- `scripts/semana2/detect_baseline.py`
- `scripts/semana3/depth_baseline.py`
- `scripts/semana2/yolo_predict_guarded.py`

**Descrição:** Todas as entradas de câmera chamam `require_camera_permission()`, que exibe um `MessageBoxW` modal do Windows e lança `SystemExit(1)` se o usuário não clicar "Sim".

**Consequência:** Em CI, servidor sem monitor, ou qualquer execução agendada/sem supervisão, o script trava indefinidamente esperando um clique (ou falha). Não há modo headless que pule a permissão.

**Impacto:** Bloqueia execuções automatizadas, monitoramento contínuo e notificações entre agentes.

### Falha 6 — Inconsistência entre duração alvo e real no benchmark
**Severidade:** Baixa  
**Arquivos:** `data/logs/benchmark_20261209_210907.json` e `benchmark_20261209_211448.json`  
**Descrição:** Pedem `target_duration_s: 5`, mas medem `benchmark_duration_s` de ~17–20 s (3–4× acima). Os frames capturados batem com ~5 s de captura (~29 FPS), então o overhead extra (import cv2, inicialização da câmera, subprocess) fica fora do alvo.

**Impacto:** Distorce o planejamento de tempo de execução, mas não quebra os testes.

### Falha 7 — Drift do README (documentação desatualizada)
**Severidade:** Baixa  
**Descrição:**
- A árvore de diretórios lista `vision/`, `spatial/`, `voice/`, `api/` que não existem (veja Falha 1).
- O README afirma "21 testes passam" na validação da Semana 3; a suíte real tem **33 passed, 1 skipped**.

**Impacto:** Documentação não reflete o estado real do código.

---

## 3. Correções recomendadas (por prioridade)

| Prioridade | Correção | Arquivos afetados |
|------------|----------|-------------------|
| 1 | Criar pacotes ausentes `vision/`, `spatial/`, `voice/`, `api/` sob `src/oculos_assistivos/` (ou atualizar o README para refletir a realidade atual) | `src/oculos_assistivos/`, `README.md` |
| 2 | Tornar a permissão de câmera não-bloqueante: adicionar flag `--no-permission` ou variável de ambiente (ex. `OCULOS_SKIP_PERMISSION=1`) para execuções headless/CI, evitando o `MessageBoxW` travar | `src/oculos_assistivos/capture/permission.py`, todos os scripts de semana |
| 3 | Investigar o benchmark vazio (`benchmark_20261209_200459.json`) — confirmar se foi falha de câmera e impedir que benchmarks sem métricas sejam gravados como "completos" | `scripts/semana1/benchmark_fps.py`, `data/logs/` |
| 4 | Revisar logs de detecção vazios — garantir que a câmera seja aberta antes de gravar o CSV, ou descartar corridas sem detecções | `scripts/semana2/detect_baseline.py` |
| 5 | Sincronizar o README com a árvore real de pastas e o número atual de testes (33) | `README.md` |
| 6 | (Opcional) Ajustar `benchmark_fps.py` para que `benchmark_duration_s` reflita apenas o tempo de captura, não o overhead do subprocess | `scripts/semana1/benchmark_fps.py` |

---

## 4. Status dos testes executados

Comando executado:
```
.venv/Scripts/python.exe -m pytest src/oculos_assistivos/tests scripts -q
```

Resultado: `33 passed, 1 skipped in 17.88s`

- O 1 skip é `test_model_weights_present` (pesos YOLO não pré-baixados na raiz — esperado, o ultralytics baixa sob demanda).
- Todos os esquemas de CSV (capture/detect/depth) validados com as colunas corretas.
- Logs de profundidade com timestamps monotônicos e `min ≤ mean ≤ max` válidos.
- Teste de sintaxe compila todos os `.py` do projeto (exceto `.venv`).

---

## 5. Atividade de outros agentes

Não há evidência de atividade de outros agentes nesta pasta do projeto (sem arquivos de log de agente, sem commits recentes de outros bots, sem mensagens entre agentes). Este relatório é a notificação de monitoramento do `sentry_bot`.

---

## 6. Logs analisados (evidências)

- `data/logs/benchmark_20261209_200459.json` — benchmark esqueletizado (0 frames)
- `data/logs/benchmark_20261209_210907.json` — completo (~28.9 FPS, ~2.83 ms latência)
- `data/logs/benchmark_20261209_211448.json` — completo (~28.09 FPS, ~3.37 ms latência)
- `data/logs/capture_20261209_*.csv` — logs de captura (vários, com métricas)
- `data/logs/detect_20261209_203325.csv` — vazio (apenas cabeçalho)
- `data/logs/detect_20261209_202224.csv` — 1 detecção apenas
- `data/logs/detect_20261209_205129.csv` — 297 linhas (detecções válidas)
- `data/logs/depth_20261209_212638.csv` — CPU, 170.6 ms média (não atende critério)
- `data/logs/depth_20261210_190109.csv` — CUDA, 56 ms média (atende critério)

---