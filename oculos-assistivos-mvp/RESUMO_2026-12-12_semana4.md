# Resumo — Desenvolvimento de 2026-12-12 (Semana 4)

**Projeto:** Óculos Assistivos com Percepção Espacial 3D (TCC) — `oculos-assistivos-mvp/`
**Executor:** sessão de desenvolvimento contínuo (sem intervenção do usuário)
**Referência:** `Plano_MVP_Oculos_Inteligentes_IA_Agentes.pdf` e `monitoramento/relatorio_falhas_correcoes.md`

---

## 1. Estado ao iniciar

- Semanas 1–3 entregues: captura de câmera, YOLO (`detect_baseline.py`), MiDaS (`depth_baseline.py`), `yolo_midas_juntos.py` (YOLO+MiDaS no mesmo frame).
- Logs de 12/12 mostram detecções reais (ex. `detect_20261212_132528.csv`, 101 KB) e profundidade CUDA (`depth_20261212_124758.csv`).
- Suíte real: **36 passed, 1 skipped** (README dizia 21 — drift já apontado pelo monitoramento).
- Semana 4 (Mapa 2.5D + alertas) estava como "próxima" no README e não existia no código.

## 2. O que foi implementado

### 2.1 Novo pacote `src/oculos_assistivos/spatial/`
| Arquivo | Responsabilidade |
|---|---|
| `events.py` | `SpatialEvent` — contrato de evento (type, zone, distance_m, severity, track_id), alinhado ao "Contrato de evento recomendado" do PDF §13 |
| `obstacles.py` | `Detection`, `bbox_center_depth` (mediana do miolo da box), `DepthCalibrator` (relativa → opcionalmente métrica via `k = d·raw`), `build_obstacle`, zonas left/center/right |
| `tracker.py` | `ObstacleTracker` — IoU guloso, IDs estáveis, expiração por `max_misses`, flag `approaching` (3 leituras decrescentes) |
| `alerts.py` | Severidade `warning`/`critical`, cooldown por `(track_id, severity)`, mensagens pt-BR, supressão por confiança mínima |
| `map2d5.py` | `LocalMap2D5` — grade 12×12 de ocupação (6 m × 6 m), `nearest_in_zone()`, resumo textual |
| `pipeline.py` | `SpatialPipeline.process_frame()` — orquestra tudo; usado por live **e** sintético |

### 2.2 Novo script `scripts/semana4/mapa_25d.py`
- Modo ao vivo: câmera + YOLO + MiDaS, overlay lado a lado, exige pop-up (`require_camera_permission`), TTS opcional (`--no-speech` desliga).
- Modo `--synthetic`: cena offline (pessoa aproximando-se) — **não abre câmera nem pop-up**, usado para validar o pipeline sem hardware.
- Logs: `data/logs/alertas_*.csv` e `data/logs/eventos_*.csv`.
- `--calibrate-distance/--calibrate-raw` para escala métrica (sem isso, MiDaS é relativo e `distance_is_metric=0` no CSV).

### 2.3 Correções herdadas do relatório de falhas
| Falha | Ação |
|---|---|
| Falha 1 (pacotes ausentes) | `spatial/` criado. `vision/`, `voice/`, `api/` seguem ausentes (documentado no README) |
| Falha 2 (benchmark vazio gravado como válido) | `benchmark_fps.py` agora emite `status="incomplete"` e erro explícito quando nenhum CSV/0 frames é gerado |
| Falha 7 (drift README) | Árvore, contagem de testes e seção Semana 4 reescritas |
| Falha 5 (permissão trava CI) | **Não alterado por decisão**: regra do projeto (`GEMINI.md`) exige pop-up; modo sintético cobre validação sem câmera |

## 3. Verificação

```
pytest → 60 passed, 1 skipped (12 testes novos em test_spatial.py + 4 de log schema)
syntetico: warning @ ~2.4 m (frame 8) → critical @ ~1.0 m (frame 36); cooldown OK
```

`distance_m` sem calibração é ordem de grandeza, não medida — severidade usa proximidade relativa 0..1. Com `--calibrate-distance` os valores tornam-se métricos (`distance_is_metric=1`).

## 4. Limitações e decisões

- **Sem execução ao vivo**: pop-up de permissão exige clique humano; agente não pode clicar. Validação foi offline (sintética). Para validar de verdade: `python scripts/semana4/mapa_25d.py --camera 0 --duration 60`.
- MiDaS é monocular relativo — não usar `distance_m` como distância de segurança.
- Mapa 2.5D é snapshot por frame, não SLAM; sem memória entre sessões.
- TTS via `pyttsx3`/PowerShell com falha silenciosa.
- `benchmark_fps.py` ainda mede `benchmark_duration_s` incluindo overhead do subprocesso (Falha 6, baixa, não tratada).
- Falha 4 (log CPU 170 ms) e Falha 3 (logs de detecção vazios) não reprocessadas — são históricas.

## 5. Próximos passos (Semana 5 — Agentes, PDF §7)

1. `spatial/` → `voice/`: orquestrador mínimo que consome `SpatialEvent` e emite fala curta ("pessoa à frente, ~1 metro").
2. Evento `camera_unavailable` e watchdog de perda de frame (requisito de segurança do PDF §9).
3. Teste ao vivo com calibração real (fita métrica + objeto conhecido) para validar `DepthCalibrator`.
4. Extrair `vision/` como pacote (hoje YOLO só em `scripts/`) — pagar Falha 1 por completo.
5. Gravar vídeo da demo sintética/ao vivo para o TCC.

## 6. Arquivos tocados nesta sessão

Novos: `src/oculos_assistivos/spatial/*`, `tests/test_spatial.py`, `scripts/semana4/mapa_25d.py`, `data/logs/{alertas,eventos}_20261212_151055.csv`, este resumo.
Alterados: `README.md`, `benchmark_fps.py`, `tests/test_imports.py`, `tests/test_log_format.py`.
Não commitado: working tree contém também arquivos não relacionados de sessões anteriores (logs 12/12, `monitoramento/`, `yolo_midas_juntos.py`, PDF do plano).
