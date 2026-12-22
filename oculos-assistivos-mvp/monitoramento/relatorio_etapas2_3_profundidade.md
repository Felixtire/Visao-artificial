# Relatório — Etapas 2 e 3: Profundidade 3D gratuita (métrica + geometria + movimento) e ferramentas da Etapa 4

**Projeto:** Óculos Assistivos com Percepção Espacial 3D — MVP  
**Data:** 20/12/2026  
**Plano:** `monitoramento/plano_profundidade_3d_gratuita.md`  
**Escopo entregue:** Etapa 2 (intrínsecos, geometria 3D, escala, distâncias métricas em alertas/orientação, HTML) e Etapa 3 (fluxo óptico, looming, velocidade de aproximação, filtro temporal); ferramentas de coleta/análise da Etapa 4 prontas, **coleta física de campo pendente**.  
**Custo:** R$ 0 — somente modelos abertos locais, sem hardware novo e sem APIs pagas.

---

## 1. Resultado em uma página

- **Etapa 2 concluída:** `dav2_metric_indoor_small` (e `dav2_metric_outdoor_small` opcional) passa a alimentar o pipeline espacial em metros aproximados; obstáculos, alertas, mapa 2.5D e orientação de caminho exibem distâncias "cerca de X.X metro(s)" / "a aproximadamente X.X metros". O modo relativo continua funcionando sem inventar metros ("relativamente próximo", "muito perto", "a uma distância média").
- **Geometria 3D aproximada:** `CameraIntrinsics` (FOV padrão 65°, calibração por xadrez opcional), nuvem de pontos com filtro 0,3–8 m, grade 3 zonas × 4 faixas de distância × 3 faixas de altura, plano do chão por RANSAC e detecção **experimental** de degrau/desnível com confiança.
- **Escala opcional para modelos relativos:** `depth/scale.py` estima escala por alturas conhecidas (pessoa, porta, cadeira, mesa/cadeira de jantar, chão), só aplica com confiança ≥ 0,60 e ≥ 2 propostas, e marca a fonte como `:autoescala` (desligada por padrão).
- **Etapa 3 concluída:** fluxo óptico Farneback, *looming* (expansão radial), velocidade de aproximação em m/s no modo métrico (EMA de `dm/dt`) e taxa relativa no modo relativo, além de `TemporalDepthFilter` (EMA do mapa com reset ao trocar fonte/modo) e rastreamento `approaching` mais estável por EMA do histórico.
- **Back-end e HTML integrados:** o loop usa filtro temporal, intrínsecos, geometria (em frames métricos, com log limitado), movimento e autoescala opcional; `/status` ganhou `profundidade`, `depth_geometry`, `movimento` e `orientacao_caminho`; novo endpoint `GET /depth_feed` (MJPEG do mini-mapa). O Centro de Comando ganhou seletor de modelo, selo e mini-mapa de profundidade.
- **Etapa 4 (ferramentas):** `scripts/semana5/validar_profundidade_campo.py` (modos `modelo-csv`, `distancia`, `ordenacao`, `analisar`), funções puras em `depth/validation.py` e protocolo em `monitoramento/validacao_campo_profundidade.md`; metas automatizadas: erro mediano ≤ 30% em 0,7–3 m, ordenação exata ≥ 80%, mínimo de 6 medições por métrica.
- **Testes:** novos 5 arquivos com 40 testes; suíte completa **162 passed, 1 skipped** (38,25 s), incluindo compilação de sintaxe dos scripts.
- **Linguagem de segurança:** todos os textos novos usam "orientação aproximada" e recomendação de bengala/cão-guia; nenhuma saída contém "livre" ou "seguro" (verificado em testes e nos logs ao vivo).

---

## 2. Etapa 2 — Profundidade métrica e geometria 3D

### 2.1 Convenção única e ponte com o legado

- O pacote `depth/` usa a convenção canônica **maior = mais longe** (`depth_rel` 0..1; `depth_m` em metros quando `is_metric=True`).
- O pipeline espacial legado continua na convenção **maior = mais perto**; a ponte é `DepthFrame.para_mapa_inverso_legado()` (`1 - depth_rel`).
- Em modo métrico (`process_frame(..., depth_is_metric=True)` ou `DepthFrame` métrico): `distance_m` = mediana do miolo central da caixa do objeto, `distance_is_metric=True`, `depth_raw` em metros, `rel_proximity = clip(1 - (d - lo)/(hi - lo))` com `lo/hi = depth_min/depth_max` (faixa padrão `0.3–8.0 m` quando o mapa é `ndarray`/`DepthFrame` métrico; se a faixa for degenerada, fallback `1 - d/8.0`).
- Em modo relativo/legado: `DepthCalibrator` e o comportamento anterior são preservados.

### 2.2 Arquivos novos

| Arquivo | Conteúdo |
|---|---|
| `src/oculos_assistivos/depth/intrinsics.py` | `CameraIntrinsics` (`padrao(W,H,fov_h_deg=65)`, `escalar_para`, `backproject`, `de_arquivo`, `de_arquivo_ou_padrao`); `fx=fy=(W/2)/tan(FOV/2)`, `cx=W/2`, `cy=H/2`; carrega `data/calibracao_camera.json` se existir e reescala para a resolução atual. FOV padrão `FOV_H_PADRAO_GRAUS=65.0`. |
| `src/oculos_assistivos/depth/geometry.py` | `nuvem_de_pontos`, `estimar_plano_chao` (RANSAC: 3 pontos, `abs(ny)>=0.55`, 180 iterações, limiar 3 cm, altura da câmera 0.4–2.5 m, mínimo 12 inliers e razão 8%, refit por mínimos quadrados), `analisar_geometria` (downsampling 160×120, filtro 0,3–8 m, grade 3 zonas × faixas `0.5-1.2`/`1.2-2.5`/`2.5-4.0`/`>4.0` × alturas `chao`/`baixo`/`corpo`), `detectar_degrau_experimental` (0,15–0,50 m em 0,6–2,5 m à frente, `|x|<=0,9 m`, grade 7×6, componentes conexos ≥ 2 células e ≥ 40 pontos, confiança mínima 0,25), `GeometryAnalysis.to_dict()`/`resumo_pt()`. |
| `src/oculos_assistivos/depth/scale.py` | Priors `ALTURAS_CONHECIDAS_M` (pessoa 1,70; porta 2,05; cadeira 0,90; mesa 0,75) + chão (altura de câmera 1,5 m); propostas por objeto; mediana robusta com clamp `[0.4×; 2.5×]`; `estimar_escala_relativa` só marca `aplicar=True` com confiança ≥ 0,60 e ≥ 2 propostas; `converter_para_metrico` gera `source="<fonte>:autoescala"` e registra log "Autoescala relativa aplicada". |
| `src/oculos_assistivos/depth/motion.py` | `calcular_looming` (expansão radial normalizada mediana; >0 = cena expandindo), `MotionAnalyzer` (Farneback 160×120; fluxo médio dx/dy/magnitude, looming, mediana central, velocidade `dm/dt` com EMA α=0,35 no modo métrico, taxa relativa `approach_rate_rel_s` no relativo; `approaching` se looming > 0,005, velocidade > 0,05 m/s ou taxa relativa > 0,02/s), `TemporalDepthFilter(alpha=0.6)` (EMA do mapa com recálculo de `depth_rel`/`depth_m` e reset por fonte/formato/modo). |
| `src/oculos_assistivos/depth/validation.py` | Funções puras da Etapa 4: `parse_ordem_zonas`, `formatar_ordem`, `ordenar_zonas_por_proximidade`, `erro_metrico_pct`, `resumir_validacao`, `formatar_resumo_pt`, `COLUNAS_VALIDACAO`, metas `META_ERRO_MEDIANO_PCT=30`, `META_ORDENACAO_PCT=80`. |
| `src/oculos_assistivos/spatial/guidance.py` | Orientação de caminho pura/testável: `FRASE_SEGURANCA_CAMINHO` (sempre encerra o texto), `proximidade_pt` (métrico: "a aproximadamente X.X metros"; relativo qualitativo), `ocupacao_zonas_caminho` (percentil 75 na banda 35–80% da altura), `descrever_caminho` (obstáculo bloqueia direção se métrico ≤ 2,5 m ou `rel_proximity >= 0.45`; escolha exige `ocupacao <= 0.65` e razão ≥ 1,20; acrescenta distâncias da grade e possível degrau experimental). |
| `scripts/semana5/calibrar_camera.py` | Calibração por tabuleiro de xadrez com webcam (`findChessboardCornersSB` + fallback, `cornerSubPix`, `cv2.calibrateCamera`) → grava `data/calibracao_camera.json` (`camera_matrix`, `dist_coeffs`, `width`, `height`, `fov_h_deg`, `rms_reproj_px`, `n_amostras`). |
| `scripts/semana5/validar_profundidade_campo.py` | Coleta e análise da Etapa 4 (detalhado na seção 4). |

### 2.3 Arquivos atualizados

- `src/oculos_assistivos/depth/__init__.py`: exporta os novos módulos/funções das Etapas 2–4.
- `src/oculos_assistivos/spatial/obstacles.py`: `build_obstacle(..., depth_is_metric=False)`; no modo métrico usa os metros do mapa e calcula `rel_proximity` normalizado na faixa; no legado mantém `DepthCalibrator`.
- `src/oculos_assistivos/spatial/pipeline.py`: `process_frame(..., depth_map: np.ndarray | DepthFrame, depth_min=0.0, depth_max=1.0, frame_width=None, *, depth_is_metric=False)`; `FrameResult.depth_is_metric`; mapa `ndarray` em metros aceita faixa explícita ou usa 0,3–8,0 m por padrão.
- `src/oculos_assistivos/spatial/tracker.py`: `ObstacleTracker(ema_alpha=0.35)`, `Track` com `history` cru (últimos 10) e `ema_history`; lógica de `approaching` tolera alta intermediária até 35% da queda e exige queda líquida ≥ `max(0,03 m, 2% do inicial)` no modo métrico.
- `src/oculos_assistivos/spatial/map2d5.py`: `GridCell` guarda `distance_is_metric`/`rel_proximity`; resumo métrico "zona: classe a ~X.X m (aprox.)"; relativo qualitativo sem metros.
- `src/oculos_assistivos/spatial/__init__.py`: exporta `FRASE_SEGURANCA_CAMINHO`, `descrever_caminho`, `ocupacao_zonas_caminho`, `proximidade_pt`.
- `src/oculos_assistivos/spatial/alerts.py`: sem mudança estrutural; mensagens métricas usam "cerca de X.X metro(s)" e crítico "Atenção:"; revisados os testes de limiares 1,0 m (crítico) / 2,5 m (aviso).

### 2.4 Integração no back-end (`scripts/semana5/back_end_guia.py`)

- `ConfigCamera` ganhou `depth_every` (env `OCULOS_DEPTH_EVERY`, padrão 1), `camera_fov_h` (env `OCULOS_CAMERA_FOV_H`, padrão 65°) e `autoescala_relativa` (padrão `False`).
- Loop de captura:
  - cache de inferência quando `depth_every > 1` (reusa o último `DepthFrame`);
  - `TemporalDepthFilter` aplicado aos mapas;
  - `CameraIntrinsics.de_arquivo_ou_padrao(largura, altura, fov)` (usa `data/calibracao_camera.json` se existir);
  - em `DepthFrame` métrico: `analisar_geometria` em thread/rotina protegida por `try/except` com log limitado; guarda resumo no status;
  - `MotionAnalyzer.processar(frame, depth_frame)` a cada frame → `estado.motion_status`;
  - autoescala opcional para fontes relativas: `estimar_escala_relativa` + `converter_para_metrico`, loga no máximo a cada 5 s;
  - `SpatialPipeline.process_frame(..., depth_frame, ...)` usa o `DepthFrame` diretamente (métrico ou relativo);
  - orientação de caminho via `descrever_caminho(depth_ref, obstaculos, geometria=...)` e `_proximidade_pt` delegando a `proximidade_pt`.
- `/status` agora expõe `profundidade` (`modelo`, `is_metric`, `infer_ms`, `fallback`, `depth_every`, `camera_fov_h`, `intrinsics_source`, `geometry`, `autoescala`), `depth_modelo`, `depth_ms`, `depth_is_metric`, `depth_geometry`, `movimento` e `orientacao_caminho`.
- Novo endpoint `GET /depth_feed`: stream MJPEG (multipart/x-mixed-replace) do mini-mapa colorido de profundidade (claro = mais perto, escuro = mais longe).
- Reset dos novos estados em `finally`, `/parar-camera` e `/configurar-camera`.
- Texto do `/` lista `/depth_feed`.

### 2.5 Centro de Comando (`scripts/semana5/centro_comando.html`)

- CSS `.depth-panel`, `.depth-mini`, `.depth-badge` e linha de status "Profundidade" (`#dot-depth`, `#st-depth`);
- chip de status "YOLOE + DAv2/MiDaS + Nemotron";
- seletor `#sel-depth` com `dav2_small` (padrão), `dav2_metric_indoor_small`, `dav2_metric_outdoor_small`, `midas_small`, dica de uso e envio de `depth_model` no `toggleCamera()`;
- bloco `#depth-panel`/`#img-depth`/`#depth-badge` na aba Câmera consumindo `/depth_feed`, atualizado conforme `/status` (bate com o modelo/modo métrico);
- textos revisados sem "livre"/"seguro".

---

## 3. Etapa 3 — Movimento, fluxo óptico e consistência temporal

- **Fluxo óptico:** Farneback em resolução reduzida 160×120; `MotionAnalyzer` calcula `flow_dx`, `flow_dy`, `flow_magnitude`, `looming` e mediana central da profundidade.
- **Looming:** `calcular_looming` mede a expansão radial normalizada em torno do centro óptico (positivo = cena expandindo/aproximando; negativo = contraindo/afastando; translação lateral pura tende a ~0).
- **Velocidade de aproximação:** no modo métrico, `approach_speed_mps` = EMA (α=0,35) de `dm/dt` usando a mediana central de `depth_m`; no modo relativo, `approach_rate_rel_s` usa a variação da `central_depth_rel` (sem fabricar m/s). `approaching=True` quando looming > 0,005, velocidade > 0,05 m/s ou taxa relativa > 0,02/s.
- **Filtro temporal:** `TemporalDepthFilter(alpha=0.6)` faz EMA do mapa e recalcula `depth_rel`/`depth_m`; reseta ao mudar fonte, formato ou modo para não misturar modelos.
- **Tracker:** `Track.approaching` passa a usar EMA para reduzir oscilação em profundidade métrica ruidosa; histórico cru limitado aos últimos 10 valores.
- **Saída no status:** `movimento` (`approaching`, `approach_speed_mps`, `approach_rate_rel_s`, `looming`, `flow_dx`, `flow_dy`, `flow_magnitude`, `central_depth_m`, `central_depth_rel`, `depth_is_metric`, `source`, `confiavel`, `timestamp`).

### Validação empírica rápida (sintética, via shell)

| Cenário sintético | Resultado |
|---|---|
| Zoom-in 1,08× na cena de teste | `looming=0.0661`, `approaching=True` |
| Zoom-out 0,93× | `looming=-0.0574`, `approaching=False` |
| Deslocamento lateral de 6 px | `flow_dx≈1.54`, `looming≈0.0`, `approaching=False` |
| Piso sintético 480×640, FOV 65°, obstáculo central a 1,2 m | `floor_detectado=True`, `camera_height_m=1.5`, `n_pontos=6040`, `distancia_minima_por_zona={"center": 1.2}`, sem degrau detectado |

---

## 4. Etapa 4 — Ferramentas de validação de campo

- **Protocolo:** `monitoramento/validacao_campo_profundidade.md` (materiais, cuidados de segurança, desenho de ~20 medições, comandos, modelo de registro e critério de encerramento).
- **Script:** `scripts/semana5/validar_profundidade_campo.py`:
  - `--modo modelo-csv`: cria CSV com as colunas padrão;
  - `--modo distancia`: alvo centralizado; usuário informa a distância da fita; captura N frames e grava `distancia_estimada_m` (métrico) ou `profundidade_bruta` (relativo; metros ficam vazios);
  - `--modo ordenacao`: usuário informa a ordem manual (`esquerda>frente>direita` etc.); script calcula a ordem prevista pelo modelo e grava a concordância;
  - `--modo analisar`: lê o CSV, gera resumo em texto e JSON (`--json`), com erro mediano/% ≤ 30% na faixa 0,7–3 m, concordância exata de ordenação e `coleta_suficiente_para_decisao` (n ≥ 6 em ambas).
- **Arquivos de saída:** `data/logs/validacao_campo_*.csv` e `data/logs/resumo_validacao_campo_*.json` (sem prefixo `benchmark_*`, para não interferir nos testes existentes de benchmark).
- **Status:** ferramentas prontas e testadas; **coleta física presencial com fita métrica permanece pendente** (não pode ser executada pelo agente). Enquanto isso, o padrão do back-end permanece `dav2_small` (relativo) com fallback `midas_small`.

---

## 5. Testes

Novos arquivos em `src/oculos_assistivos/tests/`:

| Arquivo | Cobertura |
|---|---|
| `test_depth_geometry.py` | `CameraIntrinsics` (FOV, backproject, escala, carregamento de arquivo/fallback), nuvem de pontos e filtro 0,3–8 m, RANSAC do chão em piso sintético e rejeição de parede, grade/zonas/alturas e resumos, degrau experimental (patch elevado, chão plano e limites). |
| `test_depth_metric.py` | `build_obstacle` métrico (mediana central, `rel_proximity`, faixa degenerada) e legado, EMA/`approaching` do tracker e do histórico, `LocalMap2D5` métrico/relativo, limiares de `severity_for`/`build_message`, `SpatialPipeline` métrico/relativo/legado, autoescala (priors, 1 proposta, vazio, log e `source=":autoescala"`), `guidance` (escolha de lado, sem separação, obstáculo bloqueando, distâncias da grade e degrau; sempre sem "livre"/"seguro"). |
| `test_depth_pipeline.py` | Trilha métrica completa no `SpatialPipeline` com `approaching` e alerta crítico "cerca de 0.9 metro(s)", modo relativo canônico sem regressão, obstáculo longe sem alerta, `TemporalDepthFilter` relativo/métrico e reset por fonte/modo. |
| `test_depth_motion.py` | `calcular_looming` (expansão/contração/lateral/entradas inválidas), `MotionAnalyzer` com zoom-in/zoom-out/pan em cena sintética, velocidade métrica EMA e reset por fonte, taxa relativa sem metros, quadro estático. |
| `test_depth_validation.py` | Parsing/formatação de ordem de zonas, `ordenar_zonas_por_proximidade` (inclusive empates/vazio), `erro_metrico_pct`, `resumir_validacao` (metas, amostra insuficiente, vazio) e `formatar_resumo_pt`. |

**Suíte completa (20/12/2026):**

```
162 passed, 1 skipped in 38.25s
```

(`PYTHONPATH=src .venv\Scripts\python.exe -m pytest -q`; o skip é o teste pré-existente de rede/opcional. `py_compile` passou em `back_end_guia.py`, `calibrar_camera.py`, `validar_profundidade_campo.py` e em todos os módulos `depth/`/`spatial/`.)

---

## 6. Validação ao vivo do back-end

Back-end reiniciado na porta `127.0.0.1:8765` (durante os testes com `OCULOS_SKIP_PERMISSION=1` apenas no processo de teste; ao final reiniciado de forma limpa, sem pop-up automático, câmera parada aguardando o usuário). Resultados observados em ~1 min de câmera por modelo:

| Modelo | `/status` | Observações |
|---|---|---|
| `dav2_small` (padrão relativo) | `depth_is_metric=false`, `infer_ms≈36 ms`, `geometry=null`, `movimento.source=dav2_small` | Alertas qualitativos ("relativamente próximo"), orientação "Orientação aproximada..." com frase de segurança; `/depth_feed` respondeu `multipart/x-mixed-replace` com JPEG válido; `/` contém `depth_feed`. |
| `dav2_metric_indoor_small` | `depth_is_metric=true`, `infer_ms≈69 ms` (medido ao vivo), `geometry.analise_ms≈20,9 ms` | `n_pontos=19195`, `floor_detectado=true` com `camera_height_m=1,169 m` (`inlier_ratio=0,103`, 686 inliers), `grade`: 18 células, distância mínima por zona `left 0,327 / center 0,546 / right 1,071 m`; `degrau.experimental=true` (0,347 m a 1,53 m, confiança 1,0 — ver limitações); orientação com distâncias por direção e metros por objeto ("cadeira ... a aproximadamente 1.8 metros"); **38 alertas métricos** "cerca de X.X metro(s)" no log; `movimento` métrico presente (`central_depth_m=1.59`, `approach_speed_mps=0.032`). |
| `midas_small` (legado) | `depth_is_metric=false`, `infer_ms≈35,5 ms`, `geometry=null` | Orientação e pipeline funcionando no modo relativo sem regressão. |

Verificação de linguagem: nenhuma ocorrência de "livre"/"seguro" nos logs de alerta/status e nos textos de orientação testados; a orientação encerra sempre com "Orientação aproximada: a câmera estima aproximadamente o espaço visível, não vê todo o chão e pode haver obstáculos não detectados; use bengala ou cão-guia."

---

## 7. Limitações, riscos e pendências

1. **Validação física de campo (Etapa 4) pendente:** erro métrico vs fita e concordância de ordenação ainda não medidos; decisão de promover `dav2_metric_indoor_small` a padrão fica condicionada ao protocolo `monitoramento/validacao_campo_profundidade.md`.
2. **Degrau/desnível é experimental:** na cena interna ao vivo o detector marcou "possível degrau" de ~35 cm a 1,53 m com confiança 1,0; pode ser falso positivo (móvel/obstáculo/estrutura). A mensagem sempre diz "experimental; não é garantia"; calibrar limiares/validação de campo antes de qualquer uso prático.
3. **Geometria com FOV 65° / 480 px:** no piso sintético ideal a linha do horizonte só torna o chão visível a partir de ~3,1 m; por isso o degrau não apareceu nesse mapa sintético e foi validado com nuvem de pontos sintética. Cenas reais com câmera inclinada para baixo funcionam melhor; a detecção depende de calibração de intrínsecos.
4. **Calibração de câmera:** FOV padrão de 65° assumido; `calibrar_camera.py` (xadrez) está pronto, mas não foi executado (exige captura presencial do tabuleiro). Sem calibração, as distâncias 3D herdam o erro do FOV assumido.
5. **Modelo métrico é aproximado:** escala monocular falha em vidro/espelho/baixa luz e não substitui sensor dedicado; por isso a mensagem usa "aproximadamente" e o modo relativo permanece o padrão.
6. **Licença:** DAv2 Small é Apache-2.0 no repositório oficial; o card do HF do Metric Indoor Small não traz campo `license` — ressalva registrada; não usar variantes Base/Large/Giant (CC-BY-NC-4.0). Uso interno/experimental do MVP.
7. **Latência/FPS:** benchmark da Etapa 0 mediu ~20,2 FPS teóricos para `dav2_small` + YOLOE; no modo métrico soma-se a geometria (~21 ms) e o movimento; `OCULOS_DEPTH_EVERY` permite alternar frames, mas não foi feita medição de FPS sustentado em campo nesta etapa.
8. **Autoescala desligada por padrão:** `autoescala_relativa=False`; quando ligada, depende de detecções compatíveis e da confiança mínima de 0,60.
9. **Alterações não commitadas:** o usuário não pediu commit; o estado do repositório mantém as mudanças das Etapas 0–4 e arquivos pré-existentes modificados (`test_log_format.py`, `pyproject.toml`, `centro_comando.html`, `back_end_guia.py`) sem reversão.

---

## 8. Arquivos criados/alterados (resumo)

**Novos:**
- `src/oculos_assistivos/depth/{__init__.py,base.py,midas_source.py,depth_anything_source.py,factory.py,intrinsics.py,geometry.py,scale.py,motion.py,validation.py}` (base/fábrica das Etapas 0–1 + novos módulos)
- `src/oculos_assistivos/spatial/guidance.py`
- `src/oculos_assistivos/tests/{test_depth_base.py,test_depth_factory.py,test_depth_integration.py,test_depth_geometry.py,test_depth_metric.py,test_depth_pipeline.py,test_depth_motion.py,test_depth_validation.py}`
- `scripts/semana5/{benchmark_depth.py,calibrar_camera.py,validar_profundidade_campo.py}`
- `monitoramento/{plano_profundidade_3d_gratuita.md,relatorio_etapa0_1_profundidade.md,relatorio_etapas2_3_profundidade.md,validacao_campo_profundidade.md}`
- Logs/benchmark: `data/logs/benchmark_depth_20261220_*.csv`, `data/logs/resumo_depth_*.json`

**Alterados:**
- `scripts/semana5/back_end_guia.py`, `scripts/semana5/centro_comando.html`, `pyproject.toml`
- `src/oculos_assistivos/spatial/{__init__.py,obstacles.py,pipeline.py,tracker.py,map2d5.py}`
- `src/oculos_assistivos/tests/{test_imports.py,test_log_format.py}`

---

## 9. Próximo passo recomendado

Executar a validação de campo seguindo `monitoramento/validacao_campo_profundidade.md` (6+ distâncias com fita e 6+ ordenações por modelo, interno; externo opcional), rodar `--modo analisar` e anexar o JSON. Se `dav2_metric_indoor_small` atingir erro mediano ≤ 30% em 0,7–3 m e ordenação ≥ 80%, avaliar promovê-lo a padrão; caso contrário, manter `dav2_small` relativo e usar o modo métrico apenas como opção aproximada.
