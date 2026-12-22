# Plano de implementação — Profundidade 3D na câmera "de graça"

**Projeto:** Óculos Assistivos com Percepção Espacial 3D — MVP  
**Data:** 20/12/2026  
**Pergunta:** como adicionar profundidade 3D à visão da câmera **sem comprar hardware e sem APIs pagas**?  
**Base:** estado atual entregue (MiDaS_small + YOLOE-26s-seg + SpatialPipeline + faster-whisper + Nemotron com fallback Piper local).

---

## 1. Objetivo e escopo

Transformar a webcam RGB atual em uma fonte de **profundidade 3D aproximada** usando apenas software livre rodando local:

1. Mapa de profundidade melhor e consistente (relativo e, opcionalmente, **métrico aproximado** em metros).
2. **Nuvem de pontos 3D** e **grade de ocupação** (3 direções × faixas de distância × faixas de altura).
3. Distâncias em metros aproximadas nos obstáculos, alertas e na orientação de caminho ("cadeira à frente, a cerca de 1,2 m — orientação aproximada").
4. Bônus experimentais: detecção de degrau/desnível via plano do chão e **movimento** via fluxo óptico (aproximação/afastamento).
5. Mini-mapa de profundidade colorido no vídeo do Centro de Comando (opcional, só visualização).

**Fora do escopo agora:** comprar sensores (RealSense/OAK-D), APIs pagas, SLAM métrico monocular confiável (escala ambígua), qualquer promessa de "caminho livre/seguro". O guia continua com linguagem de aproximação e recomendação de bengala/cão-guia.

---

## 2. Modelos gratuitos escolhidos

| Modelo | Licença | Params / tamanho | Entrega | Papel |
|---|---|---|---|---|
| MiDaS_small (atual, `torch.hub`) | MIT (código/pesos Intel) | ~16M | Profundidade inversa relativa | **Fallback** e baseline |
| **Depth Anything V2 Small** (`depth-anything/Depth-Anything-V2-Small-hf`) | **Apache-2.0** (confirmado na API do HF) | 24,8M (~99 MB safetensors F32) | Profundidade relativa limpa, boas bordas/objetos finos | **Novo padrão candidato** (benchmark decide) |
| **Depth Anything V2 Metric Indoor Small** (`depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf`) | Small tende Apache-2.0; página do modelo sem campo `license` — **conferir** antes de usar (Base/Large são CC-BY-NC-4.0, **evitar**) | 24,8M (~99 MB) | **Metros aproximados** (fine-tune Hypersim, ambientes internos) | **Etapa 2 — métrica grátis** |
| Depth Anything V2 Metric Outdoor Small (`...-Metric-Outdoor-Small-hf`) | idem | 24,8M | Metros aproximados (Virtual KITTI 2) | Opcional (externo) |
| Depth Anything V2 Base/Large | CC-BY-NC-4.0 | 97,5M / 335M | Melhor acurácia | **Não usar** (licença não comercial + 6 GB VRAM curta) |
| MoGe-2 / Depth Anything 3 / Video Depth Anything | verificar (MIT/Apache a confirmar) | variados | Métrica/point maps melhores | Candidatos **futuros** de benchmark; não entram agora |

**Dependência nova:** `transformers` (wheel 5.27.1 disponível para Python 3.14/Windows, `py3-none-any`, ~14 MB; requisito dos modelos: `transformers>=4.45`). `huggingface_hub`, `safetensors`, `timm`, `torch 2.11+cu128`, `onnxruntime 1.32` já estão no venv.

**Custo:** R$ 0. Modelos baixados do Hugging Face (~100 MB por variante Small). Sem chave, sem nuvem.

**VRAM medida agora:** RTX 4050 6 GB com 3,7 GB livres (ocioso). O loop já carrega YOLOE-26s-seg + faster-whisper `small` (CUDA); o VLM `lfm3-vl:2b` roda no Ollama em CPU sob demanda. DAv2-Small em fp16 deve caber; medir na Etapa 0.

---

## 3. Arquitetura proposta

### 3.1 Novo pacote `src/oculos_assistivos/depth/`

| Arquivo | Conteúdo |
|---|---|
| `base.py` | `DepthFrame` (dataclass): `depth_m: np.ndarray[H,W] float32` em metros aproximados (sentido **maior = mais longe**), `depth_rel` 0..1 normalizado (maior = mais longe), `is_metric: bool`, `confidence: float`, `source: str`, `intrinsics: CameraIntrinsics`, `infer_ms: float`, `timestamp`. `Protocol DepthSource`: `ler(frame_bgr, ts) -> DepthFrame`, `aquecer()`, `nome`, `metrico`. **Convenção única: maior = mais longe** (MiDaS inverterá no wrapper; o código atual usa inverso e será adaptado com cuidado). |
| `midas_source.py` | Envolve o `MiDaS_small` atual (torch.hub) → `depth_rel`, `is_metric=False` (compatibilidade/fallback). |
| `depth_anything_source.py` | `AutoImageProcessor` + `AutoModelForDepthEstimation`; variantes relativa e métrica (indoor/outdoor); fp16 em CUDA; saída já é distância (maior = mais longe); interpolação bicúbica para o tamanho do frame. |
| `intrinsics.py` | `CameraIntrinsics` (fx, fy, cx, cy, W, H). Default por FOV horizontal configurável (webcam típica 60–70°; assumir 65°): `fx = (W/2)/tan(FOV/2)`. Carrega `data/calibracao_camera.json` se existir. |
| `scale.py` | Opcional para modelos **relativos**: auto-escala por objetos de altura conhecida (pessoa 1,70 m; porta 2,05 m; cadeira 0,90 m; mesa 0,75 m) + altura da câmera (~1,5 m) via plano do chão; fator por mediana robusta com clamp [0,4×; 2,5×] e `confianca_escala`. Nunca converte para `is_metric=True` sem confiança mínima e log. |
| `geometry.py` | Backprojection (downsample 160×120), filtro 0,3–8 m: grade 3 zonas × faixas 0,5–1,2 / 1,2–2,5 / 2,5–4 / >4 m × altura (chão <0,3 m; baixo 0,3–1,0 m; corpo 1,0–2,0 m). Por célula: distância mínima (percentil 10) e mediana. Plano do chão por RANSAC (limiar 3 cm) → altura da câmera e anomalia de degrau/desnível (0,15–0,5 m em 0,6–2,5 m à frente) marcada como **experimental**. |
| `factory.py` | `criar_depth_source(nome, device)` com fallback automático para `midas_small` em erro/CUDA OOM. |
| `motion.py` (Etapa 3) | Fluxo óptico (OpenCV DIS ou Farneback) + profundidade: looming (expansão radial), direção do fluxo global (pan/avanço) e velocidade de aproximação aproximada (`dm/dt` com EMA) quando métrico. |

### 3.2 Integração no back-end e pipeline espacial

| Arquivo | Mudança |
|---|---|
| `scripts/semana5/back_end_guia.py` | Trocar carga fixa do MiDaS (linhas 581–593) e inferência (644–658) pela factory/`DepthSource.ler()`. Novos campos retrocompatíveis em `ConfigCamera`: `depth_model="dav2_small"` (`midas_small\|dav2_small\|dav2_metric_indoor_small\|dav2_metric_outdoor_small`), `depth_device` opcional, e `midas_model` legado; `depth_every=1` (reusar em frames alternados se necessário) e `camera_fov_h=65.0` ficam previstos para Etapa 2/3. Env: `OCULOS_DEPTH_MODEL`, `OCULOS_DEPTH_DEVICE` (auto\|cuda\|cpu), `OCULOS_DEPTH_EVERY` (padrão coerente com `OCULOS_ASR_*`). Expor em `/status`/log: modelo, `infer_ms`, `is_metric`, `fallback`. |
| `_ocupacao_zonas_caminho` / `_descrever_caminho` | Aceitar `DepthFrame`/grade; manter a heurística de terços (folga + separação) e acrescentar distâncias quando métrico ("à frente há cadeira, a cerca de 1,2 m — aproximado"), sempre com a frase de segurança "Orientação aproximada: a câmera não vê todo o chão e não garante que o caminho esteja livre." |
| `src/oculos_assistivos/spatial/obstacles.py` | `build_obstacle(..., depth_is_metric=False)`; quando métrico/calibrado: `distance_m` = mediana da profundidade no recorte central da caixa (evoluir para máscara do YOLOE-seg quando disponível), `distance_is_metric=True`; `rel_proximity` e `depth_raw` continuam para compatibilidade. `DepthCalibrator` (k = d·r) mantido para relativos. |
| `spatial/pipeline.py` | Repassa `depth_is_metric`/`DepthFrame`; `ObstacleTracker`: `Approaching` com EMA/histórico mais estável (métrica ruidosa pode oscilar); `LocalMap2D5`: resumo com distâncias por zona. |
| `spatial/alerts.py` | Nada estrutural: já usa `distance_m` com limiares 1,0 m (crítico) / 2,5 m (aviso); revisar limiares com dados de campo. Mensagem métrica já diz "cerca de X metro(s)". |
| `scripts/semana5/centro_comando.html` | Opcional: seletor de modelo de profundidade + selo "profundidade: DAv2 métrico (aproximado)" e mini-mapa de profundidade colorido no canto do vídeo (`GET /depth_feed` opcional). Default atual: `dav2_small` (benchmark Etapa 0), com fallback MiDaS. |
| `scripts/semana5/calibrar_camera.py` (novo) | Calibração por tabuleiro de xadrez com OpenCV (`calibrateCamera`) → salva `data/calibracao_camera.json`. Opcional. |
| `scripts/semana5/benchmark_depth.py` (novo) | Compara MiDaS_small × DAv2-Small relativo × DAv2-Metric-Indoor: ms/FPS, p95, VRAM pico, concordância de ordenação entre terços e erro métrico (vs fita); salva CSV. |
| Testes | `src/oculos_assistivos/tests/test_depth_base.py`, `test_depth_geometry.py`, `test_depth_metric.py`, `test_depth_pipeline.py`: convenção maior=mais longe, backproject com K sintético, grade/RANSAC em cena sintética, fallback da factory, `build_obstacle` relativo vs métrico, texto de caminho sempre com "aproximadamente" e nunca "livre/seguro". |

---

## 4. Etapas, estimativas e critério de pronto

### Etapa 0 — Preparação e benchmark rápido (0,5 dia)
- [x] Instalar `transformers` no `.venv` e testar import em Python 3.14. (`transformers 5.27.1`; dependência `transformers>=4.45` adicionada ao `pyproject.toml`.)
- [x] Baixar `Depth-Anything-V2-Small-hf` e `Depth-Anything-V2-Metric-Indoor-Small-hf` (HF, grátis).
- [x] Criar `scripts/semana5/benchmark_depth.py`; medir ms/FPS, VRAM pico e convivência com YOLOE + whisper no loop. (Com YOLOE: `dav2_small` 49,6 ms/frame ≈ 20,2 FPS teóricos, ~0,49 GB alocado / 0,56 GB reservado; `midas_small` ≈ 23,4 FPS. Whisper não foi carregado no benchmark; ver relatório.)
- [x] Verificar licença do Metric Indoor Small no repositório oficial antes de adotá-lo. (Repo oficial: V2-Small Apache-2.0; Base/Large/Giant CC-BY-NC-4.0. Ressalva: card do HF do Metric Indoor Small não traz campo `license`.)

**Pronto quando:** números medidos; se a VRAM estourar, decidir `depth_every=2` ou ONNX CPU antes de seguir.  
**Resultado (20/12/2026):** VRAM/latência dentro da meta, sem necessidade de `depth_every=2`; detalhes e logs em `monitoramento/relatorio_etapa0_1_profundidade.md` (`data/logs/benchmark_depth_*.csv` e `resumo_depth_*.json`).

### Etapa 1 — Abstração `DepthSource` + DAv2 Small relativo (1 dia)
- [x] Pacote `depth/` (base, midas, depth anything, factory) + integração no `back_end_guia.py` + config/env.
- [x] Fallback automático MiDaS em erro/CUDA OOM; log de tempos.
- [x] Testes unitários da base e do pipeline.

**Pronto quando:** loop roda com `depth_model=dav2_small` e `midas_small` sem regressão; FPS/VRAM dentro da meta; `pytest` verde.  
**Pronto em 20/12/2026:** validado ao vivo com `dav2_small` (~26 ms), `midas_small` via payload legado (~19 ms) e `dav2_metric_indoor_small` (~30 ms, ainda sem uso métrico no pipeline); `pytest`: **109 passed, 1 skipped** (inclui `oculos_assistivos.depth` no teste de imports). Default alterado para `dav2_small` com fallback MiDaS.

### Etapa 2 — Profundidade métrica aproximada + geometria 3D (1–2 dias)
- [x] `dav2_metric_indoor_small` (+ outdoor opcional) + `intrinsics` (FOV default e calibração xadrez opcional).
- [x] `geometry.py`: nuvem de pontos, grade 3 zonas × faixas de distância × altura, plano do chão/degrau (experimental).
- [x] Distâncias métricas em `ObstacleObservation`/alertas e na orientação de caminho; `scale.py` para relativos (opcional, atrás de flag).
- [x] Selo/seletor e mini-mapa de profundidade no HTML (opcional).

**Pronto quando:** alertas/logs dizem "cerca de X m" no modo métrico; orientação de caminho cita metros aproximados e mantém o aviso de segurança; erro mediano entre 0,7–3 m ≤ 30% em teste de bancada (se não atingir, manter `distance_is_metric=False` e registrar como relativo).  
**Implementação pronta em 20/12/2026:** métricas/geometria/orientação integradas e testadas (`162 passed, 1 skipped`), validado ao vivo com `dav2_metric_indoor_small` (alertas "cerca de X.X metro(s)", grade 3D + plano do chão + degrau experimental). **Parte "erro mediano ≤ 30% vs fita" fica pendente da coleta presencial da Etapa 4** (script/template entregues; padrão segue `dav2_small` relativo). Detalhes em `monitoramento/relatorio_etapas2_3_profundidade.md`.

### Etapa 3 — Movimento grátis (1–2 dias, opcional)
- [x] Fluxo óptico + looming + velocidade de aproximação (se métrico) + consistência temporal do depth (EMA/warp simples).
- [x] Detecção de degrau/desnível com o plano do chão (se não feita na Etapa 2).

**Pronto quando:** `approaching` mais estável que o atual, sem falso "livre/seguro", FPS dentro da meta.  
**Implementado em 20/12/2026:** `depth/motion.py` (Farneback + looming + `dm/dt` EMA / taxa relativa) e `TemporalDepthFilter` (EMA do mapa, com reset por fonte/modo) + `tracker.py` com EMA e janela de consistência; validado em testes sintéticos (zoom/lateral) e ao vivo no `/status` (`movimento`). Detecção de degrau marcada como experimental (ver limitações no relatório).

### Etapa 4 — Validação de campo (~1 dia)
- [ ] ~20 trajetos internos/externos: MiDaS vs DAv2 relativo vs DAv2 metric; registrar FP/FN e erro de distância vs fita. **(Ferramentas entregues em 20/12/2026 — script `scripts/semana5/validar_profundidade_campo.py`, funções puras `depth/validation.py` e protocolo `monitoramento/validacao_campo_profundidade.md`; coleta física presencial PENDENTE.)**
- [ ] Relatório em `monitoramento/` + decisão do modelo padrão (e se o modo métrico vira padrão). **(Pendente da coleta acima; critérios/metas já automatizados no resumo JSON: erro mediano ≤ 30% em 0,7–3 m, concordância de ordenação ≥ 80%, amostra mínima de 6 por métrica.)**

---

## 5. Configuração e dependências

- `pyproject.toml`: adicionar `transformers>=4.45`; nada mais novo obrigatório (Pillow, safetensors, timm, onnxruntime já existem).
- Variáveis/parametrização:
  - `OCULOS_DEPTH_MODEL` = `dav2_small` (default atual, decidido na Etapa 0) | `midas_small` | `dav2_metric_indoor_small` | `dav2_metric_outdoor_small`
  - `OCULOS_DEPTH_DEVICE` = `auto` | `cuda` | `cpu`
  - `OCULOS_DEPTH_EVERY` = `1` (inferir todo frame) ou `2` (intercalar)
  - `OCULOS_CAMERA_FOV_H` = `65.0` (graus; só para geometria 3D)
  - `data/calibracao_camera.json` (opcional, gerado pelo xadrez)
- Pesos: cache padrão do Hugging Face (~100 MB por variante). Opcional `HF_HOME` local do projeto.

---

## 6. Metas e critérios de aceite

| Critério | Meta |
|---|---|
| Desempenho do loop (640, YOLOE + DAv2-Small) | ≥ 12–15 FPS |
| Latência da profundidade | ≤ 80 ms GPU / ≤ 250 ms CPU |
| VRAM pico total | ≤ 5,5 GB (de 6 GB) |
| Erro métrico (se modo métrico) | mediana ≤ 30% entre 0,7–3 m em ambiente interno |
| Ordenação de profundidade entre terços | ≥ 80% de concordância com referência manual |
| Segurança | textos sempre com "aproximação"; nunca "livre/seguro"; bengala/cão-guia mantidos |
| Regressão | novos testes verdes; 66 passed atuais preservados (2 fails pré-existentes de log) |
| Custo | R$ 0 — só modelos abertos locais (Apache/MIT; verificar licença do Metric Small) |

---

## 7. Riscos e mitigação

| Risco | Mitigação |
|---|---|
| VRAM/RAM apertadas (6 GB / 16,9 GB) | Só variantes **Small** em fp16; não manter MiDaS e DAv2 juntos (descarregar); `depth_every=2` se preciso; ONNX Runtime CPU (já instalado) como plano B; evitar VLM simultâneo. |
| Modelo métrico erra escala (pouca luz, vidro, espelho, externo) | Usar `dav2_metric_outdoor` quando fizer sentido, `confianca`/modo relativo como fallback; sempre "aproximadamente"; nunca prometer precisão. |
| Licença do Metric Indoor/Outdoor Small | Conferir no repositório oficial antes da Etapa 2; se restritiva, usar DAv2 Small relativo + `scale.py` (priors) ou MoGe-2 (verificar). |
| Download HF indisponível/offline | Baixar na Etapa 0 e manter cache local; fallback MiDaS já em cache do torch.hub. |
| Confusão de convenção (inverso vs distância) | Centralizar em `DepthFrame` (maior = mais longe) + testes unitários com mapa sintético. |
| Latência/VRAM com YOLOE + Whisper | Medir na Etapa 0; rodar depth em frames alternados; resolução nativa do modelo (518). |
| Falsa sensação de segurança | Manter prompt e respostas com "orientação aproximada"; a grade 3D é pista, não garantia; continuar incentivando bengala/cão-guia. |
| Detecção de degrau/degrau baixo (experimental) | Só informar como "possível degrau/desnível à frente (aproximado)" com confiança; nunca como certeza. |

---

## 8. Decisões

Restam em aberto para discussão futura (não bloqueiam a Etapa 2):

1. Default do modelo: manter `MiDaS_small` até a Etapa 4 (recomendado) ou já iniciar com `dav2_small`?
2. Incluir o modo **métrico** (`dav2_metric_indoor_small`) já na Etapa 2 (recomendado) ou só após validar o relativo?
3. A Etapa 3 (movimento/fluxo óptico) entra agora ou após o benchmark?
4. Calibração: aceitar FOV padrão (65°) + calibração xadrez opcional, ou exigir calibração antes de qualquer metro?

**Resolvidas em 20/12/2026 (Etapas 0+1):**

1. **Default `dav2_small`**, com fallback automático para `midas_small` (benchmark: ~32 ms vs ~24 ms; 20,2 FPS teóricos com YOLOE, acima da meta; VRAM ~0,56 GB reservada).
2. **Modo métrico entra na Etapa 2**; a fonte `dav2_metric_indoor_small` já está disponível na fábrica e validada ao vivo, mas ainda sem uso de metros nos alertas.
3. **Etapa 3 após a Etapa 2** (depende de escala/geometria para velocidade de aproximação).
4. **FOV padrão de 65° + calibração xadrez opcional** na Etapa 2; modo métrico só será exposto como `distance_is_metric=True` após teste de bancada com fita.

**Resolvidas em 20/12/2026 (Etapas 2, 3 e ferramentas da Etapa 4):**

1. **Convenção única documentada:** `depth_rel`/`depth_m` canônicos têm **maior = mais longe**; o pipeline espacial legado mantém maior = mais perto e recebe `DepthFrame.para_mapa_inverso_legado()` ou entra em modo métrico (`depth_is_metric=True`, com `distance_m` em metros e `rel_proximity = clip(1 - (d-lo)/(hi-lo))`).
2. **Modo métrico selecionável, não padrão:** o default continua `dav2_small` (relativo) com fallback `midas_small`; `dav2_metric_indoor_small`/`dav2_metric_outdoor_small` geram alertas "cerca de X.X metro(s)" e geometria 3D, mas a promoção a padrão depende da validação de campo (erro mediano ≤ 30% vs fita não medido ainda).
3. **Autoescala de relativos opcional e desligada por padrão** (`autoescala_relativa=False`), com priors de altura conhecida, confiança ≥ 0,60 e ≥ 2 propostas; gera `source="<fonte>:autoescala"` e log explícito.
4. **Geometria/degrau experimentais:** FOV 65° + calibração xadrez opcional; degrau/desnível é sempre rotulado "experimental; não é garantia" e marcado como possível falso positivo a validar em campo.
5. **Validação de campo (Etapa 4):** ferramentas prontas (`validar_profundidade_campo.py`, `depth/validation.py`, protocolo em `monitoramento/validacao_campo_profundidade.md`), com coleta presencial pendente.
