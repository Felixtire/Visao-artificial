# Relatório — Etapas 0 e 1: Profundidade 3D gratuita na câmera

**Projeto:** Óculos Assistivos com Percepção Espacial 3D — MVP  
**Data:** 20/12/2026  
**Plano:** `monitoramento/plano_profundidade_3d_gratuita.md`  
**Escopo entregue:** Etapa 0 (preparação + benchmark) e Etapa 1 (pacote `depth/` + integração no back-end + testes).  
**Custo:** R$ 0 — somente software e modelos abertos rodando localmente, sem hardware novo e sem APIs pagas.

---

## 1. Resultado em uma página

- Criado o pacote `src/oculos_assistivos/depth/` com abstração única `DepthSource` / `DepthFrame` (**maior = mais longe**), com wrappers para **MiDaS_small**, **Depth Anything V2 Small relativo** e **Depth Anything V2 Metric Indoor/Outdoor Small**.
- Back-end (`scripts/semana5/back_end_guia.py`) passou a usar a fábrica `criar_depth_source`, com **default `dav2_small`** e **fallback automático para MiDaS_small** (na carga e em erro de inferência), configurável por `OCULOS_DEPTH_MODEL` / `OCULOS_DEPTH_DEVICE`.
- Compatibilidade preservada: payload antigo do Centro de Comando (`midas_model: "MiDaS_small"`) continua funcionando e resolve para `midas_small`; o pipeline espacial legado recebe o mapa adaptado (`1 - depth_rel`) sem regressão de convenção.
- Benchmark local (RTX 4050 Laptop 6 GB, CUDA): **dav2_small ≈ 31–32 ms/inferência** e, junto com YOLOE-26s-seg, **49,6 ms/frame ≈ 20,2 FPS teóricos**; MiDaS ≈ 24 ms (com YOLOE, 23,4 FPS). Meta de 12–15 FPS e latência ≤ 80 ms **atendidas**. VRAM do processo no modo com YOLOE: **~0,49 GB alocada / 0,56 GB reservada** (bem abaixo do limite de 5,5 GB).
- Testes: **109 passed, 1 skipped** (`pytest`), incluindo 32 novos testes de profundidade (base, fábrica/fallback, integração com o pipeline espacial).
- Validação ao vivo no back-end (`POST /configurar-camera` + `GET /status`): `dav2_small`, `midas_small` (via payload legado) e `dav2_metric_indoor_small` carregaram e inferiram sem erros, com linguagem de alerta mantendo "relativamente próximo" / orientação aproximada e sem termos como "livre" ou "seguro".

---

## 2. Etapa 0 — Preparação e benchmark

### 2.1 Ambiente e downloads

- `.venv`: Python 3.14.9, `torch 2.11.0+cu128`, CUDA disponível; instalado `transformers 5.27.1` (requisito declarado no projeto: `transformers>=4.45`).
- Pesos em cache do Hugging Face: `depth-anything/Depth-Anything-V2-Small-hf` e `depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf` (~99 MB cada, F32, 24,8M parâmetros).

### 2.2 Licenças (verificação da Etapa 0)

- Repositório oficial `DepthAnything/Depth-Anything-V2` (README e `LICENSE`): licença **Apache-2.0** para o projeto; texto oficial: *"Depth-Anything-V2-Small model is under the Apache-2.0 license. Depth-Anything-V2-Base/Large/Giant models are under the CC-BY-NC-4.0 license."*
- Modelos métricos Indoor/Outdoor Small são fine-tunes do **V2-Small** (mesma família Apache-2.0).
- **Ressalva registrada:** a página/API do HF do `Depth-Anything-V2-Metric-Indoor-Small-hf` não traz campo `license` nos metadados (`cardData` só tem `library_name`/tags/pipeline). Para uso interno/experimental do MVP o risco é baixo; antes de redistribuir produto, confirmar formalmente com o mantenedor. **Não usar Base/Large** (CC-BY-NC-4.0).

### 2.3 Benchmark (`scripts/semana5/benchmark_depth.py`)

Condições: 4 frames `480×640` capturados da webcam em ambiente interno, CUDA, 24 inferências por modelo (run A, somente profundidade) e 12 inferências por modelo com YOLOE-26s-seg carregado (run B). Os tempos são de bancada (frames repetidos), não de campo.

**Run A — somente profundidade (24 inferências/modelo):**

| Modelo | Carga (ms) | Latência média (ms) | Mediana (ms) | p95 (ms) | FPS teórico | VRAM pico (MB) | Métrico |
|---|---:|---:|---:|---:|---:|---:|---|
| `midas_small` | 4472,5 | 19,69 | 18,90 | 23,54 | 50,8 | 102,3 | Não |
| `dav2_small` | 2672,1 | 30,98 | 30,51 | 34,64 | 32,3 | 354,8 | Não |
| `dav2_metric_indoor_small` | 522,9 | 31,12 | 30,87 | 33,07 | 32,1 | 355,9 | Sim |

*VRAM pico = `torch.cuda.max_memory_allocated()` do processo no fim de cada modelo (inclui kernel/cache do PyTorch; a reservada foi ~144 MB no MiDaS e ~458 MB nos DAv2). O tempo de carga do MiDaS na primeira execução inclui `torch.hub`; em execuções seguintes ficou ~1,9 s.*

**Run B — convivência com YOLOE-26s-seg (12 inferências/modelo):**

| Modelo | Profundidade (ms) | YOLOE (ms) | Total (ms) | FPS teórico total | VRAM pico (MB) | VRAM reservada pico (MB) |
|---|---:|---:|---:|---:|---:|---:|
| `dav2_small` | 31,98 (p95 37,27) | 17,60 (p95 40,19) | 49,59 | **20,2** | 492,9 | 562,0 |
| `midas_small` | 24,39 (p95 27,18) | 18,41 (p95 24,66) | 42,80 | **23,4** | 286,3 | 308,0 |

*A medição de VRAM do run B inclui o YOLOE já carregado (estatística de pico reiniciada antes de carregar o modelo de profundidade). Ainda assim fica em ~0,5 GB de pico do processo, contra 4,08 GB livres na GPU ociosa.*

**Critérios da meta:**

| Critério | Meta | Medido | Situação |
|---|---|---|---|
| Loop com YOLOE + DAv2-Small | ≥ 12–15 FPS | 20,2 FPS teóricos | Atendido |
| Latência da profundidade | ≤ 80 ms GPU / ≤ 250 ms CPU | ~31–32 ms (GPU) | Atendido |
| VRAM pico do processo | ≤ 5,5 GB | ~0,56 GB reservada | Atendido |
| Concordância de ordenação entre terços vs referência manual | ≥ 80% | **não validado** (ver abaixo) | Pendente — Etapa 4 |
| Erro métrico 0,7–3 m | ≤ 30% | **não medido** (sem fita) | Pendente — Etapa 2/4 |

**Qualidade/concordância (observação):**

- Nos frames de teste, MiDaS e DAv2 relativo concordam na direção do mapa: correlação de Pearson pixel a pixel (mapas canônicos) de **+0,80**, **+0,89** e **+0,83** nos frames 0–2. Ambos apontam a camiseta/rosto da pessoa como mais próximos e a porta à esquerda como mais distante (ex.: camiseta 0,096 no MiDaS vs 0,116 no DAv2; porta 1,00 em ambos).
- A concordância automática de **mediana por terço** entre modelos foi baixa (`tau = +0,333`; mesmo terço mais próximo em 0/24 casos no run A), porque a mediana do terço mistura fundo e objeto em primeiro plano e o DAv2 tem bordas mais definidas. Esse indicador **não valida** a ordenação contra a cena real; o critério de ≥ 80% de concordância com referência manual continua **pendente** para a validação de campo (Etapa 4).
- O modelo métrico devolveu 0,71–2,08 m nesses frames internos (média 1,67 m) — plausível para a cena, mas ainda **sem calibração/verificação com fita** e **não usado** como distância em metros nos alertas nesta etapa.

**Arquivos gerados:**

- `data/logs/benchmark_depth_20261220_170942.csv` e `data/logs/resumo_depth_20261220_170942.json` (run A).
- `data/logs/benchmark_depth_20261220_171121.csv` e `data/logs/resumo_depth_20261220_171121.json` (run B com YOLOE).
- Os resumos usam prefixo `resumo_depth_*` para não colidir com `benchmark_*.json` (usado pelo benchmark de FPS/testes existentes).

**Decisão do benchmark:** adotar **`dav2_small` como padrão** (mapa mais nítido, mesmas ordens de grandeza de custo) e manter **`midas_small` como fallback automático** (mais leve e já em cache). 20 FPS teóricos com YOLOE superam a meta de 12–15 FPS; se o loop real com ASR/VLM apertar, `depth_every=2` ou ONNX CPU ficam como plano B.

---

## 3. Etapa 1 — Implementação

### 3.1 Pacote novo `src/oculos_assistivos/depth/`

| Arquivo | Conteúdo |
|---|---|
| `__init__.py` | Exporta `DepthFrame`, `DepthSource`, `MiDaSSource`, `DepthAnythingSource`, `criar_depth_source`, `resolver_nome_modelo`, helpers. |
| `base.py` | `DepthFrame` (convenção **maior = mais longe**; `depth_rel` 0..1 por percentis 2/98; `depth_m` só existe/é confiável com `is_metric=True`; timestamp/source/infer_ms/confidence), protocolo `DepthSource` (`carregar`, `aquecer`, `ler`), `montar_depth_frame` (clampa metros ≥ 1 mm e descarta NaN/inf), `para_mapa_inverso_legado()` (`1 - depth_rel`) e `resolver_device` (`auto`/`cuda[:N]`/`cpu`, respeitando `OCULOS_DEPTH_DEVICE`). |
| `midas_source.py` | `MiDaSSource`: carrega `torch.hub` `MiDaS_small` (ou DPT), aquece, infere e inverte a disparidade (`max(raw) - raw`) para a convenção canônica; flag `metrico=False`. |
| `depth_anything_source.py` | `DepthAnythingSource`: `AutoImageProcessor` + `AutoModelForDepthEstimation`; autocast fp16 em CUDA; interpolação bicúbica para o tamanho do frame; relativo inverte a disparidade (head ReLU), métrico mantém metros; suporta Indoor e Outdoor. |
| `factory.py` | Registro `MODELOS_DEPTH` (4 chaves), aliases (`MiDaS_small`, nomes de repositório etc.), `resolver_nome_modelo(depth_model, midas_model)` (explícito > legado > `OCULOS_DEPTH_MODEL` > `dav2_small`), `criar_depth_source(..., permitir_fallback=True, aquecer=False)` que em falha de carga do modelo pedido registra aviso e carrega MiDaS local. |

### 3.2 Integração no back-end

`scripts/semana5/back_end_guia.py`:

- Removida a carga fixa do MiDaS; a captura usa `criar_depth_source(modelo_depth, device=depth_device, permitir_fallback=True, aquecer=True)`.
- `ConfigCamera` ganhou `depth_model`, `depth_device` e manteve `midas_model` (legado). Sem campo, vale `OCULOS_DEPTH_MODEL` (default `dav2_small`); `depth_device` default `OCULOS_DEPTH_DEVICE`/`auto`.
- `GET /status` agora inclui `profundidade` (`modelo`, `is_metric`, `infer_ms`, `fallback`) e atalhos `depth_modelo`, `depth_ms`, `depth_is_metric`; campos antigos preservados.
- Logs registram modelo efetivo, se é métrico, fallback e tempo de inferência; em falha de inferência runtime, libera VRAM do modelo (`del` + `torch.cuda.empty_cache()`) e tenta carregar `midas_small`; se o MiDaS também falhar, registra erro e segue sem derrubar o servidor.
- O pipeline espacial legado continua recebendo mapa com maior = mais perto via `DepthFrame.para_mapa_inverso_legado()` e min/max fixos `0.0/1.0`; a remoção do adaptador e o uso direto de `DepthFrame`/metros ficam para a Etapa 2.
- `scripts/semana5/centro_comando.html`: payload padrão passou a enviar `depth_model: 'dav2_small'` (clientes antigos com `midas_model` continuam aceitos).
- `pyproject.toml`: adicionada dependência `transformers>=4.45`.
- `scripts/semana5/benchmark_depth.py`: script da Etapa 0 (CSV por inferência + resumo JSON, ordenação por terços, concordância, VRAM, opção `--com-yolo`).

### 3.3 Testes

Novos arquivos:

- `src/oculos_assistivos/tests/test_depth_base.py`: normalização percentis 2/98 (inclui constante, NaN/inf), invariantes de `DepthFrame`, mapa inverso legado, exigência de metros, `montar_depth_frame`, `resolver_device`, conformidade com protocolo, inversão de MiDaS e DAv2 relativo, preservação de metros no DAv2 métrico.
- `src/oculos_assistivos/tests/test_depth_factory.py`: aliases de modelos/repositórios, erro para desconhecido, precedência de `resolver_nome_modelo`, criação sob demanda, fallback para MiDaS em erro de carga, flag `permitir_fallback=False`, erro do próprio MiDaS, aquecimento e `OCULOS_DEPTH_MODEL`.
- `src/oculos_assistivos/tests/test_depth_integration.py`: `DepthFrame` canônico → `para_mapa_inverso_legado()` → `SpatialPipeline` (obstáculo próximo no centro gera alerta crítico; objeto longe não gera alerta; mapa métrico normalizado funciona no pipeline; mensagens não contêm "seguro"/"livre").

Resultado final da suíte completa em 20/12/2026:

```
109 passed, 1 skipped
```

### 3.4 Validação ao vivo do back-end

Back-end reiniciado ao final com o código novo (porta `127.0.0.1:8765`, pop-up de permissão normal restaurado; câmera parada aguardando o usuário). Durante a validação (com permissão automática apenas no processo de teste):

| Cenário | Como foi pedido | `/status` retornado | Resultado |
|---|---|---|---|
| Novo padrão | `{"depth_model": "dav2_small", ...}` | `depth_modelo=dav2_small`, `depth_is_metric=false`, `infer_ms≈26,2 ms`, `fallback=false` | OK |
| Cliente antigo | `{"midas_model": "MiDaS_small", ...}` | `depth_modelo=midas_small`, `infer_ms≈18,7 ms`, `fallback=false` | OK (compatibilidade) |
| Métrico (Etapa 2) | `{"depth_model": "dav2_metric_indoor_small", ...}` | `depth_modelo=dav2_metric_indoor_small`, `depth_is_metric=true`, `infer_ms≈29,6 ms` | OK (mapa em metros gerado; pipeline ainda usa mapa relativo adaptado) |

Os alertas gerados nesses testes mantiveram o tom aproximado (ex.: "Aviso: porta à esquerda, relativamente próximo."), sem afirmar que o caminho está livre/seguro.

---

## 4. Segurança e limites (mantidos)

- Toda saída continua sendo **orientação aproximada**; a câmera não vê todo o chão e o sistema não garante caminho livre/seguro.
- Recomendação de **bengala/cão-guia** permanece no guia e nos textos.
- Modelos monoculares (mesmo o métrico) têm escala aproximada, falham em vidro/espelhos/baixa luz e não substituem sensor de profundidade dedicado nem julgamento humano.
- Nenhum alerta usa distância em metros ainda; isso entra na Etapa 2 com calibração/verificação.

---

## 5. Próximos passos (Etapa 2 em diante)

1. **Etapa 2:** `intrinsics.py` (FOV padrão 65° + calibração xadrez opcional), `geometry.py` (nuvem de pontos, grade 3 zonas × distância × altura, plano do chão/degrau experimental), `obstacles.py`/`pipeline.py`/`alerts.py` com `distance_m` e `distance_is_metric=True` (mensagens "cerca de X m"), `scale.py` opcional para relativos.
2. **Etapa 3:** fluxo óptico/looming e consistência temporal.
3. **Etapa 4:** validação de campo (~20 trajetos) com fita métrica e referência manual de ordenação, para decidir se o modo métrico vira padrão.
4. **Opcional:** `depth_every` configurável (reuso de mapa em frames alternados), seletor/selo de modelo e mini-mapa de profundidade no HTML; `guia_ao_vivo.py` ainda usa MiDaS diretamente (fora do escopo desta etapa).
