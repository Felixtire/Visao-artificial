# Relatório de Análise de Segurança — oculos-assistivos-mvp (Atualizado)

**Projeto:** oculos-assistivos-mvp  
**Caminho:** C:\Users\warli\OneDrive\Documents\Vision_ia\Vis-o-Artificial\oculos-assistivos-mvp  
**Agente responsável:** @sentry_bot  
**Data da análise:** 2026-12-21 (Hora oficial do Brasil, UTC-03:00)  
**Escopo:** Todos os arquivos `.py`, `.html` e `pyproject.toml` em `src/`, `scripts/` e raiz

---

## 1. Resumo Executivo

| Nível | Contagem |
|-------|----------|
| 🔴 Crítico | 2 |
| 🟠 Alto | 2 |
| 🟡 Médio | 4 |
| 🟢 Baixo | 4 |
| ✅ Boas práticas identificadas | 4 |

**Mudanças desde a análise anterior (18/12):** A Semana 5 introduziu um servidor FastAPI com WebSockets, integração com NVIDIA Nemotron Voice Agent, Depth Anything V2 via HuggingFace Transformers e novos modelos grandes na raiz do projeto. Isso expandiu significativamente a superfície de ataque (rede, supply chain de ML, CORS).

---

## 2. Achados por Severidade

### 🔴 CRÍTICO — CORS permissivo com credenciais no servidor FastAPI

**Arquivo:** `scripts/semana5/back_end_guia.py` (linhas 113-119)

```python
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Permite file:// (origin null) e localhost
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
```

**Descrição:** O servidor FastAPI permite qualquer origem (`*`) **combinado com** `allow_credentials=True`. Isso é uma configuração perigosa: permite que qualquer site malicioso visite `http://127.0.0.1:8765` do navegador da vítima e faça requisições autênticas ao back-end local (ex: `/configurar-camera`, `/parar-camera`, `/conectar` ao Nemotron), acessando a câmera e o microfone localmente.

**Impacto:** Ataques de Cross-Origin Request, controle remoto da câmera e microfone via navegador, execução de ações no back-end local sem consentimento do usuário.

**Recomendação:** Substituir `allow_origins=["*"]` por uma lista explícita de origens confiáveis (ex: `["http://localhost:8765", "null"]` se for usar `file://`), e **não** combinar `allow_credentials=True` com `allow_origins=["*"]`.

---

### 🔴 CRÍTICO — Verificação SSL desabilitada no cliente WebSocket Nemotron

**Arquivo:** `src/oculos_assistivos/voice/nemotron_client.py` (linhas 149-152)

```python
ssl_context = None if self.verify_ssl else ssl.SSLContext()
if ssl_context is not None:
    ssl_context.check_hostname = False
    ssl_context.verify_mode = ssl.CERT_NONE
```

**Descrição:** Quando `verify_ssl` é falso, o cliente WebSocket desabilita completamente a verificação de certificados TLS (`check_hostname = False`, `verify_mode = CERT_NONE`). Isso permite ataques de Man-in-the-Middle (MITM) na conexão com o NVIDIA Nemotron Voice Agent.

**Impacto:** Interceptação e injeção de dados na comunicação de voz com o Nemotron, exposição de áudio do usuário e transcrições.

**Recomendação:** Manter verificação SSL ativada por padrão. Se precisar desabilitar para ambientes de teste, torná-lo explícito via variável de ambiente e logar um aviso visível.

---

### 🟠 ALTO — Supply chain: transformers.from_pretrained sem pinagem de versão/hash

**Arquivos afetados:**
- `src/oculos_assistivos/agregados/verificador_visual.py` (linhas 97-98): `AutoProcessor.from_pretrained`, `AutoModel.from_pretrained`
- `src/oculos_assistivos/depth/depth_anything_source.py` (linhas 62-63): `AutoImageProcessor.from_pretrained`, `AutoModelForDepthEstimation.from_pretrained`

**Descrição:** `from_pretrained()` baixa pesos e código de modelagem do HuggingFace Hub em tempo de execução sem pinar commit SHA nem verificar checksums. Se o repositório remoto for comprometido, código malicioso é executado no contexto do projeto.

**Modelos envolvidos:** `google/siglip-base-patch16-224`, `depth-anything/Depth-Anything-V2-Small-hf`, etc.

**Impacto:** Execução remota de código (RCE) via supply chain de ML comprometido.

**Recomendação:** Baixar modelos previamente e usar caminhos locais; ou pinar revisões específicas (`revision="<sha>"`) e verificar checksums após download.

---

### 🟠 ALTO — WebSocket sem limite de tamanho de mensagem (`max_size=None`)

**Arquivo:** `src/oculos_assistivos/voice/nemotron_client.py` (linha 155)

```python
websockets.connect(self.ws_url, ssl=ssl_context, max_size=None)
```

**Descrição:** `max_size=None` remove o limite de tamanho de mensagens WebSocket. Um servidor Nemotron comprometido ou malicioso pode enviar mensagens arbitrariamente grandes, esgotando a memória do cliente (DoS por alocação de memória).

**Impacto:** Negação de serviço por exaustão de memória.

**Recomendação:** Definir um `max_size` razoável (ex: `max_size=10_000_000` para 10 MB) e tratar mensagens excedentes com erro controlado.

---

### 🟡 MÉDIO — Supply chain: torch.hub.load com trust_repo=True (ainda presente)

**Arquivos afetados:**
- `src/oculos_assistivos/depth/midas_source.py` (linhas 51-52, 56)
- `scripts/semana2/yolo_midas_juntos.py` (linhas 51, 54)
- `scripts/semana3/depth_baseline.py` (linhas 58, 62-63)
- `scripts/semana4/mapa_25d.py` (linhas 284, 287)
- `scripts/semana5/guia_ao_vivo.py` (linhas 304, 307)

**Descrição:** `torch.hub.load("intel-isl/MiDaS", ..., trust_repo=True)` baixa e executa código do GitHub sem verificação de integridade.

**Impacto:** RCE via supply chain comprometido do repositório intel-isl/MiDaS.

**Recomendação:** Substituir por modelos locais pré-baixados com checksum, ou pinar commit SHA do repositório.

---

### 🟡 MÉDIO — Texto dinâmico embutido em comando PowerShell (TTS fallback)

**Arquivo:** `src/oculos_assistivos/voice/guia_pipeline.py` (linhas 116-125)

```python
ps = (
    "Add-Type -AssemblyName System.Speech; "
    f"(New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak({_json.dumps(texto)})"
)
subprocess.Popen(
    ["powershell", "-NoProfile", "-Command", ps],
    ...
)
```

**Descrição:** O texto de alerta (vindo de detecções YOLO/YOLOE) é embutido em um comando PowerShell. Embora `json.dumps()` forneça algum escape, embutir conteúdo dinâmico em um shell ainda é arriscado se o texto contiver caracteres especiais de PowerShell (aspas, parênteses, etc.).

**Impacto:** Injeção de comando PowerShell se o texto de detecção for controlado por um atacante (improvável mas possível se o YOLOE for enganado).

**Recomendação:** Manter `pyttsx3` como mecanismo principal e evitar o fallback PowerShell, ou sanitizar estritamente o texto antes de embutir.

---

### 🟡 MÉDIO — Modelos grandes e arquivos estranhos na raiz do projeto

**Arquivos:**
- `yolo11m.pt` (406 MB)
- `yoloe-26s-seg.pt` (31 MB)
- `mobileclip2_b.ts` (253 MB)
- `yoloe_classes_oculos.npz` (79 KB)
- `=13.0` (375 bytes — parece saída acidental do pip)
- `RESUMO_2026-12-12_semana4.md`

**Descrição:** Arquivos binários grandes e um arquivo de log de pip acidental estão na raiz do projeto, sem `.gitignore`. Isso pode levar a commits acidentais de binários no repositório e expor modelos de origem desconhecida (`mobileclip2_b.ts` é um arquivo TypeScript de 253 MB — tamanho atípico e suspeito).

**Impacto:** Repositório inchado, possível commit de binários sensíveis, origem desconhecida de `mobileclip2_b.ts`.

**Recomendação:** Criar `.gitignore` para excluir `.pt`, `.ts`, `.npz`, logs de pip, `.venv`, `__pycache__`. Investigar a origem de `mobileclip2_b.ts`.

---

### 🟡 MÉDIO — Ausência de .gitignore

**Descrição:** Não existe arquivo `.gitignore` na raiz do projeto.

**Riscos:**
- `.venv/` pode ser commitado (contém pacotes e metadados).
- Pesos de modelo `.pt` podem ser commitados no repositório.
- `__pycache__/` e `.pyc` podem ser versionados.
- `data/logs/` pode conter dados capturados.

**Recomendação:** Criar `.gitignore` com:
```
.venv/
__pycache__/
*.pyc
*.pyo
*.pt
*.weights
*.ts
*.npz
data/logs/*.csv
data/logs/*.json
.pytest_cache/
.egg-info/
=*
```

---

### 🟢 BAIXO — Pop-up de permissão Windows-specific (ctypes.MessageBoxW)

**Arquivo:** `src/oculos_assistivos/capture/permission.py`

**Descrição:** Já foi mitigado com `OCULOS_SKIP_PERMISSION`, mas o código ainda é específico do Windows.

**Status:** Mitigado parcialmente. A variável de ambiente permite execução headless/CI.

---

### 🟢 BAIXO — TTS speak() com falha silenciosa

**Arquivo:** `src/oculos_assistivos/voice/guia_pipeline.py` (linhas 103-127)

**Descrição:** Exceções são capturadas genericamente sem log. Se o TTS falhar, não há rastro.

**Recomendação:** Adicionar log de aviso quando o TTS falhar.

---

### 🟢 BAIXO — Dependência de variáveis de ambiente sem validação

**Arquivos:** `src/oculos_assistivos/voice/vlm_visual.py` (linha 77), `nemotron_client.py`

**Descrição:** `OCULOS_VLM_MAX_TOKENS` e outras são lidas via `os.environ.get` com defaults, mas não há validação de range (ex: `max_tokens` negativo ou enorme).

**Recomendação:** Validar valores de variáveis de ambiente ao carregar.

---

### 🟢 BAIXO — Path traversal em --log-dir e caminhos de modelo

**Descrição:** Parâmetros de caminho aceitam qualquer valor sem validação de que estão dentro do projeto.

**Recomendação:** Validar caminhos de saída e modelos para evitar escrita fora do diretório esperado.

---

## 3. O Que Está Bem (Boas Práticas)

| Item | Detalhe |
|------|---------|
| Nenhum segredo hardcoded | Não foram encontradas senhas, API keys, tokens ou credenciais em nenhum arquivo. |
| Dependências com versão fixa (núcleo) | `opencv-python==4.10.0.84`, `numpy==1.26.4`, `pytest==8.2.0`, `ultralytics==8.4.248`, `faster-whisper==1.2.1`. |
| FastAPI bind apenas em localhost | `uvicorn.run(app, host="127.0.0.1", port=8765)` — não exposto em todas as interfaces. |
| subprocess sem shell=True | `benchmark_fps.py`, `yolo_predict_guarded.py` usam lista de argumentos (não `shell=True`). |
| Validação de enums em SpatialEvent | `zone` e `severity` validados contra tuplas permitidas. |
| Validação de calibração | `DepthCalibrator.calibrate()` rejeita valores ≤ 0. |
| Variável OCULOS_SKIP_PERMISSION | Permite pular pop-up em automação/CI. |
| WebSocket disconnect handling | `WebSocketDisconnect` capturado em ambos os endpoints (`/ws`, `/ws/mic`). |

---

## 4. Recomendação de Ações (por prioridade)

| Prioridade | Ação | Arquivo(s) |
|------------|------|------------|
| 1 | Corrigir CORS: remover `allow_origins=["*"]` com `allow_credentials=True`; usar origens explícitas | `back_end_guia.py:113-119` |
| 2 | Reativar verificação SSL no cliente Nemotron | `nemotron_client.py:149-152` |
| 3 | Definir `max_size` no WebSocket Nemotron | `nemotron_client.py:155` |
| 4 | Criar `.gitignore` para excluir binários, `.venv`, logs, cache | Raiz do projeto |
| 5 | Avaliar substituir `torch.hub.load` / `from_pretrained` por modelos locais com checksum | Vários arquivos (lista acima) |
| 6 | Remover ou sanitizar fallback PowerShell no TTS | `guia_pipeline.py:116-125` |
| 7 | Investigar origem de `mobileclip2_b.ts` e remover `=13.0` | Raiz do projeto |
| 8 | Adicionar log quando TTS falhar silenciosamente | `guia_pipeline.py` |
| 9 | Validar variáveis de ambiente numéricas (`max_tokens`, etc.) | `vlm_visual.py`, `nemotron_client.py` |

---

## 5. Status dos Testes de Regressão

Executado em paralelo com esta análise:

```
.venv/Scripts/python.exe -m pytest src/oculos_assistivos/tests scripts -v --tb=short
```

Resultado: **60 passed, 1 skipped in 26.66s**

- Subiu de 33 para 60 testes (testes do módulo espacial adicionados na Semana 4/5).
- O 1 skip é `test_model_weights_present` (pesos YOLO não pré-baixados — esperado).
- Nenhuma falha de regressão detectada.

---

## 6. Arquivos de Monitoramento Criados

| Arquivo | Função |
|---------|--------|
| `monitoramento/snapshot_atual.json` | Baseline de 71 arquivos (caminho, tamanho, hash SHA-256) |
| `monitoramento/snapshot.py` | Gera novo snapshot para comparação |
| `monitoramento/compare_snapshots.py` | Compara dois snapshots e reporta diferenças |
| `monitoramento/relatorio_falhas_correcoes.md` | Relatório de falhas funcionais anteriores |
| `monitoramento/relatorio_seguranca.md` | Este relatório |

Para verificar se o omp fez alterações após este relatório:
```bash
python monitoramento/snapshot.py
python monitoramento/compare_snapshots.py monitoramento/snapshot_atual.json <novo_snapshot>
```

---