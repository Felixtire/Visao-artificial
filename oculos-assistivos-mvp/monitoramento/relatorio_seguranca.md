# Relatório de Análise de Segurança — oculos-assistivos-mvp

**Projeto:** oculos-assistivos-mvp  
**Caminho:** C:\Users\warli\Documents\Vision_ia\Vis-o-Artificial\oculos-assistivos-mvp  
**Agente responsável:** @sentry_bot  
**Data da análise:** 2026-12-18 (Hora oficial do Brasil, UTC-03:00)  
**Escopo:** Todos os arquivos `.py` em `src/`, `scripts/` e configuração `pyproject.toml`

---

## 1. Resumo Executivo

| Nível | Contagem |
|-------|----------|
| 🔴 Crítico | 0 |
| 🟠 Alto | 1 |
| 🟡 Médio | 3 |
| 🟢 Baixo | 4 |
| ✅ Boas práticas identificadas | 3 |

Nenhuma vulnerabilidade crítica foi encontrada. Não há senhas, chaves de API ou tokens hardcoded. O principal risco está no **suprimento de dependências** (download e execução de código remoto via `torch.hub`) e em práticas de código que afetam robustez e automação.

---

## 2. Achados por Severidade

### 🟠 ALTO — Supply chain: torch.hub.load com trust_repo=True

**Arquivos afetados:**
- `scripts/semana3/depth_baseline.py` (linhas 58, 62-63)
- `scripts/semana4/mapa_25d.py` (linhas 284, 287)
- `scripts/semana2/yolo_midas_juntos.py` (linhas 51, 54)

**Descrição:**
`torch.hub.load("intel-isl/MiDaS", model_name, trust_repo=True)` baixa e executa código do repositório GitHub `intel-isl/MiDaS` em tempo de execução. Com `trust_repo=True`, não há verificação de integridade (sem hash/commit pinado). Se o repositório remoto for comprometido, código malicioso é executado no contexto do projeto.

**Impacto:** Execução remota de código (RCE) via supply chain comprometido.

**Recomendação:**
- Baixar os pesos do MiDaS previamente e usar arquivos locais em vez de `torch.hub.load`.
- Se usar `torch.hub`, pinar um commit SHA específico do repositório e verificar checksums.
- Considerar `trust_repo=False` quando possível.

---

### 🟡 MÉDIO — Monkey-patching global de builtins.input

**Arquivo afetado:** `scripts/semana2/yolo_midas_juntos.py` (linhas 71-73)

```python
_orig_input = builtins.input
builtins.input = lambda prompt="": "y"
```

**Descrição:** O script substitui globalmente a função `input()` do Python para responder automaticamente "y" ao prompt de confiança do `torch.hub`. Isso:
- Afeta todo o processo, incluindo código importado posteriormente.
- Não restaura o `input()` original após o uso.
- Quebra automação e testes que dependem de `input()`.
- É um efeito colateral oculto e difícil de rastrear.

**Recomendação:** Remover o monkey-patching global. Usar uma variável de ambiente ou argumento para bypassar o prompt, ou wrapper local ao redor da chamada do `torch.hub`.

---

### 🟡 MÉDIO — Ausência de .gitignore

**Descrição:** Não existe arquivo `.gitignore` na raiz do projeto.

**Riscos:**
- `.venv/` pode ser commitado acidentalmente (contém pacotes instalados, possivelmente com metadados sensíveis).
- Pesos de modelo `.pt` (ex: `yolo11n.pt`, ~5 MB) podem ser commitados no repositório.
- `__pycache__/` e arquivos `.pyc` podem ser versionados.
- Logs locais em `data/logs/` podem conter dados capturados pela câmera (mesmo que sejam apenas métricas, é bom evitar).

**Recomendação:** Criar `.gitignore` com entradas para:
```
.venv/
__pycache__/
*.pyc
*.pyo
*.pt
*.weights
data/logs/*.csv
data/logs/*.json
.pytest_cache/
.egg-info/
```

---

### 🟡 MÉDIO — subprocess.Popen com PowerShell e texto de alerta embutido

**Arquivo afetado:** `scripts/semana4/mapa_25d.py` (linhas 118-127, função `speak()`)

```python
ps = (
    "Add-Type -AssemblyName System.Speech; "
    f"(New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak({json.dumps(text)})"
)
subprocess.Popen(
    ["powershell", "-NoProfile", "-Command", ps],
    ...
)
```

**Descrição:** O texto do alerta (vindo de detecções YOLO) é embutido em um comando PowerShell via `json.dumps()`. Embora `json.dumps()` forneça algum escape, embutir conteúdo dinâmico em um shell ainda é arriscado se o texto contiver caracteres especiais de PowerShell.

**Recomendação:** Usar `pyttsx3` como mecanismo principal (já tentado no bloco `try`) e evitar o fallback PowerShell, ou sanitizar estritamente o texto antes de embutir no comando.

---

### 🟢 BAIXO — Validação insuficiente do parâmetro --camera

**Arquivos afetados:** Todos os scripts de `scripts/semana*/` (capture_baseline.py, detect_baseline.py, depth_baseline.py, mapa_25d.py, yolo_midas_juntos.py, yolo_predict_guarded.py)

**Descrição:** O parâmetro `--camera` aceita qualquer inteiro sem validação. Um índice negativo ou excessivamente grande pode causar comportamento inesperado ao abrir `cv2.VideoCapture`. Além disso, `cv2.CAP_DSHOW` é específico do Windows.

**Recomendação:** Validar que `--camera >= 0` e considerar backends multiplataforma.

---

### 🟢 BAIXO — Path traversal em --log-dir

**Arquivos afetados:** Todos os scripts que aceitam `--log-dir`

**Descrição:** O parâmetro `--log-dir` aceita qualquer caminho sem validação. Um usuário malicioso poderia direcionar logs para locais inesperados do sistema (impacto limitado, já que é uma ferramenta local).

**Recomendação:** Validar que o caminho de log está dentro do diretório do projeto ou é um caminho absoluto esperado.

---

### 🟢 BAIXO — Dependência de ctypes.windll.user32.MessageBoxW (Windows-only)

**Arquivo afetado:** `src/oculos_assistivos/capture/permission.py`

**Descrição:** O pop-up de permissão usa API do Windows (`MessageBoxW`). Já foi mitigado com a variável de ambiente `OCULOS_SKIP_PERMISSION` (adicionada recentemente), o que permite execução headless/CI.

**Status:** Mitigado parcialmente. A variável de ambiente resolve o bloqueio em automação, mas o código ainda é específico do Windows.

**Recomendação:** Manter o suporte a `OCULOS_SKIP_PERMISSION` e considerar abstrair o mecanismo de permissão para ser multiplataforma.

---

### 🟢 BAIXO — TTS speak() com falha silenciosa

**Arquivo afetado:** `scripts/semana4/mapa_25d.py` (linhas 104-129)

**Descrição:** A função `speak()` captura exceções genericamente (`except Exception: pass`). Se o TTS falhar, não há log nem notificação. Isso não é uma vulnerabilidade de segurança, mas uma lacuna de observabilidade.

**Recomendação:** Adicionar log de aviso quando o TTS falhar, para facilitar debug em produção.

---

## 3. O Que Está Bem (Boas Práticas)

| Item | Detalhe |
|------|---------|
| Nenhum segredo hardcoded | Não foram encontradas senhas, API keys, tokens ou credenciais em nenhum arquivo `.py`. |
| Dependências com versão fixa | `pyproject.toml` pina versões específicas (opencv-python==4.10.0.84, numpy==1.26.4, pytest==8.2.0, etc.), evitando atualizações silenciosas que poderiam introduzir vulnerabilidades. |
| subprocess sem shell=True | `benchmark_fps.py` e `yolo_predict_guarded.py` usam `subprocess.run` com lista de argumentos (não `shell=True`), prevenindo injeção de comando. |
| Validação de enums em SpatialEvent | `events.py` valida `zone` e `severity` contra tuplas de valores permitidos (`__post_init__`). |
| Validação de calibração | `obstacles.py` valida que `raw_depth > 0` e `known_distance_m > 0` antes de calibrar. |
| Variável OCULOS_SKIP_PERMISSION | `permission.py` já suporta `OCULOS_SKIP_PERMISSION` para pular o pop-way em automação (adicionado recentemente). |

---

## 4. Recomendação de Ações (por prioridade)

| Prioridade | Ação | Arquivo(s) |
|------------|------|------------|
| 1 | Remover monkey-patching de `builtins.input`; usar alternativa local | `scripts/semana2/yolo_midas_juntos.py` |
| 2 | Criar `.gitignore` para evitar commit de `.venv`, `.pt`, logs, cache | Raiz do projeto |
| 3 | Avaliar substituir `torch.hub.load` por download prévio de modelos com checksum | `depth_baseline.py`, `mapa_25d.py`, `yolo_midas_juntos.py` |
| 4 | Sanitizar ou evitar texto dinâmico em comando PowerShell do TTS | `mapa_25d.py` (função `speak`) |
| 5 | Adicionar validação de `--camera >= 0` em todos os scripts | Todos os `scripts/semana*/` |
| 6 | Adicionar log quando TTS falhar silenciosamente | `mapa_25d.py` |

---

## 5. Status dos Testes de Regressão

Executado em paralelo com esta análise:

```
.venv/Scripts/python.exe -m pytest src/oculos_assistivos/tests scripts -v --tb=short
```

Resultado: **60 passed, 1 skipped in 26.66s**

- Subiu de 33 para 60 testes (o omp adicionou testes do módulo espacial: `test_spatial.py`).
- O 1 skip é `test_model_weights_present` (pesos YOLO não pré-baixados — esperado).
- Nenhuma falha de regressão detectada.

---

## 6. Arquivos de Monitoramento Criados

| Arquivo | Função |
|---------|--------|
| `monitoramento/snapshot_atual.json` | Baseline de 56 arquivos (caminho, tamanho, hash SHA-256) |
| `monitoramento/snapshot.py` | Gera novo snapshot para comparação |
| `monitoramento/compare_snapshots.py` | Compara dois snapshots e reporta diferenças |
| `monitoramento/relatorio_falhas_correcoes.md` | Relatório de falhas funcionais anteriores |
| `monitoramento/relatorio_seguranca.md` | Este relatório |

Para verificar se o omp fez alterações após este relatório:
```bash
python monitoramento/snapshot.py
python monitoramento/compare_snapshots.py monitoramento/snapshot_atual.json monitoramento/snapshot_novo.json
```

---