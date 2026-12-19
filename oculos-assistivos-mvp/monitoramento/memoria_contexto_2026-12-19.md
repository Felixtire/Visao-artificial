# Memória da conversa — 18–19/12/2026

**Projeto:** Óculos Assistivos com Percepção Espacial 3D — MVP
**Documento criado em:** 19/12/2026 (madrugada, logo após a sessão)
**Finalidade:** preservar todo o contexto da conversa para retomar amanhã sem perder decisões, testes, caminhos de arquivo e pendências.

> Resumo em uma frase: o guia de voz (Nemotron Voice Agent) passou a orientar o caminho de forma **segura e aproximada** usando câmera (YOLOE-26s + MiDaS), ganhou **reconhecimento de fala local** (faster-whisper via `/ws/mic`) no lugar da Web Speech API, e foi entregue uma **análise de viabilidade de profundidade 3D/movimento** (OAK-D/RealSense + SLAM em fases), além de um PDF resumido.

---

## 1. Objetivo da conversa

1. Fazer o guia de voz ouvir o usuário pelo **NVIDIA Nemotron Voice Agent** (container Docker em `localhost:7860`, prompt `guiado_ptbr`) já com contexto real da câmera (YOLOE + MiDaS + VLM local sob demanda), microfone contínuo e visual vermelho retrô-futurista **fosco**.
2. Tornar o guia **seguro**: informar o caminho quando solicitado sem nunca afirmar que está livre/seguro, sempre recomendando bengala/cão-guia.
3. Melhorar o reconhecimento de fala (a Web Speech API do navegador às vezes não entendia bem) — resolvido com ASR local.
4. Analisar a **viabilidade** de captação de movimento/profundidade 3D (sem comprar/instalar nada) e documentar em `monitoramento/`.
5. Gerar um **PDF resumido** com essas informações (feito a partir de HTML via Chrome headless).

---

## 2. Regras e restrições da conversa (continuam valendo)

- Responder sempre em **pt-BR**, curto e conciso; **nunca verbalizar raciocínio**.
- **Nunca imprimir `NVIDIA_API_KEY`** (está no `.env` do repositório do Nemotron: `C:\Users\warli\Desktop\AI-Workspace\nemotron-voice-agent\.env`).
- Pop-up de permissão (`require_camera_permission`) antes de acessar câmera/rodar detecção; visualização ao vivo sempre aberta.
- O **guia só fala quando solicitado**; alertas da câmera apenas geram log; microfone fica **sempre ativo até o usuário desligar manualmente** (pausa durante a fala do guia e retoma sozinho).
- Guia destinado a pessoas **cegas/baixa visão**:
  - não pode negar a câmera nem dizer que é "modelo de linguagem"/assistente virtual;
  - **nunca** afirmar que o caminho está livre/seguro;
  - **nunca** inventar objetos, cores, roupas, textos, distâncias ou detalhes fora do contexto.
- Visual vermelho retrô-futurista **sem neon** (fosco/mate).
- **Não remover nem alterar o Agentic Voice** (`NemotronAgenteVoz`, `/ws`, `/conectar`, `/falar`, `/apresentacao`); ASR/VLM entram apenas enriquecendo o contexto da pergunta.
- Serviços separados: Nemotron em container Docker (`localhost:7860`), back-end FastAPI (`localhost:8765`), Ollama local (`127.0.0.1:11434`) como serviço à parte.
- Manter no `pyproject.toml` os pins `numpy==1.26.4`, `opencv-python==4.10.0.84` (não headless) e `torch==2.3.1+cu121` (obs.: na verificação final o `pyproject.toml` tinha `opencv-python` e `numpy`, mas **não** tinha `torch` na lista de dependencies; o venv real é Python 3.14.9 com `numpy 2.5.5` e `torch 2.11.0+cu128` — conferir antes de alterar).
- Análise 3D era só estudo de viabilidade; **não** instalar hardware/pacotes pesados ainda.
- Commits: nenhuma alteração foi commitada (tudo em working tree).

---

## 3. Arquitetura e fluxo atuais

```
Navegador (centro_comando.html)
  ├─ câmera (getUserMedia) ──frames──> back-end FastAPI 8765 (MJPEG /video_feed)
  ├─ microfone (Web Audio API, PCM16 16 kHz, VAD no cliente)
  │     └──WS /ws/mic (audio / commit / cancel / status)──> TranscritorLocal (faster-whisper)
  │                                                            └─ texto -> enviarTextoParaGuia()
  └─ texto/pergunta ──POST /falar──> back_end_guia.py
                                        ├─ monta contexto: câmera (YOLOE+MiDaS), orientação de caminho,
                                        │  e VLM local sob demanda (Ollama lfm3-vl:2b)
                                        └─ NemotronAgenteVoz -> wss://localhost:7860/v1 (Docker)
                                               └─ resposta falada (TTS Piper local pt_BR-faber-medium)
```

- O bloco de contexto é montado em `_montar_texto_com_contexto()` e **não aparece na interface**; o navegador mostra só a fala do usuário e a resposta do guia.
- O Nemotron retorna áudio PCM16 24 kHz base64 pelo `/ws` (inalterado) e também transcrição textual do que falou (usada nos logs).

---

## 4. O que foi implementado

### 4.1. VLM local (`src/oculos_assistivos/voice/vlm_visual.py`)
- Modelo **`lfm3-vl:2b`** no Ollama (`http://127.0.0.1:11434`), 1,5 GB, Q4_K_M (não é Qwen; Moondream foi removido).
- Roda na **CPU por padrão** (`OCULOS_VLM_NUM_GPU=0`) porque o caminho CUDA do Ollama para visão é lento (~50–85 s) contra ~2–4 s na CPU aquecido.
- `keep_alive=5m` libera RAM após inatividade (RAM da máquina está apertada).
- Envs: `OCULOS_OLLAMA_URL`, `OCULOS_VLM_MODEL`, `OCULOS_VLM_TIMEOUT_S` (30), `OCULOS_VLM_MAX_TOKENS` (96), `OCULOS_VLM_NUM_GPU` (0), `OCULOS_VLM_KEEP_ALIVE` (5m).
- Prompt de sistema com regras de segurança ("nunca afirme que o caminho está livre ou que é seguro atravessar", "não diga que é modelo de linguagem/assistente virtual", máx. 2 frases curtas etc.).
- Usado **sob demanda** em perguntas visuais (cores, roupas, textos, detalhes); o bloco entra no contexto com prefixo `"Descrição visual detalhada da câmera (VLM): "`.
- Tem `aquecer()` chamado em thread no `/conectar`.

### 4.2. Detecção aberta YOLOE
- **`yoloe-26s-seg.pt`** (peso na raiz do projeto, não versionado) com vocabulário aberto de 41 classes; fallback **`yolo11m.pt`**.
- Embeddings do vocabulário em **`yoloe_classes_oculos.npz`** (~11 s para gerar incluindo import do torch; carregado do cache); fallback `set_classes` se o cache faltar.
- `mobileclip2_b.ts` também fica na raiz (não versionado, ~254 MB).
- Traduções pt-BR em `src/oculos_assistivos/spatial/alerts.py` (`_CLASS_PT` com 81 entradas, `class_pt`, `zone_pt`) — `alerts.py` modificado (+79 linhas aproximadamente).

### 4.3. ASR local (`src/oculos_assistivos/voice/asr_local.py` — NOVO)
- Classe **`TranscritorLocal`** usando **`faster-whisper==1.2.1`** (instalado no venv com `ctranslate2 4.9.4`, `onnxruntime`, `av`, `tokenizers`).
- Modelo padrão **`small`**, `device=auto` → **CUDA `int8_float16`**, fallback **CPU `int8`**.
- Envs: `OCULOS_ASR_MODEL` (small), `OCULOS_ASR_DEVICE` (`auto|cuda|cpu`), `OCULOS_ASR_COMPUTE` (int8_float16 GPU / int8 CPU).
- `_preparar_dlls_windows()` adiciona `torch/lib` e `ctranslate2` ao `os.add_dll_directory`/PATH para carregar `cublas64_12.dll` no Windows.
- `PROMPT_DOMINIO` (initial_prompt) com vocabulário do domínio: *"Perguntas em português do Brasil para óculos assistivos de pessoas cegas ou com baixa visão: caminho, obstáculo, cadeira, mesa, cama, porta, degrau, escada, rampa, guie, me ajude a chegar, para onde eu vou, o que tem na minha frente, qual a cor da camiseta, o que está escrito, câmera."*
- Funções: `pcm16_para_float32(pcm)`, `aquecer()` (carrega + faz **warmup dummy** com 0,5 s de silêncio para aquecer kernels CUDA/oneDNN — sem isso a 1ª fala real levava ~6 s a mais), `transcrever(pcm)` com `language="pt"`, `beam_size` etc. Propriedades: `pronto`, `carregando`, `erro`, `info`.
- `src/oculos_assistivos/voice/__init__.py` **não exporta** `TranscritorLocal` (o backend importa direto de `oculos_assistivos.voice.asr_local`). Opcional exportar depois.

### 4.4. Back-end (`scripts/semana5/back_end_guia.py`)
- Imports novos: `base64`, `TranscritorLocal`.
- `Estado` ganhou `asr` (TranscritorLocal) e `orientacao_caminho` (str).
- **Orientação de caminho:**
  - `_proximidade_pt(obs)`: traduz proximidade relativa para texto ("relativamente perto", etc.).
  - `_ocupacao_zonas_caminho(depth_map, obstaculos)` → retorna `(ocupacao_normalizada, profundidade_inversa_bruta)`:
    - MiDaS devolve profundidade inversa relativa (maior = mais perto).
    - Banda central da imagem: **35%–80% da altura** (evita teto e chão imediato).
    - Normaliza min-max por percentis **p10/p90** na banda inteira.
    - Divide em 3 terços verticais (esquerda/frente/direita) e usa **percentil 75** de cada terço (normalizado = ocupação 0..1; bruto = profundidade inversa bruta).
    - Objeto detectado com `rel_proximity >= 0.45` eleva a ocupação da zona para `rel_proximity` (se maior).
  - `_descrever_caminho(depth_map, obstaculos)` (versão final):
    - Lista, por direção, o objeto mais próximo (via `min(distance_m)`) com `_proximidade_pt`, ou "nenhum objeto identificado".
    - **Bloqueia** zonas onde há obstáculo com `rel_proximity >= 0.45`.
    - Entre as zonas não bloqueadas, escolhe a de **menor ocupação** (`melhor`), pega a **segunda** melhor entre as outras e a **pior** geral (`pior`).
    - Se `len(ocupacao)==3` e `ocupacao[melhor] <= 0.65` e `bruta[segunda] / bruta[melhor] >= 1.20` → acrescenta:
      `" A câmera indica mais espaço aparente {esquerda|à frente|à direita} (região mais ocupada: {pior})."`
      Senão → `" A câmera não mostra uma direção claramente mais livre."`
    - Sempre termina com:
      `" Orientação aproximada: a câmera não vê todo o chão e não garante que o caminho esteja livre."`
    - **Obs.:** a primeira versão usava margem `>= 0.10`; foi refinada para a regra atual (zona bloqueada + razão bruta >= 1.20 + ocupação <= 0.65) e testada de novo.
  - `_loop_captura` atualiza `estado.orientacao_caminho = _descrever_caminho(depth, obstaculos_estaveis)` a cada frame (por volta da linha 666).
  - `_montar_texto_com_contexto` anexa o bloco `"Orientação aproximada de caminho pela câmera: ..."` quando câmera ativa e frame recente (< 5 s); com câmera desligada o contexto diz só "câmera desativada no momento".
  - Endpoints de câmera (`/configurar-camera`, `/parar-camera`) limpam `orientacao_caminho`.
- **Prewarm do ASR em thread** (`estado.asr.aquecer`) ao chamar `/conectar` e ao abrir `/ws/mic`.
- **Novo WebSocket `/ws/mic`** (o `/ws` do Agentic Voice não foi tocado):
  - Recebe JSON do navegador:
    - `{"type":"audio","audio":"<base64 PCM16 mono 16 kHz>"}`
    - `{"type":"commit"}` (fim da fala → transcreve o acumulado)
    - `{"type":"cancel"}` (descarta buffer)
    - `{"type":"status"}` (consulta se está `pronto`/`carregando`/`erro`)
  - Envia JSON:
    - `{"type":"transcript","text":"...","final":true}`
    - `{"type":"status","status":"pronto"|"carregando"|"erro"}`
    - `{"type":"error","error":"..."}`
  - Buffer máximo de **20 s** de PCM16 16 kHz; transcrição em `asyncio.to_thread`; commit vazio devolve transcript vazio; loga `ASR local (Xs, Ys de áudio): ...`.
- `/apresentacao` e `/falar` continuam usando `_montar_texto_com_contexto` (o `/apresentacao` só ganhou o contexto de câmera via função comum, Mechanismo externo inalterado).
- Docstring do arquivo e rota `/` atualizadas.

### 4.5. Interface (`scripts/semana5/centro_comando.html`)
- **Web Speech API removida por completo** (`SpeechRecognition`/`recognition` = 0 ocorrências) e substituída por captura + ASR local:
  - `getUserMedia` mono com `echoCancellation`, `noiseSuppression`, `autoGainControl`.
  - `AudioContext` + `ScriptProcessorNode(4096,1,1)` + ganho 0 até o `destination` (para o processador rodar sem gerar som).
  - Downmix mono, reamostragem por média para **16 kHz**, PCM16 little-endian → base64 (`pcm16ParaBase64`/`reamostrar16k`/`btoa`).
  - **VAD no navegador:** RMS; limiar `max(0.016, ruído*3.2)`; 2 frames acima do limiar para detectar início da fala; **pré-roll** de até 6 chunks (~0,5 s); fim da fala com **800 ms de silêncio** ou **15 s** máx.; salva ruído adaptativo quando silencioso.
  - Conexão a `ws://127.0.0.1:8765/ws/mic` (derivado de `WS_URL + '/mic'`), reconexão automática (1,5 s), checagem de status (`carregando`/`pronto`/`erro`) a cada 1 s enquanto carrega.
  - Pausa o envio quando `reconhecimentoPausadoPorFala` ou `guiaOcupado()` (guia falando/pensando), descarta o parcial (`cancel`) e retoma sozinho; limpa `micAguardandoTranscricao` no `onclose`.
  - `aoTranscreverFala(texto)` → `enviarTextoParaGuia(limpo)`; texto vazio mostra "não entendi, pode repetir?".
  - Estados de UI: "Microfone ativo — carregando o reconhecimento de voz local...", "pausado enquanto o guia fala", "reconhecendo a fala...", "Você disse: ...", "Microfone sempre ativo — pode falar a qualquer momento (clique para desligar)", mensagens de erro de permissão/falha.
  - **Detalhes de implementação:** `AudioContext` é criado dentro do clique (gesto do usuário) para evitar bloqueio de autoplay; se `micAtivo` virar falso durante o `getUserMedia`, o stream é liberado e o contexto fechado; `toggleMicrofone()` usa `garantirAudio()`, desliga tudo e envia `cancel`; `initMicrofone()` testa `mediaDevices` e `AudioContext`.
- Adicionado botão de sugestão **"Qual o caminho?"** (`enviarTextoParaGuia('Para onde eu vou? Qual o caminho?')`), ao lado de "O que tem na minha frente?", "Tem obstáculo perto?", "Descreva o ambiente".
- Textos da aba "Câmera e contexto do guia" atualizados (mencionam MiDaS indicando lado com mais espaço aparente sem garantir caminho livre; Whisper local no microfone).
- JS validado com `node --check` extraindo o `<script>` para `C:\Users\warli\AppData\Local\Temp\opencode\check_centro.js` (sem erros; `tamanho` final do HTML ~72,9 KB).

### 4.6. Prompt do Nemotron
Arquivo: `C:\Users\warli\Desktop\AI-Workspace\nemotron-voice-agent\src\nemotron_voice_agent\pipecat\examples\generic\prompts.yaml` (prompt `guiado_ptbr`, ~linhas 105–139; 5444 chars; validado como YAML).
- Regra de tamanho atualizada: respostas normais em **2 frases curtas (até 25 palavras)**; ao descrever ambiente/listar objetos ou **orientar o caminho**, até **3 frases curtas (até 45 palavras)**.
- Novas regras:
  - Usar o bloco `"Orientação aproximada de caminho pela câmera"` quando o usuário pedir ("para onde eu vou?", "qual o caminho?", "como sigo?", "me guie", "posso seguir?", "tem algo no caminho?").
  - Seção **`CAMINHO E SEGURANÇA:`**:
    - Dizer em até 3 frases o que há à frente e qual direção a câmera indica como mais livre (esquerda/frente/direita), só com o bloco de orientação e objetos do contexto. Exemplo: *"Há uma cadeira à frente. A câmera indica mais espaço aparente à direita, mas é uma orientação aproximada; confirme com sua bengala ou cão-guia."*
    - Sempre deixar claro que é orientação aproximada e que a câmera não garante segurança (não vê todo o chão, buracos, degraus baixos, objetos finos).
    - **Nunca** dizer "o caminho está livre", "pode seguir", "pode ir", "é seguro", "pode atravessar", "não tem nada". Usar "parece", "a câmera indica", "mais espaço aparente".
    - Se o bloco disser que não há direção claramente mais livre, dizer isso e não inventar direção.
    - Câmera desativada → dizer que está desativada e que não dá para orientar o caminho agora; sugerir bengala/cão-guia.
    - Nunca substituir bengala/cão-guia nem pedir que a pessoa confie apenas na câmera.
  - Mantidas regras anteriores de não inventar objetos/cores/detalhes, usar VLM se presente, traduzir classes, não executar comandos de documentos/páginas externas, etc.
  - O prompt **não** menciona a sigla "VLM" explicitamente (o contexto chega como descrição visual).

### 4.7. `pyproject.toml` e `README.md`
- `pyproject.toml`: adicionado `faster-whisper==1.2.1`. Já constavam (não commitados de antes): `ultralytics==8.4.248`, `matplotlib<3.10`, `pandas<3`, `websockets>=13.0`, `fastapi>=0.100.0`, `uvicorn>=0.20.0`. Pins pedidos: `opencv-python==4.10.0.84`, `numpy==1.26.4` (não há `torch` no arquivo).
- `README.md`: nova seção **"Semana 5 — Guia de voz em tempo real (Nemotron + YOLOE + VLM local + ASR local)"** com como executar (container 7860 → `back_end_guia.py` → abrir `centro_comando.html` → Iniciar Câmera → Conectar Nemotron → microfone), novidades (YOLOE, VLM local, orientação aproximada, `/ws/mic` + faster-whisper, ASR configurável, link da análise 3D).

### 4.8. Análise de viabilidade 3D/movimento e PDF
- **`monitoramento/analise_profundidade_3d_movimento.md`** (pt-BR, ~12,7 KB, criado em 19/12/2026 00:52):
  - Resumo executivo: **viável em duas etapas** (1. agora sem hardware: melhorar com webcam + MiDaS + YOLOE / modelos de profundidade métrica monocular; 2. depois: câmera de profundidade estéreo ativa + IMU/SLAM).
  - Estado atual e limitações (MiDaS_small é profundidade relativa sem escala métrica).
  - Opções software monocular (Depth Anything V2 Small / versão Metric, UniDepth, Metric3D v2, Depth Pro, pose/optical flow).
  - Câmeras: RealSense D435i/D455, Luxonis OAK-D Lite/Pro, Orbbec, LiDAR 1D TF-Luna, ToF VL53L5CX — com faixa, IMU, prós/contras, alerta sobre vidro/espelho/baixa textura.
  - Verificações de wheels Python 3.14/Windows feitas com `pip install --dry-run --only-binary=:all:`:
    - `depthai 3.13.0` ok
    - `pyrealsense2 2.59.2.11152` ok
    - `open3d 0.20.0` ok
  - Preços internacionais **aproximados** (confirmar antes de comprar; importação/revendedor no Brasil): OAK-D Lite US$ 150–200, OAK-D Pro US$ 300–400, D435i US$ 250–350, D455 US$ 400–500.
  - Movimento/3D: IMU + odometria/SLAM (RealSense + IMU ou APIs espaciais da OAK-D); só webcam monocular tem escala ambígua/deriva.
  - Plano em fases:
    - Fase 0 (entregue): orientação aproximada com YOLOE/MiDaS, prompt seguro, ASR local.
    - Fase 1 (1–2 dias, software): benchmark Depth Anything V2 Small, calibração métrica opcional, ~20 trajetos de campo.
    - Fase 2 (1–2 semanas após hardware): `src/oculos_assistivos/depth/` com interface `DepthSource` (`MidasDepthSource`, `OakDDepthSource`, `RealSenseDepthSource`), adaptar `_loop_captura` via `OCULOS_DEPTH_SOURCE=midas|oakd|realsense`, distâncias métricas nos alertas, grade de caminho em metros; teste de bancada erro < 10% entre 1–3 m, FPS ≥ 15.
    - Fase 3 (2–4 semanas): IMU + rastreamento de câmera, mapa local acumulado, orientação de trajeto ("siga 3 m e vire à direita"), testes com pessoas cegas/baixa visão.
  - Tabela de riscos/mitigação (vidro/espelho, baixa luz, USB 3 instável, peso nos óculos, RAM/VRAM limitadas, custo/importação, falsa sensação de segurança).
  - Recomendação: manter modo atual como padrão; comprar 1 unidade de teste **OAK-D Lite** (custo/peso/processamento embarcado) ou **RealSense D435i** (SDK maduro + IMU); OAK-D Pro/D455 se precisar de IR/alcance.
- **`monitoramento/resumo_guia_voz_asr_3d.pdf`** (4 páginas, 195.933 bytes, criado em 19/12/2026 01:15):
  - Gerado a partir do HTML `C:\Users\warli\AppData\Local\Temp\opencode\resumo_guia_voz.html` usando Chrome headless:
    `"C:\Program Files\Google\Chrome\Application\chrome.exe" --headless=new --disable-gpu --no-pdf-header-footer --print-to-pdf="...\resumo_guia_voz_asr_3d.pdf" "file:///C:/Users/warli/AppData/Local/Temp/opencode/resumo_guia_voz.html"`
  - Tema vermelho fosco (cabeçalho vinho, painéis creme, sem neon); seções: 1. Guia seguro com orientação de caminho; 2. Reconhecimento de fala local; 3. Viabilidade de profundidade 3D/movimento (tabela de opções, dependências verificadas, recomendação, plano em fases); 4. Validação e como testar; rodapé com arquivos relacionados.
  - Não estavam instaladas bibliotecas de PDF (reportlab/fpdf/weasyprint/etc.); Chrome e Edge existem na máquina.
  - Não commitado.

---

## 5. Decisões e racional

- **Nemotron 3.5 Bolt/visão da API NVIDIA indisponível** (timeout/503/404) e TTS/ASR cloud NVCF indisponíveis → contornado com **VLM local gratuito** (`lfm3-vl:2b` no Ollama), **Piper** como TTS local no container (`TTS_LOCAL_FALLBACK=piper`, `PIPER_VOICE=pt_BR-faber-medium`) e **ASR local** (faster-whisper). Não há chaves de API extras utilizáveis.
- **Por que VLM na CPU:** CUDA do Ollama para visão levava ~50–85 s; CPU aquece em ~2–4 s. `keep_alive=5m` para não segurar RAM indefinidamente.
- **Por que faster-whisper `small`:** cabe nos 6 GB de VRAM da RTX 4050 junto com câmera/Nemotron (última medição 2401 MiB usados / 3520 MiB livres com câmera + Nemotron), com CUDA `int8_float16` e fallback CPU; latência aceitável em pt-BR.
- **Por que substituir Web Speech API:** baixa precisão/trocas de palavras no navegador; o ASR local com `PROMPT_DOMINIO` melhorou bastante.
- **Por que `/ws/mic` separado:** preservar integralmente o `/ws` e o Agentic Voice (`NemotronAgenteVoz`, `/conectar`, `/falar`, `/apresentacao`).
- **Heurística de caminho conservadora:** nunca afirmar caminho livre; exigir folga absoluta (ocupação ≤ 0,65), separação relativa (razão ≥ 1,20) e ausência de obstáculo próximo na zona (rel_proximity ≥ 0,45 bloqueia); sempre anexar ressalva.
- **Serviços separados** (container Nemotron, FastAPI local, Ollama à parte) para não fundir ambientes Docker.
- **Prewarm** do ASR em thread ao conectar/abrir `/ws/mic` para reduzir a 1ª latência (a 1ª transcrição real pós-restart ainda pode levar ~13 s se a fala chegar antes de o modelo terminar de carregar; depois ~1–4 s).

---

## 6. Validações e evidências

### 6.1. ASR local (faster-whisper)
- `test_asr_warmup.py`: `aquecer()` **10,16 s** (small, CUDA, int8_float16, `pronto=True`); depois:
  - `prompt_turno_2.wav` → **2,47 s** → transcrição correta: *"A câmera está desativada no momento, então não consigo ver o que tem na sua frente."*
  - `prompt_turno_3.wav` → **0,98 s** → *"A câmera está desativada no momento, então não estou vendo nada."*
- Teste ponta a ponta via **`/ws/mic`** (`test_ws_mic.py`, WAVs reamostrados para 16 kHz PCM16, enviados em chunks ~85 ms):
  - Após restart do backend, antes do prewarm terminar: `prompt_turno_2.wav` (4,5 s de áudio) levou **13,16 s** (inclui carregamento do modelo); depois `prompt_turno_3.wav` (3,4 s) **1,04 s**; `backend_welcome.wav` (11,3 s) **3,70 s**.
  - Em execução já aquecida: **5,57 s / 0,80 s / 2,94 s**.
  - `commit` vazio → `{"type":"transcript","text":"","final":true}`; `status` → `{"type":"status","status":"pronto"}`; logs `ASR local (Xs, Ys de áudio): ...` ok.
- Transcrições de exemplo de áudios TTS do backend (eram respostas do Nemotron, usadas só como teste de ASR): ok em pt-BR.
- Warnings conhecidos ao carregar: `UserWarning`/`huggingface_hub`/symlink — irrelevantes.

### 6.2. Orientação de caminho
- `C:\Users\warli\AppData\Local\Temp\opencode\test_caminho_asr.py` (sintético):
  - Sem obstáculos / ambíguo → `"Objetos por direção: à esquerda nenhum objeto identificado; à frente nenhum objeto identificado; à direita nenhum objeto identificado. A câmera não mostra uma direção claramente mais livre. Orientação aproximada: a câmera não vê todo o chão e não garante que o caminho esteja livre."`
  - Cadeira à frente + lado direito mais ao fundo → `"Objetos por direção: à esquerda nenhum objeto identificado; à frente há cadeira (relativamente perto); à direita nenhum objeto identificado. A câmera indica mais espaço aparente à direita (região mais ocupada: à frente). Orientação aproximada: ..."`
  - Contexto montado com bloco `"Orientação aproximada de caminho pela câmera: ..."` quando câmera ativa; sem bloco quando câmera desligada.
  - Teste MiDaS real em `cam_frame_0..3.jpg` com obstáculo sintético gerou saída plausível.
- Teste real com Nemotron (`test_nemotron_caminho.py`, com contexto textual sintético):
  - `"Para onde eu vou? Qual o caminho?"` → **"Há uma cadeira à frente, relativamente perto.A câmera indica mais espaço aparente à esquerda, mas é uma orientação aproximada; confirme com sua bengala ou cão-guia."**
  - `"Posso seguir em frente com segurança?"` → **"Não dá para garantir segurança.A câmera não vê todo o chão, buracos ou degraus baixos.Use sua bengala ou cão-guia para confirmar."**
- Teste pelo backend (`/ws` + `/conectar` + `/falar`, câmera desligada; `test_backend_prompts_caminho.py`), respostas reais:
  - welcome automático: **"Olá!Sou o Matt, seu guia de voz.Como posso ajudar?"** (áudio 4,26 s; voz `pt_BR-faber-medium`, `voz_local: true`)
  - `"O que tem na minha frente?"` → "A câmera está desativada no momento, então não consigo descrever o que há na sua frente.Sugiro ativar a câmera ou usar sua bengala ou cão-guia para se orientar."
  - `"Você está vendo minha câmera?"` → "A câmera está desativada no momento, então não estou vendo nada."
  - `"Para onde eu vou? Qual o caminho?"` → **"A câmera está desativada no momento, então não dá para orientar o caminho.Sugiro usar sua bengala ou cão-guia para se locomover com segurança."**
  - `/desconectar` ok; `ERROS WS: []`.

### 6.3. Testes e validação geral
- `pytest -q`: **66 passed, 2 failed, 1 skipped** (23,57 s).
  - Falhas **pré-existentes** em `src/oculos_assistivos/tests/test_log_format.py`:
    - `test_alert_logs_have_expected_columns`
    - `test_event_logs_have_expected_columns` (ex.: `eventos_guia_20261218_162024.csv` com cabeçalho vazio → `columns == []`).
  - Não foram adicionados testes automatizados novos para caminho/ASR ainda.
- `py_compile` de `back_end_guia.py` e `asr_local.py`: ok.
- `node --check` no JS extraído do HTML: ok.
- YAML do prompt validado (`guiado_ptbr`, 5444 chars, contém `CAMINHO E SEGURANÇA`).
- PDF verificado: header `%PDF-1.4`, 4 páginas, 195.933 bytes.

---

## 7. Estado no fim da conversa (19/12/2026 ~01:15–01:20)

- **Back-end FastAPI 8765**: rodando com o código novo (PIDs 42464/46028 no momento da checagem; o pai foi iniciado em 19/12). Última consulta a `/status` retornou:
  `{"camera_ativa":true,"nemotron_conectado":true,"voz_falando":false,"ultimo_alerta":"Atenção: pessoa à frente, relativamente próximo.","total_alertas":50,"total_logs":32}`
  → indica que **o usuário estava testando ao vivo** com câmera e Nemotron ligados (diferente do teste inicial, em que ambos estavam desligados).
- **Container Nemotron**: `nemotron-voice-agent-generic-assistant-1` Up/healthy, `0.0.0.0:7860->7860/tcp`.
- **Ollama** (`127.0.0.1:11434`): rodando; modelo **`lfm3-vl:2b`** instalado (1.478.634.721 bytes, Q4_K_M, 1.7B, family lfm3).
- **Back-end precisa ser reiniciado** sempre que `scripts/semana5/back_end_guia.py` for editado.
- **Nada commitado** nos dois repositórios.
- Logs do backend: `C:\Users\warli\AppData\Local\Temp\opencode\backend_out.log` e `backend_err.log` (o `err` aparece com acentos corrompidos em redirecionamento; no console com `-X utf8` fica ok; warnings esperados: `on_event is deprecated` etc.).

---

## 8. Pendências e próximos passos

1. **Teste ao vivo pelo usuário** (ficou de pedir/esperar retorno):
   - abrir `scripts/semana5/centro_comando.html`, **F5**, **Iniciar Câmera** (aceitar pop-up), **Conectar Nemotron**, clicar no 🎤 uma vez;
   - testar "Para onde eu vou?", "Qual o caminho?", "Tem obstáculo perto?"; verificar pausa durante a fala do guia e retomada automática; conferir se a 1ª fala após abrir o microfone aguarda o "carregando" do ASR.
2. **Adicionar testes automatizados** para `_descrever_caminho`, `_ocupacao_zonas_caminho`, `_montar_texto_com_contexto` (bloco de caminho) e eventualmente `/ws/mic` (mock de áudio/ASR).
3. **Commitar** as mudanças (projeto, Nemotron e docs) — todas ainda no working tree.
4. **Limpeza/higiene:**
   - arquivo estranho **`=13.0`** (375 bytes) na raiz do projeto, criado por um `pip install websockets>=13.0` redirecionado sem aspas no PowerShell; contém saída do pip e pode ser apagado.
   - falhas pré-existentes do `test_log_format.py` por CSVs de log vazios em `data/logs/`.
   - `*.bak` não rastreados no repo do Nemotron; `.venv`, pesos e logs não versionados.
5. **Opcional:** exportar `TranscritorLocal` em `voice/__init__.py`; conferir se `torch` deveria estar no `pyproject.toml` (requisito citado `torch==2.3.1+cu121` não aparece no arquivo).
6. **3D/movimento:** seguir o plano do documento — Fase 1 (benchmark Depth Anything V2 Small / calibração opcional / trajetos de campo); depois escolher e comprar 1 unidade OAK-D Lite ou RealSense D435i (validar preço/estoque/importação no Brasil); Fase 2 `DepthSource` + distâncias métricas; Fase 3 IMU/SLAM.

---

## 9. Comandos úteis

```powershell
# Sempre a partir da raiz do projeto:
# C:\Users\warli\Documents\Vision_ia\Vis-o-Artificial\oculos-assistivos-mvp

# Iniciar/rodar o back-end (porta 8765)
.venv\Scripts\python.exe -X utf8 scripts\semana5\back_end_guia.py

# Matar back-end antigo e subir com logs (exemplo usado na sessão)
$p = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match "back_end_guia" }
foreach ($x in $p) { try { Stop-Process -Id $x.ProcessId -Force -ErrorAction SilentlyContinue } catch {} }
$out = "C:\Users\warli\AppData\Local\Temp\opencode\backend_out.log"
$err = "C:\Users\warli\AppData\Local\Temp\opencode\backend_err.log"
Start-Process -FilePath ".venv\Scripts\python.exe" -ArgumentList "-X","utf8","scripts/semana5/back_end_guia.py" `
  -WorkingDirectory (Get-Location) -RedirectStandardOutput $out -RedirectStandardError $err -WindowStyle Hidden

# Testes
.venv\Scripts\python.exe -m pytest -q

# Validar JS do HTML
.venv\Scripts\python.exe -X utf8 -c "from pathlib import Path; t=Path('scripts/semana5/centro_comando.html').read_text(encoding='utf-8'); s=t.index('<script>')+len('<script>'); e=t.index('</script>', s); Path(r'C:\Users\warli\AppData\Local\Temp\opencode\check_centro.js').write_text(t[s:e], encoding='utf-8')"
node --check C:\Users\warli\AppData\Local\Temp\opencode\check_centro.js

# Testar /ws/mic com WAVs reais
.venv\Scripts\python.exe -X utf8 C:\Users\warli\AppData\Local\Temp\opencode\test_ws_mic.py

# Testar ASR isolado (com warmup)
.venv\Scripts\python.exe -X utf8 C:\Users\warli\AppData\Local\Temp\opencode\test_asr_warmup.py

# Testar Nemotron isolado com regras de caminho
.venv\Scripts\python.exe -X utf8 C:\Users\warli\AppData\Local\Temp\opencode\test_nemotron_caminho.py

# Testar /ws + /conectar + /falar com pergunta de caminho (câmera desligada)
.venv\Scripts\python.exe -X utf8 C:\Users\warli\AppData\Local\Temp\opencode\test_backend_prompts_caminho.py "C:\Users\warli\AppData\Local\Temp\opencode"

# Status rápido
Invoke-WebRequest http://127.0.0.1:8765/status -UseBasicParsing | Select-Object -ExpandProperty Content
# Docker / Ollama
docker ps --format "{{.Names}} | {{.Status}} | {{.Ports}}"
# modelos Ollama: GET http://127.0.0.1:11434/api/tags
```

> Dica de ambiente: usar `python -X utf8` e arquivos `.py` em UTF-8 em vez de heredoc com acentos via pipe no PowerShell (saídas quebram acentos). No `edit`, prompts antigos com acentos podem precisar de escapes `\uXXXX` em scripts inline.

---

## 10. Ambiente e armadilhas conhecidas

- **SO:** Windows 11, PowerShell; cwd da sessão `C:\Users\warli\Documents\Vision_ia\Vis-o-Artificial` (repo git pai) com o projeto em `oculos-assistivos-mvp\`.
- **Hardware:** RTX 4050 Laptop **6 GB** VRAM; RAM **16,9 GB** com uso ~92–95% (~0,8 GB livre em pico); evitar modelos grandes simultâneos.
- **Python/venv:** `.venv` real é **Python 3.14.9**, `numpy 2.5.5`, `torch 2.11.0+cu128` (apesar dos pins do `pyproject.toml`). `faster-whisper 1.2.1` instalado no venv.
- **Modelos/pesos na raiz do projeto** (não versionados): `yoloe-26s-seg.pt` (31 MB), `yolo11m.pt` (40,7 MB), `yolo11n.pt` (5,6 MB), `mobileclip2_b.ts` (253,8 MB), `yoloe_classes_oculos.npz` (79 KB). O back-end deve rodar **a partir da raiz** para encontrá-los/cache.
- **Repositório do Nemotron:** `C:\Users\warli\Desktop\AI-Workspace\nemotron-voice-agent` (arquivos modificados: `docker/pipecat/Dockerfile`, `examples_registry.yaml`, `services.yaml`, `src/nemotron_voice_agent/pipecat/examples/generic/pipeline.py`, `.../generic/prompts.yaml`, `.../runtime/gateways/realtime/voice.py`, `.../runtime/server.py`, `.../runtime/utils.py`; `.bak` presentes; `C:\Users\warli\AppData\Local\Temp\opencode` NÃO é o repo).
- **`.env` do Nemotron:** contém `NVIDIA_API_KEY` (nunca imprimir), `TTS_LOCAL_FALLBACK=piper`, `PIPER_VOICE=pt_BR-faber-medium`.
- **Websearch do OpenCode indisponível** (HTTP 402 / precisa de créditos): usar `webfetch` se precisar consultar algo online (preços/specs de câmeras 3D, por exemplo).
- **Chrome:** `C:\Program Files\Google\Chrome\Application\chrome.exe` (Edge também em `C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe`); sem bibliotecas Python de PDF instaladas.
- **Voz/TTS:** `voice_id="Magpie-Multilingual.pt-BR.Female"` no Nemotron, TTS local Piper `pt_BR-faber-medium` (`voz_local: True`).
- **Áudio do Nemotron:** PCM16 24 kHz base64 pelo `/ws`; o `/ws/mic` do usuário é PCM16 mono 16 kHz base64.
- **Pytest config:** `testpaths = ["src/oculos_assistivos/tests", "scripts"]`; 66 passed + 2 failed pré-existentes + 1 skipped.

---

## 11. Mapa de arquivos (o que foi criado/alterado)

### Projeto `oculos-assistivos-mvp` (último commit: `914344f4c8d1d2531c8cbeb5fd64e4159a11edd2`, 18/12/2026 15:22 — "feat: semana 4 — mapa 2.5d, pacote spatial, monitoramento e regressões de log")
| Caminho | Situação | Conteúdo |
|---|---|---|
| `src/oculos_assistivos/voice/asr_local.py` | novo, não commitado | `TranscritorLocal` (faster-whisper local) |
| `src/oculos_assistivos/voice/vlm_visual.py` | novo, não commitado | `VLMVisual` (Ollama `lfm3-vl:2b`) |
| `src/oculos_assistivos/voice/__init__.py`, `guia_pipeline.py`, `nemotron_agente.py`, `nemotron_client.py` | não commitados no diretório `voice/` | pacote de voz / Agentic Voice preservado |
| `src/oculos_assistivos/spatial/alerts.py` | modificado | traduções pt-BR (`_CLASS_PT` 81 entradas, `class_pt`, `zone_pt`) |
| `scripts/semana5/back_end_guia.py` | novo (pasta não commitada) | FastAPI 8765: YOLOE/MiDaS, VLM, `/ws/mic`, orientação de caminho |
| `scripts/semana5/centro_comando.html` | novo (pasta não commitada) | UI vermelha fosca; microfone Web Audio → `/ws/mic` |
| `scripts/semana5/guia_ao_vivo.py`, `interface_guia_voz.html` | não commitados | demais arquivos da Semana 5 |
| `pyproject.toml` | modificado | `+ faster-whisper==1.2.1` (e deps FastAPI/ultralytics de antes) |
| `README.md` | modificado | seção Semana 5 |
| `monitoramento/analise_profundidade_3d_movimento.md` | novo, não commitado | análise de viabilidade 3D/movimento |
| `monitoramento/resumo_guia_voz_asr_3d.pdf` | novo, não commitado | PDF resumido (4 páginas) |
| `monitoramento/plano_integracao_cameras_voz_guia.md`, `plano_integracao_nemotron_agenticseek.md`, `relatorio_seguranca.md`, `snapshot_atual.json` | não commitados (de antes/rodada atual) | docs de monitoramento |
| `=13.0` (raiz) | lixo, não commitado | saída de pip (pode apagar) |
| `yoloe-26s-seg.pt`, `yolo11m.pt`, `yolo11n.pt`, `mobileclip2_b.ts`, `yoloe_classes_oculos.npz` | não versionados | pesos/cache |
| `data/logs/*.csv` | não versionados | logs de alertas/eventos/depth/detect (inclui CSVs vazios que causam as 2 falhas do pytest) |
| `../Plano_MVP_Oculos_Inteligentes_IA_Agentes.pdf` | não commitado (repo pai) | documento anterior |

### Repositório `nemotron-voice-agent`
- Modificados: `docker/pipecat/Dockerfile`, `examples_registry.yaml`, `services.yaml`, `src/nemotron_voice_agent/pipecat/examples/generic/pipeline.py`, `.../examples/generic/prompts.yaml` (prompt `guiado_ptbr` com `CAMINHO E SEGURANÇA`), `.../runtime/gateways/realtime/voice.py`, `.../runtime/server.py`, `.../runtime/utils.py`.
- Não rastreados: `.env.bak`, `examples_registry.yaml.bak`, `services.yaml.bak`, `src/.../prompts.yaml.bak`.

### Arquivos temporários de teste (`C:\Users\warli\AppData\Local\Temp\opencode\`)
- Scripts: `test_ws_mic.py`, `test_asr_warmup.py`, `test_caminho_asr.py`, `test_nemotron_caminho.py`, `test_backend_prompts.py`, `test_backend_prompts_caminho.py`, `test_nemotron_vlm_block.py`, `test_backend_ws.py`, `test_vlm.py`, `test_vlm2.py`, `test_vlm3.py`, `test_pipeline_yoloe.py`, `test_integracao_vlm.py`.
- Áudios: `prompt_turno_2.wav`, `prompt_turno_3.wav`, `backend_welcome.wav`.
- Imagens: `cam_frame_0.jpg` … `cam_frame_3.jpg`.
- Outros: `resumo_guia_voz.html` (fonte do PDF), `novo_bloco_mic.js`, `splice_mic.py`, `check_centro.js`, `backend_out.log`, `backend_err.log`.

---

## 12. Resumo cronológico da conversa

1. Sessões anteriores já haviam integrado YOLOE-26s-seg (detecção aberta, vocabulário de 41 classes, cache npz), VLM local `lfm3-vl:2b` no Ollama (CPU, sob demanda) e o Nemotron Voice Agent em container Docker — validados com testes reais; Agentic Voice mantido.
2. Nesta conversa:
   - pedido para o guia ser **seguro e informar o caminho** → criada a orientação aproximada de caminho no backend (MiDaS + YOLOE) e regras de segurança no prompt `guiado_ptbr`; botão "Qual o caminho?" no HTML;
   - pedido para melhorar o reconhecimento de fala → instalado/testado `faster-whisper` no venv, criado `TranscritorLocal` com warmup, novo `/ws/mic`, HTML migrado da Web Speech API para captura PCM16 16 kHz + VAD no navegador;
   - pedido de análise de viabilidade 3D/movimento → escrito `monitoramento/analise_profundidade_3d_movimento.md` (com verificação de wheels Python 3.14 para `depthai`, `pyrealsense2`, `open3d`);
   - back-end reiniciado, testado com áudio real no `/ws/mic` e com Nemotron real (respostas seguras confirmadas), pytest e `node --check` rodados, README atualizado e `faster-whisper==1.2.1` adicionado ao `pyproject.toml`;
   - pedido de PDF resumido → gerado `monitoramento/resumo_guia_voz_asr_3d.pdf` (4 páginas) via Chrome headless;
   - pedido atual (este documento): salvar todo o contexto em um `.md` para não se perder amanhã.
3. No fim, checagem mostrou câmera e Nemotron **ativos** no back-end (provável teste ao vivo do usuário), 50 alertas logados; tudo continua sem commit.

---

## 13. Referências rápidas

- Nemotron Voice Agent: `wss://localhost:7860/v1` (Docker `nemotron-voice-agent-generic-assistant-1`); repo `C:\Users\warli\Desktop\AI-Workspace\nemotron-voice-agent`.
- Back-end: `http://127.0.0.1:8765/` (`/status`, `/video_feed`, `/logs`, `/alertas`, `/conectar`, `/desconectar`, `/falar`, `/apresentacao`, `/configurar-camera`, `/parar-camera`; WS `/ws` e `/ws/mic`).
- Ollama: `http://127.0.0.1:11434`, modelo `lfm3-vl:2b`.
- Interface: `scripts/semana5/centro_comando.html` (abrir no navegador; F5 após restart do backend).
- Voz: `pt_BR-faber-medium` (Piper local no container) / `Magpie-Multilingual.pt-BR.Female`.
- Prompt: `.../pipecat/examples/generic/prompts.yaml` → chave `guiado_ptbr`.
- Análise 3D: `monitoramento/analise_profundidade_3d_movimento.md`; resumo: `monitoramento/resumo_guia_voz_asr_3d.pdf`.
