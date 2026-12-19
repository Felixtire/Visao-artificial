# Plano — Conectar câmeras do projeto óculos ao Nemotron Voice Agent (guia em tempo real, pt-BR)

**Projeto:** Óculos Assistivos com Percepção Espacial 3D — MVP  
**Caminho:** `C:\Users\warli\Documents\Vision_ia\Vis-o-Artificial\oculos-assistivos-mvp`  
**Nemotron Voice Agent:** `C:\Users\warli\Desktop\AI-Workspace\nemotron-voice-agent` (rodando na porta 7860, saudável, prompt `guiado_ptbr`)  
**Objetivo:** Conectar as câmeras do projeto óculos ao Nemotron Voice Agent para que ele responda em tempo real como uma guia em português do Brasil, descrevendo o que vê pelo pipeline espacial (YOLO + MiDaS + mapa 2.5D + alertas).

---

## 1. Estado atual (diagnóstico)

### Projeto óculos (semana 4 entregue e commitada)
- `src/oculos_assistivos/capture/` — câmera, FPS, latência, permissão (pop-up obrigatório via `require_camera_permission`, `GEMINI.md`)
- `src/oculos_assistivos/spatial/` — `events.py`, `obstacles.py`, `tracker.py`, `alerts.py`, `map2d5.py`, `pipeline.py` (gera `SpatialEvent` com zona, distância, severidade)
- `scripts/semana4/mapa_25d.py` — modo ao vivo (câmera + YOLO + MiDaS, overlay, pop-up de permissão) e modo sintético
- Logs: `data/logs/alertas_*.csv`, `data/logs/eventos_*.csv`
- Testes: 60 passed, 1 skipped
- Git: branch master, 5 commits, logs e `.venv` untracked

### Nemotron Voice Agent (semana 5 entregue)
- Container `nemotron-voice-agent-generic-assistant-1` rodando, **healthy**, porta 7860
- UI: `https://localhost:7860/` (certificado auto-assinado, aceitar aviso em localhost)
- Prompt ativo: `guiado_ptbr` (guia em português do Brasil, frases curtas, sem markdown)
- ASR: `nemotron-asr-streaming-multilingual` (português suportado)
- TTS: `magpie-multilingual-tts` com `language_code: pt-BR`
- Receita: `generic-assistant` (cloud-only, não precisa de GPU local)

---

## 2. Escopo e regras obrigatórias

### Regras do projeto óculos (GEMINI.md) — inegociáveis
1. **Sempre pedir permissão via pop-up** antes de usar câmera ou `yolo predict` (`require_camera_permission` em `oculos_assistivos.capture`).
2. **Sempre abrir visualização ao vivo** (`show=True` / `cv2.imshow`). Nunca headless por padrão.
3. Manter `numpy==1.26.4` e `opencv-python==4.10.0.84` (não `opencv-python-headless`).

### Regras da integração
- Nemotron e óculos permanecem **serviços separados** (não fundir ambientes Docker).
- Comunicação via **API local** (HTTP/WebSocket) entre o pipeline espacial do óculos e o Nemotron.
- A chave da NVIDIA já está no `.env` do Nemotron (não expor, não gravar no Git, não imprimir nos logs).
- Não expor serviços à internet (`localhost` apenas).
- Ações sensíveis exigem confirmação do usuário (regras do `guiado_ptbr`).
- RTX 4050 de 6 GB: **não** carregar modelos grandes de ASR/LLM/TTS localmente. Usar o Nemotron na nuvem (receita `generic-assistant`).

---

## 3. Arquitetura proposta

```
+---------------------+          HTTP/WebSocket local          +-------------------------+
|  Projeto óculos     |                                       |  Nemotron Voice Agent   |
|  (host Windows)     |                                       |  (Docker, porta 7860)   |
|                     |                                       |                         |
|  Câmera (pop-up)    |  SpatialEvent (zona, distância,        |  Prompt: guiado_ptbr    |
|  + YOLO + MiDaS     |  severidade, track_id)                 |  ASR: multilingual      |
|  + pipeline spatial | ------------------------------------>  |  TTS: pt-BR             |
|  (src/spatial/)     |  Evento: "obstáculo à frente, ~1,5 m"  |  Responde por voz     |
|                     |                                       |  como guia pt-BR        |
+---------------------+                                       +-------------------------+
```

Fluxo:
1. Óculos captura câmera localmente (pop-up de permissão, janela ao vivo).
2. Pipeline espacial processa frame: detecção + profundidade → `SpatialEvent`.
3. Quando há alerta (warning/critical) ou mudança significativa, o adaptador envia o evento para o Nemotron Voice Agent.
4. Nemotron recebe o contexto, gera resposta em português do Brasil como guia, e fala via TTS.

---

## 4. Etapas de execução (verificáveis)

### Etapa A — Inspeção e diagnóstico (sem alterar nada)
- [ ] Confirmar container Nemotron saudável: `docker compose --profile generic-assistant ps`
- [ ] Confirmar UI acessível: `https://localhost:7860/`
- [ ] Confirmar que `src/oculos_assistivos/spatial/pipeline.py` expõe eventos (`SpatialEvent`)
- [ ] Verificar se há câmera disponível no host (índice 0)

### Etapa B — Criar adaptador de integração no projeto óculos
- [ ] Criar pacote `src/oculos_assistivos/voice/` (não existe ainda)
- [ ] Criar módulo `nemotron_client.py` que envia `SpatialEvent` para o Nemotron via HTTP/WebSocket local (localhost:7860)
- [ ] Criar módulo `guia_pipeline.py` que orquestra: captura → spatial → filtro de relevância → envio para Nemotron → reprodução de resposta por voz
- [ ] Respeitar regra de pop-up de câmera e `show=True`

### Etapa C — Conectar câmeras ao vivo
- [ ] Adaptar `scripts/semana4/mapa_25d.py` ou criar novo script que use o pipeline espacial e envie eventos para o Nemotron
- [ ] Validar pop-up de permissão antes de abrir a câmera
- [ ] Validar janela ao vivo aberta (`show=True`)
- [ ] Testar detecção + profundidade + alerta gerando evento

### Etapa D — Resposta em tempo real como guia
- [ ] Configurar o Nemotron para receber o evento espacial e responder em português do Brasil (prompt `guiado_ptbr` já ativo)
- [ ] Testar: câmera detecta obstáculo → evento enviado → Nemotron fala: "obstáculo à frente, aproximadamente um metro e meio"
- [ ] Medir latência detecção → fala

### Etapa E — Testes obrigatórios
- [ ] Teste com câmera: pop-up funciona, janela ao vivo abre, detecção ocorre
- [ ] Teste de integração: evento espacial chega ao Nemotron, resposta falada em português do Brasil
- [ ] Teste de segurança: ação sensível pede confirmação antes de executar
- [ ] Teste sem câmera (modo sintético): validar pipeline sem hardware

### Etapa F — Documentação e commit
- [ ] Atualizar `README.md` do projeto óculos com a nova integração
- [ ] Criar `.gitignore` se não existir na raiz (proteger `.venv`, logs, etc.)
- [ ] Commitar alterações (exceto `.env`, logs, `.venv`)

---

## 5. Arquivos a criar ou modificar

### Novos
| Caminho | Responsabilidade |
|---------|------------------|
| `src/oculos_assistivos/voice/__init__.py` | Pacote de voz |
| `src/oculos_assistivos/voice/nemotron_client.py` | Envio de eventos para o Nemotron (WebSocket WSS localhost:7860) |
| `src/oculos_assistivos/voice/guia_pipeline.py` | Orquestração captura → spatial → Nemotron → fala |
| `scripts/semana5/guia_ao_vivo.py` | Script de execução ao vivo com câmera e voz |
| `scripts/semana5/interface_guia_voz.html` | Interface web que explica e controla câmera + voice em pt-BR |
| `monitoramento/plano_integracao_cameras_voz_guia.md` | Este plano |

### Modificados
| Caminho | Alteração |
|---------|-----------|
| `README.md` | Documentar integração com Nemotron Voice Agent e como executar guia ao vivo |
| `pyproject.toml` | Adicionar dependências se necessário (requests, websockets) |

---

## 6. Portas e conflitos

| Serviço | Porta | Uso |
|---------|-------|-----|
| Nemotron Voice Agent | 7860 | UI e API local (https://localhost:7860) |
| Projeto óculos (host) | — | Câmera local, sem porta de rede |
| searxng (AgenticSeek) | 8083 | Em uso por outro projeto, não conflitar |

Não expor a porta 7860 fora do `localhost`.

---

## 7. Critérios de aceite

- [ ] Container Nemotron saudável na porta 7860
- [ ] Câmera abre com pop-up de permissão e janela ao vivo (`show=True`)
- [ ] Pipeline espacial gera `SpatialEvent` a partir da câmera
- [ ] Evento espacial enviado para o Nemotron via localhost
- [ ] Nemotron responde por voz em português do Brasil como guia
- [ ] Frases curtas, naturais, sem markdown (conforme `guiado_ptbr`)
- [ ] Ações sensíveis exigem confirmação
- [ ] Nenhuma chave de API exposta nos logs ou Git
- [ ] Testes passam (pytest)

---

## 8. Pendências do usuário

- Confirmar que deseja prosseguir com esta integração antes de escrever código.
- Confirmar o índice da câmera a usar (padrão: 0).
- Decidir se a resposta de voz deve ser acionada apenas em alertas (warning/critical) ou a cada frame/evento relevante.

---

**Não executar nenhuma alteração de código até você confirmar este plano.**
