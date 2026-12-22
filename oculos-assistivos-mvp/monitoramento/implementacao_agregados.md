# Implementação das tecnologias agregadas (visão + áudio)

Data: 2026-12-21
Base: `monitoramento/libs_complementares_visao_audio.md`
Suíte: **237 passed, 1 skipped** (eram 171 passed, 1 skipped)

## Resumo

As tecnologias foram adicionadas como um pacote isolado
`src/oculos_assistivos/agregados/`, sem substituir YOLOE, Depth Anything V2,
VLM local, faster-whisper, Piper ou Nemotron. A camada P0 foi instalada e está
**ativa no back-end**; P1/P2 estão implementadas como adaptadores **opcionais
e desligados por padrão** (entram em ação quando a biblioteca é instalada e a
flag é ligada).

## P0 — instalado e ativo

| Tecnologia | Pacote instalado | Onde atua no back-end |
|---|---|---|
| Gate de nitidez/iluminação | OpenCV (já existia) | `gate de qualidade` antes do VLM; `POST /ler`; `/status` |
| RapidOCR | `rapidocr-onnxruntime 1.2.3` | `POST /ler` e pedidos tipo "leia isso" em `POST /falar` |
| Silero VAD | `silero-vad 6.3` | confirmação de fala em `/ws/mic` antes do faster-whisper |
| Foco na voz / ruído | `pyrnnoise 0.4.6` (RNNoise) + `noisereduce 3.0.3` | suprime ruído e destaca a voz em `/ws/mic` antes do VAD/ASR |
| Fallback DSP | `scipy` (já existia) | filtro passa-faixa da voz + queda espectral interna; substitui RNNoise/noisereduce se falharem |
| supervision | `supervision 0.34.1` | `DetectionsSmoother` na suavização de caixas do YOLOE |
| DeepFilterNet | **não instalado** | adaptador opcional de prioridade máxima; `pip install deepfilternet` exige Rust/Cargo no Python 3.14 |

### O que mudou no back-end

- **Gate de qualidade**: antes de chamar o VLM, `avaliar_qualidade` mede
  nitidez (Laplacian), brilho e contraste. Quadro escuro, estourado, desfocado
  ou sem contraste **não** vai para o VLM; o contexto informa a qualidade e o
  LLM recebe a instrução de não descrever detalhes finos. Isso ataca a
  alucinação de cores/roupas em imagem ruim.
- **RapidOCR determinístico**: quando o pedido é de leitura (`leia`, `texto`,
  `placa`, `letreiro`, `rótulo`, `sinal`, `escrito`), o OCR roda no quadro
  atual e o texto lido entra no contexto como bloco "OCR determinístico", com
  regra para o LLM usar exatamente aquele texto. Nesse pedido o VLM não é
  consultado. O `POST /ler` expõe o mesmo resultado em JSON.
- **Silero VAD**: no `/ws/mic`, depois de um `commit`, o áudio passa pelo VAD;
  se o Silero disser que não há fala (probabilidade < 0,10), o Whisper é
  poupado e devolve transcrição vazia. O fallback por energia continua
  funcionando sem a biblioteca. O `VAD` é pré-aquecido no primeiro `/ws/mic`.
- **Foco na voz / supressão de ruído** (ativo por padrão): cada fala enviada
  ao `/ws/mic` passa por filtro passa-faixa 80 Hz–7,6 kHz, redução de ruído
  local com escolha automática de backend (DeepFilterNet → RNNoise via
  `pyrnnoise` → `noisereduce` → queda espectral SciPy) e realce conservador de
  nível (AGC limitado a ±~10 dB, sem estourar o pico). O backend escolhido, o
  ganho aplicado e falhas voltam na mensagem `transcript.denoise` e no log
  "Foco na voz: backend=..., ganho=... dB". Se todos falharem, o áudio original
  segue sem alteração. No navegador, o microfone também pede
  `voiceIsolation`, `noiseSuppression` e `echoCancellation` ideais e aplica
  filtros Web Audio highpass (90 Hz) + lowpass (7,6 kHz) antes do PCM.
- **Suavização**: a cada frame, as caixas do YOLOE passam por EMA por trilha
  (classe + IoU) e, quando disponível, pelo `supervision.DetectionsSmoother`.
- **UI**: novo chip "Leia o texto" envia "Leia o texto à minha frente."; o
  card "Visão do ambiente" cita o gate de qualidade e o OCR.
- **`/status`**: campo `agregados` com disponibilidade/ativação de cada
  tecnologia, além de `qualidade_imagem`, `ocr_pronto` e `vad_metodo`.

### Flags de ambiente

| Flag | Padrão | Efeito |
|---|---|---|
| `OCULOS_QUALIDADE` | `1` | gate de qualidade antes do VLM |
| `OCULOS_OCR` | `1` | RapidOCR em `/ler` e pedidos de leitura |
| `OCULOS_VAD` | `1` | Silero VAD no `/ws/mic` |
| `OCULOS_DENOISE` | `1` | filtro de voz + RNNoise/noisereduce/DeepFilterNet antes do VAD/ASR (`0` desliga) |
| `OCULOS_SMOOTH` | `1` | suavização das caixas do YOLOE |

## P1 — adaptadores implementados, desligados por padrão

| Módulo | Biblioteca | Flag | Observações |
|---|---|---|---|
| `agregados/eventos_sonoros.py` | `panns-inference` | `OCULOS_EVENTOS_SONOROS` | classifica buzina, sirene, freio, alarme, vidro, cachorro; nunca diz direção |
| `agregados/wakeword.py` | `openwakeword` | `OCULOS_WAKEWORD` | modelos prontos em inglês; pt-BR precisa de treino próprio |
| `agregados/verificador_visual.py` | `transformers`/`torch` (CLIP/SigLIP) | `OCULOS_VERIFICADOR_VISUAL` | `verificar`/`escolher` atributo por similaridade imagem-texto; baixa confiança = não afirmar |
| `agregados/sahi_sliced.py` | tiler interno (SAHI opcional) | — | tiling com sobreposição + NMS; `sahi_disponivel()` informa se o pacote existe |

## P2 — adaptadores implementados, desligados por padrão

| Módulo | Biblioteca | Flag | Observações |
|---|---|---|---|
| `agregados/boxmot_tracking.py` | `boxmot` | `OCULOS_BOXMOT` | tracking + ReID; **AGPL-3.0** |
| `agregados/locutor.py` | `speechbrain` | `OCULOS_LOCUTOR` | verificação de locutor; biometria exige consentimento/LGPD |
| `agregados/tts_kokoro.py` | `kokoro` | `OCULOS_TTS_KOKORO` | vozes pt-BR `pf_dora`, `pm_alex`, `pm_santa`; Piper segue padrão |
| `agregados/kws_sherpa.py` | `sherpa-onnx` | `OCULOS_SHERPA` | keyword spotting offline; exige arquivos de modelo |

## Instalação

```powershell
# P0 (já instalado neste venv)
pip install rapidocr-onnxruntime silero-vad supervision pyrnnoise noisereduce

# Extras declarados em pyproject.toml
pip install -e ".[agregados-p0]"
pip install -e ".[agregados-p1]"
pip install -e ".[agregados-p2]"
```

## Smoke test local

- `LeitorOCR().ler` em imagem sintética "SAIDA 12": ~2,0 s na primeira leitura
  (inclui carga do modelo), texto reconhecido `SAIDA | 12`.
- `DetectorVAD().avaliar` em 1 s de silêncio: `metodo="silero"`,
  `probabilidade=0.039`, `fala=False`, ~2,0 s na primeira chamada (inclui
  import do torch).
- `SuavizadorDeteccoes().usando_supervision == True`.
- `SupressorRuido` (backend `rnnoise`) em fala sintética + ruído: ruído residual
  ~0,10× o original na fala e SNR de saída ~4,5 dB contra ~1,75 dB de entrada;
  o fallback espectral interno também reduz ruído e roda em ~0,01 s para 3,2 s
  de áudio. Em ambiente real, RNNoise levou ~0,3 s no primeiro bloco.
- `GET /status` no back-end reiniciado mostrou `agregados` com `qualidade`,
  `ocr`, `vad`, `denoise` e `suavizacao` `disponivel=true, ativo=true`, e
  P1/P2 `disponivel=false, ativo=false` (exceto `verificador_visual.disponivel=true`
  porque transformers/torch já estão no ambiente; o modelo só baixa quando usar).

## Validação ao vivo (2026-12-21, após foco na voz)

- Back-end reiniciado (`127.0.0.1:8765`, PID 40488); `GET /status` mostrou
  `agregados.denoise = {disponivel: true, ativo: true, backend: "rnnoise"}`,
  além de `qualidade`, `ocr`, `vad` e `suavizacao` disponíveis/ativos.
- `POST /conectar`: OK, voz local `pt_BR-faber-medium` (Piper).
- Teste real em `/ws/mic` com fala pt-BR sintetizada (Microsoft Maria, 5,45 s)
  + ruído branco + zumbido 60 Hz + rumble 25 Hz: VAD Silero `fala=true,
  probabilidade=1.0`; denoise `aplicado=true, backend="rnnoise", ganho=-3,61
  dB`; Whisper local transcreveu "Via, preciso de ajuda para atravessar a rua
  somseguranda." (1,5 s). A mesma fala limpa saiu "Guia, preciso de ajuda para
  atravessar a rua com segurança." (0,2 s). O log registrou
  "Foco na voz: backend=rnnoise, ganho=-3.6 dB".
- Com a câmera desativada, `POST /falar "Qual a cor da camisa e da porta que
  você está vendo?"` respondeu "Não é possível informar as cores. A câmera está
  desativada no momento, então não há imagens nem detalhes visuais
  disponíveis." — sem inventar cores/roupas.

## Validação ao vivo anterior (sem foco na voz)

- Back-end reiniciado com o código novo (`127.0.0.1:8765`); `GET /status`
  confirma P0 disponível/ativo e P1/P2 ociosos.
- `POST /conectar`: OK, voz local `pt_BR-faber-medium` (Piper).
- Com a câmera desativada, `POST /falar "Qual a cor da camisa e da porta que
  você está vendo?"` (capturado por `ws://127.0.0.1:8765/ws`) respondeu:
  "Não foi detectado nenhum objeto nem detalhes visuais neste pedido. A
  câmera está desativada, então não há informações sobre cores ou aparência."
  — sem inventar cores/roupas.

## Limitações e próximos passos

- DeepFilterNet não instala no Python 3.14 por exigir Rust/Cargo; usar venv
  3.11/3.12 ou aguardar wheel. Enquanto isso, RNNoise (`pyrnnoise`) é o backend
  preferido, com `noisereduce` e a queda espectral SciPy como fallbacks.
- A supressão reduz ruído estacionário/de fundo e realça a voz, mas não separa
  duas pessoas falando ao mesmo tempo nem garante imunidade a vento forte.
- Barge-in por VAD no `/ws` não foi ligado (a UI já pausa o microfone enquanto
  o guia fala para evitar eco; falta AEC para interromper com segurança).
- Eventos sonoros e wake word pedem microfone sempre ativo em nível ambiente;
  hoje o MIC só envia áudio durante a fala detectada no navegador.
- Verificador CLIP/SigLIP ainda não foi conectado ao fluxo do VLM (falta
  extrair afirmações do texto e recortar o bbox correspondente).
- SAHI/BoxMOT/SpeechBrain/Kokoro/sherpa só entram quando instalados e ligados.
