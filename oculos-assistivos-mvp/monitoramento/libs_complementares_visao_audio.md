# Libs complementares de visão e áudio (agregar, não substituir)

Data: 2026-12-21
Contexto: stack atual = YOLOE (Ultralytics) + Depth Anything V2 + VLM local `lfm3-vl:2b` + faster-whisper + Piper (`pt_BR-faber-medium`) + Nemotron voice agent.
Objetivo: listar bibliotecas de visão computacional e áudio que **agregam lacunas** do pipeline, sem trocar o núcleo. Custo R$ 0, tudo local. Nada foi instalado ainda.

## Visão

| Biblioteca | Licença | O que agrega | Onde entra | Esforço | Prioridade |
|---|---|---|---|---|---|
| **supervision** (Roboflow) | MIT | Pós-processamento puro: `DetectionsSmoother`, ByteTrack, zonas/polígonos, anotação de debug. Sem pesos novos. | Suavizar caixas/profundidade do YOLOE; zona "obstáculo à frente" | Baixo | P0 |
| **RapidOCR** | Apache-2.0 | OCR offline em ONNX Runtime (~15–20 MB, sem PaddlePaddle): placas, números de porta, rótulos de remédio, ônibus, avisos. Saída determinística → menos alucinação de texto. | Ação "leia isso" → OCR + (opcional) VLM | Baixo | P0 |
| Nitidez/qualidade: **OpenCV** (Laplacian / BRISQUE via contrib) ou **pyiqa** (IQA-PyTorch) | OpenCV: Apache-2.0; pyiqa: **PolyForm Noncommercial** | Detectar desfoque, movimento, pouca luz, contraluz **antes** de chamar o VLM → "segure firme / aponte melhor" em vez de adivinhar. BRISQUE/Laplacian resolvem sem lib nova. | Gate de qualidade antes do VLM e do `/falar` | Baixo | P0 |
| **SAHI** | MIT | Inferência fatiada (tiling) com sobreposição para objetos pequenos/longes: maçaneta, degrau, guia, pessoas ao longe. Custo N× latência → usar sob demanda ("o que tem longe?"). | Fallback do detector em pedido de alcance | Baixo–médio | P1 |
| **open_clip / SigLIP** | MIT / Apache-2.0 | Verificador de afirmações: recorta o bbox do YOLOE e mede similaridade imagem–texto ("porta marrom", "camiseta listada"). Baixa confiança → guia não afirma cor/atributo. Ataca o bug de alucinação na origem. | Pós-detecção, antes de montar contexto para o LLM | Médio | P1 |
| **MediaPipe Tasks** (Hand / Gesture) | Apache-2.0 | Gestos para pausar/retomar voz (já analisado). | Módulo opcional isolado | Médio | P1 (opcional) |
| **BoxMOT** | **AGPL-3.0** | Tracking + ReID (OSNet etc.): mantém ID após oclusão/curva. Ultralytics já traz ByteTrack/BoT-SORT embutidos; o ganho real é ReID. Copyleft: atenção se o projeto virar fechado. | Rastreio de pessoa/objeto entre frames | Médio | P2 |
| **zxing-cpp** | Apache-2.0 | QR / código de barras offline (produto, remédio). Niche. | Ação "leia o código" | Baixo | P2 |

## Áudio

| Biblioteca | Licença | O que agrega | Onde entra | Esforço | Prioridade |
|---|---|---|---|---|---|
| **Silero VAD** | MIT | VAD leve (~1–2 MB ONNX). Barge-in: interromper o TTS quando o usuário começa a falar; endpointing melhor. faster-whisper já usa Silero interno no `vad_filter`; standalone serve para tempo real. | Antes do ASR e como gatilho de interrupção do TTS | Baixo | P0 |
| **DeepFilterNet** | Apache-2.0 **ou** MIT | Supressão de ruído em tempo real (vento, rua, trânsito) antes do wake word/VAD/ASR; melhora o que o Nemotron ouve. | Caminho do microfone | Baixo–médio | P0 |
| **PANNs / YAMNet** (`audioset_tagging_cnn`) | MIT (repo) | Classificação de eventos sonoros (521 classes AudioSet): buzina, sirene, freio, alarme, vidro, cachorro, campainha, passos. Alerta de segurança que a câmera não vê. Microfone mono **não** dá direção → nunca dizer "à esquerda". | Thread paralela → alerts.py | Médio | P1 |
| **openWakeWord** | Apache-2.0 | Wake word 100% offline ("óculos", "assistente"), baixo custo de CPU. Modelos prontos são em inglês (Hey Jarvis/Alexa); PT-BR exige treino próprio (Colab oficial, síntese com Piper). | Porta de entrada do agente de voz | Médio | P1 |
| **sherpa-onnx** | Apache-2.0 | Toolkit ONNX offline: VAD, keyword spotting, speaker ID, ASR streaming, TTS. Melhor uso aqui: KWS/speaker ID em CPU; ASR pt-BR segue melhor com faster-whisper na RTX 4050. | Módulos de KWS / locutor | Médio | P2 |
| **Kokoro** | Apache-2.0 | TTS 82M com vozes pt-BR (`pf_dora`, `pm_alex`, `pm_santa`), bem natural. Alternativa ao Piper `faber-medium` se quiser mais naturalidade (Piper segue mais leve). | Camada de TTS | Baixo–médio | P2 |
| **SpeechBrain** | Apache-2.0 | Verificação de locutor (ECAPA-TDNN): "é a voz da Maria", restringir comandos ao dono. Exige consentimento/LGPD. | Opcional | Médio | P2 |

## Não recomendo agora

- **SAM2 / MobileSAM** — segmentação promptable; não encaixa em uso hands-free em tempo real.
- **PaddleOCR / EasyOCR** — pesados; RapidOCR cobre o mesmo com ONNX.
- **pyannote.audio / WhisperX** — diarização pesada e modelos com gate no HF; caso de uso é um único usuário.
- **Demucs / Open3D / InsightFace** — fora do escopo (separação musical,
  visualização, biometria facial sensível). `noisereduce` entrou como fallback
  de supressão de ruído porque o DeepFilterNet não instala no Python 3.14.

## Armadilhas

- **Licenças**: BoxMOT é AGPL-3.0; pyiqa é PolyForm Noncommercial (ok para pesquisa, não para produto comercial).
- **Eco (AEC)**: com barge-in e alto-falante perto do microfone, o mic ouve o próprio TTS. WebRTC APM / speexdsp resolvem, mas integração em Windows é trabalhosa.
- **Dependências**: instalar em venv separado e testar YOLOE/depth antes (conflitos com `opencv-python`/`numpy`).
- **Eventos sonoros**: microfone mono não fornece direção; mensagens sempre relativas ("ouvi uma buzina próxima").

## Ordem sugerida

1. **P0**: gate de nitidez (Laplacian/BRISQUE) + RapidOCR + Silero VAD (barge-in) + DeepFilterNet + `supervision` para suavização.
2. **P1**: YAMNet/PANNs para eventos sonoros + openWakeWord (treino pt-BR) + verificador SigLIP/CLIP + SAHI sob demanda.
3. **P2**: BoxMOT/ReID, SpeechBrain, Kokoro, sherpa-onnx.

## Status em 2026-12-21

Implementação em `src/oculos_assistivos/agregados/` e detalhes em
`monitoramento/implementacao_agregados.md`.

- P0 instalado e ativo: gate de qualidade (OpenCV), RapidOCR, Silero VAD,
  foco na voz/supressão de ruído (`pyrnnoise`/RNNoise + `noisereduce` +
  filtro passa-faixa SciPy) e supervision. DeepFilterNet ficou como adaptador
  opcional de prioridade máxima porque exige Rust/Cargo no Python 3.14.
- P1/P2 implementados como adaptadores opcionais desligados por padrão
  (flags `OCULOS_*` e campo `agregados` em `GET /status`).
- Suíte: **237 passed, 1 skipped**.
- Câmera móvel: campo **Fonte da câmera** aceita índice ou URL (ver
  `monitoramento/camera_celular.md`).

