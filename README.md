<p align="center">
  <img src="docs/assets/banner.svg" alt="Óculos Assistivos — percepção espacial e voz em português" width="100%">
</p>

<p align="center">
  <strong>Enxergar o espaço. Ouvir o caminho.</strong><br>
  Um guia por voz que captura vídeo em primeira pessoa, entende o ambiente e ajuda pessoas com baixa visão a se orientar com mais autonomia.
</p>

> **Importante:** o guia oferece pistas aproximadas e nunca garante que o caminho está livre. Ele não substitui bengala, cão-guia ou profissional de orientação e mobilidade. Use em ambientes controlados.

## O que ele faz

- **Visão em tempo real** — detecta objetos com YOLOE e estima distância com modelos de profundidade.
- **Leitura por zonas** — divide a cena em esquerda, centro e direita para indicar onde há mais espaço aparente e avisar sobre obstáculos próximos.
- **Guia de voz** — escuta perguntas, responde em português e fala pouco por padrão; detalha só quando você pede.
- **Leitura de textos** — reconhece textos visíveis na cena com OCR local.
- **Centro de Comando** — mostra câmera ao vivo, detecções, alertas, conversa e logs em uma interface web.
- **Tudo local** — bibliotecas e modelos abertos rodando na própria máquina, sem APIs pagas.

## Interface

<p align="center">
  <img src="docs/assets/demo.gif" alt="Animação ilustrativa do Centro de Comando: câmera ao vivo com zonas e obstáculo se aproximando, alerta de atenção e resposta do guia de voz" width="860">
  <br>
  <sub>Ilustração animada da interface — cenas simuladas.</sub>
</p>

## Como funciona

<p align="center">
  <img src="docs/assets/arquitetura.svg" alt="Diagrama do sistema: câmera e microfone entram na captura; visão e voz processam tudo localmente; saída com alertas por zona, voz em português e Centro de Comando ao vivo" width="100%">
</p>

1. **Captura** — a câmera (webcam ou celular via DroidCam) e o microfone alimentam o sistema em tempo real.
2. **Entendimento** — visão e profundidade montam as zonas e distâncias; o áudio passa por redução de ruído, transcrição e agente de voz com VLM local.
3. **Resposta** — o guia devolve alertas curtos, respostas faladas em pt-BR e atualiza o painel ao vivo.

## Leitura por zonas

<p align="center">
  <img src="docs/assets/zonas.svg" alt="Câmera dividida em esquerda, centro e direita: obstáculo próximo no centro, mais espaço aparente à direita e aviso para sempre confirmar com bengala ou cão-guia" width="920">
</p>

As distâncias são aproximadas. A indicação de direção é uma pista para apoiar a orientação, sempre combinada com bengala, cão-guia ou acompanhamento profissional.

## Rodar o projeto

Pré-requisitos: Windows, Python 3.11+, `.venv` criada no projeto e Docker Desktop (para o Nemotron). Se for usar o celular, conecte-o ao DroidCam.

```powershell
cd oculos-assistivos-mvp
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
```

**Jeito mais fácil:** dê dois cliques em `oculos-assistivos-mvp\executar\rodar.bat`. O atalho sobe backend, câmera, Nemotron e abre o Centro de Comando no navegador.

Pelo terminal:

```powershell
cd oculos-assistivos-mvp
.\executar\rodar.bat
```

- Para parar: `oculos-assistivos-mvp\executar\parar.bat` (use `-Tudo` para encerrar também container e DroidCam).
- Ajustes de câmera, rotação e modelos ficam em [`executar/config.json`](oculos-assistivos-mvp/executar/config.json).
- Opções e solução de problemas: [`executar/README.md`](oculos-assistivos-mvp/executar/README.md).

## Tecnologias

| Área | Peças principais |
|---|---|
| Visão | YOLOE (Ultralytics), Depth Anything V2 / MiDaS, OpenCV, OCR |
| Voz | faster-whisper, RNNoise, Nemotron Voice Agent, VLM local, TTS |
| Interface | FastAPI, WebSocket, HTML + Tailwind + JavaScript |
| Ambiente | Python 3.11+, Docker Desktop (Nemotron), pytest |

## Estrutura resumida

```text
.
├── README.md
├── docs/assets/                 # figuras e animação deste README
└── oculos-assistivos-mvp/
    ├── src/oculos_assistivos/   # captura, profundidade, zonas, voz e agregados
    ├── scripts/semana5/         # backend do guia e Centro de Comando
    ├── executar/                # atalhos para subir e parar o projeto
    └── pyproject.toml
```

## Testes

```powershell
cd oculos-assistivos-mvp
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m pytest -q
```

---

*Protótipo experimental para ambientes controlados. A saída do guia é aproximada e nunca deve ser usada como único meio de locomoção.*
