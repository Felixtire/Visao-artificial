# Usar o celular como câmera no lugar da webcam

O back-end aceita duas formas de fonte de câmera no campo **Fonte da câmera**
(aba Visão Geral do `centro_comando.html`):

- **índice numérico** (`0`, `1`, `2`, ...): webcam local ou celular que aparece
  no Windows como webcam virtual (DroidCam, Iriun, Camo, EpocCam);
- **URL de stream** (`http://...`, `https://...`, `rtsp://...`, `rtmp://...`):
  celular na mesma rede Wi-Fi servindo vídeo (ex.: IP Webcam no Android em
  `http://IP_DO_CELULAR:8080/video`).

O valor fica salvo no navegador (`localStorage`) e o `/status` informa
`camera_fonte` enquanto a câmera está ativa. A primeira abertura sempre mostra
o pop-up de permissão do Windows — clique em **Sim**.

## Opção 1 — Celular como webcam virtual (mais simples)

Funciona com Android e iPhone, por Wi-Fi ou USB, e não depende de URL.

1. **No celular:** instale **DroidCam** (Dev47Apps) ou **Iriun Webcam**.
   - Android: DroidCam ou Iriun Webcam (Play Store).
   - iPhone: Iriun Webcam ou DroidCam (App Store).
2. **No PC (Windows):** instale o cliente correspondente:
   - DroidCam Client (`dev47apps.com`) ou Iriun Webcam para Windows
     (`iriun.com`).
3. **Conecte os dois:**
   - **Wi-Fi:** celular e PC na mesma rede; abra o app e o cliente no PC e
     copie o IP/porta mostrados (ex.: `192.168.0.15:4747`).
   - **USB (Android):** ative "Depuração USB" nas Opções do desenvolvedor e
     conecte o cabo; o cliente reconhece o aparelho. No iPhone use o cabo com
     o app/cliente compatível.
4. No cliente do PC, clique em **Start / Iniciar** e confirme que a imagem do
   celular aparece. Se o Windows perguntar sobre firewall, permita em redes
   privadas.
5. No `centro_comando.html`, em **Fonte da câmera**, digite **`1`** (a webcam
   embutida costuma ser `0`; o celular virtual costuma ser `1`). Se não abrir,
   tente `2`, `3`...
6. Clique em **Iniciar Câmera** e, no pop-up do Windows, clique em **Sim**.
   O vídeo aparece na aba **Câmera ao Vivo** e o `/status` mostra
   `camera_fonte: 1`.

> O cliente do celular precisa ficar aberto: ele é quem captura e entrega a
> imagem para a webcam virtual do Windows.

### Celular em pé: imagem deitada (rotação)

No DroidCam 7 (cliente OBS-based), o virtual camera costuma aparecer só pelo
Media Foundation (MSMF) em vez do DirectShow — o back-end tenta DirectShow e
cai automaticamente para o backend padrão, então o índice `1` funciona mesmo
quando o DirectShow não lista o DroidCam.

Se o vídeo do celular aparecer girado (celular em pé e imagem deitada), use o
seletor **Rotação da câmera** ao lado de **Fonte da câmera**:

- `90°` gira no sentido horário; `180°` de cabeça para baixo; `270°` no sentido
  anti-horário (some para o lado esquerdo do celular em pé).
- A rotação é aplicada **antes** de YOLOE, profundidade, OCR e VLM e vale ao
  vivo, sem reiniciar a câmera (`POST /rotacao-camera`, campo `camera_rotacao`
  no `/status`).
- Corrige também as direções "esquerda/direita" da orientação aproximada.

> O DroidCam gratuito sobrepõe a marca **"using droidcam.app"** no vídeo. O OCR
> pode ler esse texto (aparece como `using | droidcam.app`); para leitura de
> textos do ambiente prefira uma fonte sem marca d'água ou aceite esse ruído.

## Opção 2 — IP Webcam por URL (Android, sem instalar nada no PC)

1. **No celular (Android):** instale **IP Webcam** (Pavel Khlebovich).
2. Abra o app, configure:
   - **Resolução do vídeo:** 640×480 (menor latência e menos CPU no PC);
   - **Qualidade:** 50–70%;
   - opcional: desligue rotação/áudio se não for usar.
3. Toque em **Iniciar servidor** e anote o endereço mostrado no rodapé, por
   exemplo `http://192.168.0.10:8080`.
4. **Teste no PC:** abra no navegador `http://IP_DO_CELULAR:8080/video`. Deve
   aparecer o vídeo do celular (se não aparecer, veja *Problemas comuns*).
5. No `centro_comando.html`, em **Fonte da câmera**, digite a URL completa:
   `http://IP_DO_CELULAR:8080/video`.
6. Clique em **Iniciar Câmera** e aceite o pop-up de permissão (**Sim**).
   O back-end abre a URL pelo FFmpeg e o vídeo aparece na aba **Câmera ao Vivo**.

Para iPhone, use a Opção 1 (Iriun/DroidCam/Camo).

## Conferir se abriu

- **Interface:** `Câmera` fica **Ativa**, a aba **Câmera ao Vivo** mostra o
  stream e a dica abaixo do campo vira `Fonte ativa: ...`.
- **API:** `GET http://127.0.0.1:8765/status` mostra `camera_ativa: true` e
  `camera_fonte` igual ao índice/URL usado.
- **Logs do back-end:** "Abrindo fonte de câmera: ..." seguido de "Câmera
  aberta. Iniciando captura...". Se falhar, aparece "Não foi possível abrir a
  câmera (fonte ...)".

## Problemas comuns

- **Celular virtual não abre em `1`:** tente `2`, `3`; confirme que o cliente
  do celular está rodando e que a câmera não está em uso por outro app.
  Feche o app Câmera do Windows/Teams/Zoom antes.
- **IP Webcam não carrega no navegador do PC:** confirme que celular e PC
  estão no mesmo Wi-Fi (evite rede "convidado" com isolamento de clientes),
  permita o app no firewall do Windows e desligue VPN no PC/celular. Como
  alternativa, use **USB tethering** (compartilhamento de internet por USB) e
  use o IP da rede USB mostrado no celular.
- **URL recusada:** o campo só aceita índice (`0`–`16`) ou URL começando com
  `http://`, `https://`, `rtsp://` ou `rtmp://`. Não inclua espaços extras nem
  caminho `/video` duplicado.
- **Latência alta ou travando:** reduza a resolução do app para 640×480,
  aproxime o celular do roteador (5 GHz ajuda) ou prefira USB na Opção 1.
- **Imagem gira/espelha:** ajuste a orientação no app do celular; o pipeline
  do guia não corrige rotação automaticamente.
- **Limitação:** a câmera móvel continua sendo visão monocular para frente;
  a orientação segue aproximada e o guia nunca promete caminho livre/seguro.
