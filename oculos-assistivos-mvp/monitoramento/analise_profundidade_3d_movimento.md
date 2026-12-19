# Análise de viabilidade — captação de movimento e profundidade 3D

**Projeto:** Óculos Assistivos com Percepção Espacial 3D — MVP  
**Data:** 19/12/2026  
**Pergunta:** é viável implementar captação de movimento/profundidade 3D no projeto para melhorar a orientação segura do caminho?

---

## 1. Resumo executivo

**Sim, é viável**, em duas etapas:

1. **Agora, sem comprar hardware:** melhorar a orientação com o que já existe (webcam RGB + MiDaS + YOLOE). A câmera monocular dá profundidade **relativa** (ordem de proximidade e terços esquerda/frente/direita), o que já permite dizer onde há obstáculos e qual lado parece mais livre, sempre como orientação aproximada. Um modelo de profundidade métrica monocular (ex.: Depth Anything V2 / UniDepth / Metric3D) pode melhorar a escala, mas continua aproximado e não mede movimento.
2. **Próxima etapa, com hardware dedicado:** adicionar uma **câmera de profundidade estéreo ativa** (Intel RealSense D435i/D455 ou Luxonis OAK-D Lite/Pro) fornece **profundidade métrica real** (metros, com erro típico de poucos por cento na faixa de 0,3–3 m), IMU em alguns modelos e, no caso da OAK-D, processamento embarcado. Com isso o guia passa a dizer "obstáculo a 1,2 m à frente; lado direito com mais espaço (2,0 m)" com distâncias confiáveis, e há caminho para **odometria/SLAM** (movimento da cabeça, mapa local, progresso no trajeto).

**Recomendação:** manter o modo atual como padrão e criar uma camada de abstração `DepthSource`. Em paralelo, adquirir **uma unidade de teste** — preferência por **OAK-D Lite (menor custo/peso, processamento embarcado)** ou **RealSense D435i (SDK maduro, IMU)**; se o orçamento permitir e o uso incluir ambientes escuros/sem textura, **OAK-D Pro** (projetor IR) ou **RealSense D455** (alcance maior). O ganho principal para segurança vem da profundidade métrica; IMU/SLAM é fase seguinte.

---

## 2. Estado atual do projeto (linha de base)

| Item | Hoje |
|------|------|
| Sensor | Webcam RGB USB (monocular), sem IMU |
| Profundidade | MiDaS_small via `torch.hub`, profundidade inversa **relativa**, sem escala métrica |
| Detecção | YOLOE-26s-seg (vocabulário aberto de 41 classes) + YOLO11m fallback |
| Descrição visual | VLM local `lfm3-vl:2b` no Ollama (CPU), sob demanda |
| Orientação de caminho | Objetos por zona + comparação de ocupação relativa entre esquerda/frente/direita (`_descrever_caminho`) |
| Hardware | RTX 4050 Laptop 6 GB; RAM 16,9 GB (uso alto, ~1 GB livre em pico); Windows 11; Python 3.14.9 |
| Limitações | Sem metros confiáveis (calibração opcional manual), sem noção de movimento/odometria, sem mapa acumulado (o mapa 2.5D é só snapshot por frame), campo de visão estreito, sensível a vidro/espelho e baixa textura |

O guia **nunca** afirma que o caminho está livre ou seguro; a orientação atual é explicitamente aproximada.

---

## 3. Opções avaliadas

### 3.1. Software apenas (monocular)

| Opção | O que entrega | Vantagens | Limitações | Veredito |
|-------|---------------|-----------|------------|----------|
| Manter MiDaS_small + heurística de zonas | Ordem de proximidade e lado aparentemente mais livre | Zero custo, já integrado, leve | Sem metros, escala varia por frame, não vê buracos/degraus baixos | **Já implementado** |
| Trocar por Depth Anything V2 Small (ou ViT-S/B) | Profundidade relativa mais limpa; versão "Metric" dá metros aproximados | Roda na RTX 4050 (6 GB), melhora bordas e objetos finos | Ainda monocular; escala métrica aproximada; mais VRAM/latência; conflita com YOLOE + Whisper na GPU | **Upgrade opcional de baixo custo** |
| Modelos métricos zero-shot (UniDepth, Metric3D v2, Depth Pro) | Metros aproximados sem objeto de referência | Melhor escala que MiDaS | Modelos maiores/lentos; precisam de calibração por câmera; não resolvem movimento | **Pesquisa**, não para tempo real agora |
| Pose/optical flow (MediaPipe, YOLO-pose, fluxo óptico) | Detecta movimento de pessoas/objetos ou deslocamento aparente da cena | Usa a webcam atual | Fluxo óptico monocular não dá deslocamento em metros; pose de corpo não ajuda cegos | **Baixa prioridade** |

**Conclusão:** software sozinho melhora a orientação, mas **não** entrega profundidade 3D métrica confiável nem captação de movimento real.

### 3.2. Câmeras de profundidade (hardware)

| Modelo | Tecnologia | Faixa típica | IMU | Pontos fortes | Pontos de atenção |
|--------|-----------|--------------|-----|---------------|-------------------|
| Intel RealSense D435i | Estéreo ativo (IR) + projetor IR | ~0,3–3 m (mín. 0,2 m) | Sim | SDK maduro (librealsense/pyrealsense2), 87°×58°, global shutter, ~72 g | Requer USB 3; suporte a Python 3.14 verificado no PyPI (wheel `pyrealsense2 2.59.2`); validar disponibilidade/assistência no Brasil |
| Intel RealSense D455 | Estéreo ativo, base maior | ~0,4–6 m | Sim | Alcance e precisão melhores que D435i | Mais pesada/volumosa; custo maior |
| Luxonis OAK-D Lite | Estéreo (global shutter) + RGB | ~0,3–10 m (depende de luz/textura) | Conferir versão | Processamento embarcado (profundidade e redes leves), menor consumo da CPU/GPU do notebook, ~60–90 g, custo menor | Ecossistema DepthAI; suporte a Python 3.14 verificado (`depthai 3.13.0`); sem projetor IR — sofre em parede lisa/escuro |
| Luxonis OAK-D Pro | Estéreo + projetor IR/luz IR | ~0,3–10 m | Sim (conferir versão) | Melhor em baixa luz/superfície sem textura; processamento embarcado | Mais caro e um pouco mais pesado |
| Orbbec Astra/Femto (ToF/estéreo) | ToF ou estéreo | ~0,3–3 m | Alguns | Alternativa aos Intel | SDK menos difundido no ocidente; conferir suporte Windows/Python |
| LiDAR 1D (TF-Luna/TFmini) | ToF pontual | 0,2–8 m (um ponto) | Não | Barato, ótimo como "bengala eletrônica" frontal | Não gera imagem 3D nem identifica classes; só distância no feixe |
| ToF multizona (VL53L5CX) | Matriz 8×8 | ~0,02–4 m | Não | Muito barato | Integração I²C/microcontrolador; resolução baixíssima; experimental |

**Verificações feitas nesta máquina:**
- `pip install --dry-run --only-binary=:all: pyrealsense2` → wheel `pyrealsense2 2.59.2.11152` para Python 3.14 / Windows.
- `pip install --dry-run --only-binary=:all: depthai` → wheel `depthai 3.13.0` para Python 3.14 / Windows.
- `open3d 0.20.0` também tem wheel para Python 3.14, se for preciso visualizar nuvens de pontos.

Preços variam com câmbio, impostos e revendedor (importação encarece bastante no Brasil); faixa internacional aproximada: OAK-D Lite US$ 150–200, OAK-D Pro US$ 300–400, D435i US$ 250–350, D455 US$ 400–500. **Confirmar preço e estoque antes de comprar.**

### 3.3. Captação de movimento / 3D completo

- **Com RealSense D435i/D455:** o SDK fornece rastreamento de câmera (6DoF) e alinhamento profundidade–RGB; é possível acumular mapa local/octomap com RTAB-Map ou integrar com ORB-SLAM3. No Windows, o caminho mais simples é usar a pose do SDK + fusão com IMU.
- **Com OAK-D:** o DepthAI oferece "spatial location" e pipelines de odometria/SLAM embarcados em alguns modelos; reduz carga no notebook.
- **Somente webcam:** odometria visual monocular é possível (ORB + estimativa de pose), mas tem **escala ambígua** (não sabe se andou 1 m ou 3 m), deriva rapidamente e não é adequada como orientação de segurança.
- **IMU isolada (acelerômetro/giroscópio):** detecta passos/curva/inclinação, mas não localiza obstáculos; útil junto com profundidade, não sozinha.

---

## 4. Ganhos esperados para o guia

Com uma câmera de profundidade métrica (fase 2):

1. **Distâncias reais:** "cadeira à frente, a cerca de 1,2 m" em vez de "relativamente perto".
2. **Orientação de caminho mais confiável:** avaliar corredores livres em metros por terço (esquerda/frente/direita) e alertar sobre obstáculos baixos (sofás, degraus, cones), que o YOLOE pode não nomear.
3. **Velocidade de aproximação / movimento:** acompanhar se o obstáculo está se aproximando e a quantos metros; detectar parada/avanço do usuário com IMU/SLAM.
4. **Menos carga na GPU:** OAK-D processa estéreo embarcado; a RTX 4050 fica livre para YOLOE/VLM/Whisper. RealSense usa mais CPU (podemos pedir resolução menor, ex. 424×240 ou 640×480 a 15–30 fps).
5. **Segurança reforçada:** falha de sensor detectável; se a câmera de profundidade cair, o guia avisa e não orienta.

**O que ainda não resolve:** a câmera continua vendo só para frente (~87°); bengala/cão-guia seguem necessários. Não há certificação de dispositivo médico/assistivo; o guia continua usando linguagem de aproximação.

---

## 5. Plano de implementação sugerido

### Fase 0 — já entregue
- [x] Orientação aproximada de caminho com MiDaS + YOLOE (`_descrever_caminho` no back-end): objetos por direção, lado aparentemente mais livre e aviso de que a câmera não garante segurança.
- [x] Prompt do guia com regras de caminho e segurança.
- [x] Reconhecimento de voz local (faster-whisper `small`, CUDA, pt-BR) substituindo a Web Speech API.

### Fase 1 — software, sem compra (1–2 dias)
- [ ] Avaliar Depth Anything V2 Small como substituto opcional do MiDaS_small (benchmark de FPS/VRAM numa RTX 4050 6 GB, comparando com YOLOE + Whisper).
- [ ] Calibração métrica opcional do MiDaS por altura conhecida de objeto/usuário (ex.: altura da câmera ~1,55 m) ou calibração manual única; expor `distance_is_metric=True` só quando calibrado.
- [ ] Testes de campo com ~20 trajetos internos/externos, registrando falsos negativos de obstáculos.

### Fase 2 — câmera de profundidade (1–2 semanas após receber o hardware)
- [ ] Criar `src/oculos_assistivos/depth/` com interface `DepthSource`:
  - `ler() -> (frame_rgb, depth_map_metros, intrínsecos, timestamp)`
  - implementações `MidasDepthSource`, `OakDDepthSource`, `RealSenseDepthSource`
- [ ] Adaptar `_loop_captura` para escolher a fonte por configuração (`OCULOS_DEPTH_SOURCE=midas|oakd|realsense`), mantendo fallback MiDaS.
- [ ] Usar a profundidade alinhada ao RGB para medir obstáculos detectados (mediana na bbox → `distance_is_metric=True`) e recalibrar `alertas`/`mapa 2.5D` em metros.
- [ ] Reimplementar `_descrever_caminho` com grade métrica (ex.: 3 colunas × faixas de 0,5–3 m) e distância mínima livre por direção.
- [ ] Teste de bancada: erro de distância em alvos a 0,5/1/2/3 m; FPS ≥ 15; latência detecção→contexto < 300 ms.

### Fase 3 — movimento/3D (2–4 semanas)
- [ ] Fusão com IMU / rastreamento de câmera (pose 6DoF) para detectar avanço, curva e progresso.
- [ ] Mapa local acumulado (grade de ocupação 3D/2D+altura) e comando de trajeto "siga 3 m e vire à direita", sempre com confirmação e linguagem de aproximação.
- [ ] Testes de uso assistido com pessoas cegas/baixa visão e revisão de segurança.

---

## 6. Riscos e mitigação

| Risco | Mitigação |
|-------|-----------|
| Vidro/espelho/chuva atrapalham estéreo ativo e IR | Usar projetor IR (OAK-D Pro/D435i), alertar incerteza; nunca afirmar caminho livre |
| Baixa luz / parede sem textura | Projetor IR / luz auxiliar; combinar com detecção YOLOE e bengala |
| USB 3 instável em wearable | Cabo curto de qualidade, testar hub alimentado, checar queda de conexão e avisar o usuário |
| Consumo/peso nos óculos | OAK-D Lite é mais leve e processa embarcado; suportar em haste/tiara com balanço de peso; power bank no bolso |
| RAM/VRAM apertadas no notebook (6 GB / 16,9 GB) | OAK-D tira carga da GPU/CPU; limites de resolução e modelos; não carregar VLM simultaneamente se necessário |
| Custo/importação no Brasil | Começar com 1 unidade OAK-D Lite ou D435i; verificar revendedor nacional e garantia |
| Falsa sensação de segurança | Prompt e respostas sempre com "orientação aproximada", "a câmera não garante segurança", incentivo a bengala/cão-guia |

---

## 7. Conclusão

A captação de profundidade 3D **é viável e é o próximo passo natural** para transformar o guia de "descritor de cena" em "orientador de caminho" mais confiável. O maior salto de qualidade vem de uma câmera de profundidade métrica dedicada (OAK-D Lite/Pro ou RealSense D435i/D455, todas com bindings Python para o ambiente atual). Captação de movimento completa (SLAM/odometria) é viável na sequência, principalmente com RealSense + IMU ou usando as APIs espaciais da OAK-D. Até lá, a combinação atual (YOLOE + MiDaS + VLM local + Whisper local + prompt de segurança) entrega orientação aproximada útil e honesta sobre seus limites.
