# Regras do Projeto — Óculos Assistivos MVP

## Regra obrigatória de câmera e visualização
- **Sempre abrir a visualização ao vivo** sempre que a câmera for utilizada (`show=True` / `cv2.imshow`). Nunca executar captura de câmera em modo headless (`--no-display`) por padrão — o usuário precisa ver o que está sendo capturado.
- **Comando padrão de captura/detecção ao vivo:**
  ```powershell
  yolo predict model=yolo11n.pt source=0 show=True device=cpu
  ```
- Manter `numpy==1.26.4` e `opencv-python==4.10.0.84` (nunca `opencv-python-headless`) para compatibilidade com `torch==2.3.1+cu121` e exibição em janela GUI.
