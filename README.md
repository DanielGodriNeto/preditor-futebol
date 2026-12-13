# preditor-futebol

Prova de conceito: transmissão de futebol ao vivo -> caixas nos jogadores + IDs de rastreamento.
Plano completo: https://claude.ai/artifact/JbGiHUkzUN8pJgWxkg9JJj
Roadmap vivo (fases, issues e diário): [ROADMAP.md](ROADMAP.md)

## Estado

- Funciona: YOLO11n (pessoa + bola) + ByteTrack (pacote `trackers`) + anotação `supervision`.
- Fontes: `screen` (captura de tela com `mss`, serve para OBS/navegador/TV), arquivo, URL (`cv2.VideoCapture`), `cam:N` (câmera virtual) e `yt:<url>` (YouTube/Twitch via yt-dlp).
- Máquina de teste: AMD Radeon RX 7600, sem NVIDIA. Torch CPU: `torch 2.15.0+cpu`, `torch.cuda.is_available() = False`.
- Medido em CPU (vídeo de amostra de 300 quadros, `--every 2`, imgsz 640): detecção ~21,6 FPS, loop completo ~23,6 FPS, 49 IDs distintos (inclui reservas, árbitro e staff).
- Captura de tela (100 quadros, desktop sem jogo): detecção ~14,8 FPS, loop ~9,8 FPS, 0 IDs (esperado, sem pessoas na tela).
- Limiares do ByteTrack e `conf=0.15` foram baixados: com os padrões (0.7) só 6 IDs apareciam em plano aberto.
- GPU AMD (DirectML, mesmo vídeo, 300 quadros, imgsz 640):

  | Backend | `--every` | detecção FPS | loop FPS | IDs |
  |---|---|---|---|---|
  | torch CPU | 2 | 13,1 | 16,4 | 49 |
  | onnx-dml (RX 7600) | 2 | 70,6 | 36,6 | 46 |
  | onnx-dml (RX 7600) | 1 | 73,6 | 29,2 | 47 |

  Medido em 2026-12-13 com `--out` (gravar o mp4 custa ~15 ms por quadro em 1080p). O FPS varia com a carga da máquina; os IDs variam pouco entre backends (o NMS do ONNX foi alinhado ao do torch em #32).
  Com DirectML o gargalo passa a ser anotação, gravação e rastreador (loop FPS), não a detecção.
- Limitações: jogadores pequenos em plano aberto são perdidos às vezes; IDs trocam em oclusão; não separa jogador de staff.

## Como rodar

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # com NVIDIA, use o índice cuXXX
pip install -r requirements.txt
python live_boxes.py --source samples/video.mp4 --out outputs/teste.mp4 --max-frames 300
python live_boxes.py --source screen --region 0,0,1280,720 --show
```

Opções: `--backend torch|onnx-dml` (padrão `torch`; `onnx-dml` usa a GPU AMD via DirectML, exporta `yolo11n.onnx` na primeira execução), `--model yolo11n.pt`, `--imgsz 640`, `--every 2`, `--show`, `--out`, `--max-frames`, `--live`, `--live-fps`, `--profile`.
Vídeo de exemplo: `gdown` dos vídeos do repositório roboflow/sports (`examples/soccer/setup.sh`). Pesos `.pt` baixam sozinhos. `samples/`, `outputs/`, `*.mp4`, `*.pt` e `*.onnx` não vão para o Git.

## Como usar ao vivo

1. **OBS (câmera virtual):** instale o OBS Studio, monte a cena (janela do navegador/TV com o jogo) e clique em **Ferramentas -> Iniciar câmera virtual**. Depois rode:

   ```powershell
   python live_boxes.py --source cam:0 --backend onnx-dml --show
   ```

   `N` é o índice da câmera no Windows (`cam:0`, `cam:1`...). Se a imagem vier preta ou o índice errado, tente outro número.
2. **URL de stream:** `--source http://.../stream.m3u8` ou `rtsp://...` (HLS/RTSP/RTMP) entram direto pelo OpenCV. Para páginas do YouTube/Twitch use `--source "yt:https://www.youtube.com/watch?v=ID"`: o `yt-dlp` resolve a URL direta do stream (até 720p) e o OpenCV lê.
3. **Modo ao vivo:** em `cam:`, `yt:` ao vivo, `rtsp://` e `.m3u8` uma thread lê a fonte e guarda só o quadro mais recente, então o atraso não cresce quando a detecção é mais lenta que o vídeo. A cada 5 s o programa imprime `fps`, `latency_ms` (idade do quadro quando é processado, não inclui o atraso da transmissão/OBS) e `dropped` (quadros descartados). `--live` força esse modo em outra URL.
   Em HLS (`yt:`, `.m3u8`) o OpenCV entrega segmentos de ~5 s em rajada e depois para, então descartar quadros perderia quase tudo (3 FPS medidos em 720p60). Nesse caso a leitora espera o consumo e decima a fonte até `--live-fps` (padrão 30; 60 -> 30), sem descartar. Se o loop for mais lento que isso, a transmissão atrasa em vez de pular quadros.
4. **Perfil:** `--profile` imprime o tempo médio por etapa (leitura, detecção, tracker, anotação, gravação) em ms por quadro.

Avisos: streams com DRM (Netflix, Globoplay, etc.) aparecem **pretos** na captura. Capturar transmissão paga pode violar os termos de uso do serviço; use só com conteúdo que você pode usar.

## Próximos passos

- Modelo treinado em futebol (jogadores/bola/árbitro) em vez do COCO.
- Classificação de times por cor, detecção do campo e homografia.
- GPU (NVIDIA) para tempo real em 1080p.

## Como reverter

Cada commit é uma unidade independente. Para desfazer um: `git revert <sha>` (veja `git log --oneline`).
- `chore: setup ...`: `.gitignore` e `requirements.txt`.
- `feat: add live_boxes.py ...`: o script.
- `docs: ...`: este README.
