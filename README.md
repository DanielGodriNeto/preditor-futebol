# preditor-futebol

Prova de conceito: transmissão de futebol ao vivo -> caixas nos jogadores + IDs de rastreamento.
Plano completo: https://claude.ai/artifact/JbGiHUkzUN8pJgWxkg9JJj
Roadmap vivo (fases, issues e diário): [ROADMAP.md](ROADMAP.md)

## Estado

- Funciona: YOLO11n (pessoa + bola) + ByteTrack (pacote `trackers`) + anotação `supervision`.
- Fontes: `screen` (captura de tela com `mss`, serve para OBS/navegador/TV), arquivo ou URL (`cv2.VideoCapture`).
- Máquina de teste: AMD Radeon RX 7600, sem NVIDIA. Torch CPU: `torch 2.15.0+cpu`, `torch.cuda.is_available() = False`.
- Medido em CPU (vídeo de amostra de 300 quadros, `--every 2`, imgsz 640): detecção ~21,6 FPS, loop completo ~23,6 FPS, 49 IDs distintos (inclui reservas, árbitro e staff).
- Captura de tela (100 quadros, desktop sem jogo): detecção ~14,8 FPS, loop ~9,8 FPS, 0 IDs (esperado, sem pessoas na tela).
- Limiares do ByteTrack e `conf=0.15` foram baixados: com os padrões (0.7) só 6 IDs apareciam em plano aberto.
- GPU AMD (DirectML, mesmo vídeo, 300 quadros, imgsz 640):

  | Backend | `--every` | detecção FPS | loop FPS | IDs |
  |---|---|---|---|---|
  | torch CPU | 2 | 20,9 | 23,1 | 49 |
  | onnx-dml (RX 7600) | 2 | 84,9 | 45,7 | 57 |
  | onnx-dml (RX 7600) | 1 | 87,1 | 37,3 | 57 |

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

Opções: `--backend torch|onnx-dml` (padrão `torch`; `onnx-dml` usa a GPU AMD via DirectML, exporta `yolo11n.onnx` na primeira execução), `--model yolo11n.pt`, `--imgsz 640`, `--every 2`, `--show`, `--out`, `--max-frames`.
Vídeo de exemplo: `gdown` dos vídeos do repositório roboflow/sports (`examples/soccer/setup.sh`). Pesos `.pt` baixam sozinhos. `samples/`, `outputs/`, `*.mp4`, `*.pt` e `*.onnx` não vão para o Git.

## Próximos passos

- Modelo treinado em futebol (jogadores/bola/árbitro) em vez do COCO.
- Classificação de times por cor, detecção do campo e homografia.
- GPU (NVIDIA) para tempo real em 1080p.

## Como reverter

Cada commit é uma unidade independente. Para desfazer um: `git revert <sha>` (veja `git log --oneline`).
- `chore: setup ...`: `.gitignore` e `requirements.txt`.
- `feat: add live_boxes.py ...`: o script.
- `docs: ...`: este README.
