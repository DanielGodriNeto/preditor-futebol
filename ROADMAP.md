# Roadmap

Plano vivo do preditor-futebol. Usuário e Claude atualizam conforme o trabalho avança.

## Como usar

- Cada item aponta para a sua issue (#N). A issue tem contexto, repositório a plugar e "pronto quando".
- Terminou um item: marque `[x]`, coloque a data e escreva uma linha no Diário.
- Fez de outro jeito que o planejado: escreva "Diferente do plano: ..." no Diário e na issue.
- Ideia nova: abra uma issue e adicione a linha na fase certa deste arquivo.
- Fecha a issue com os commits que a resolveram (`Refs #N` nos commits).
- Papéis: um time de agentes Haiku (criadores de issues) só escreve issues: título, contexto, repositório a plugar, "pronto quando" e milestone/label da fase. Agentes resolvedores (Sonnet ou Haiku) pegam uma issue aberta, resolvem e fecham com os commits.
- Achou feature faltando, bug ou dívida durante o trabalho: não amplie o escopo. Abra uma issue nova (ou peça ao criador) com a label da fase e `descoberta`, escreva "Descoberta em #N", adicione a linha no checklist da fase aqui e siga. Depois ela é resolvida normalmente.
- Antes de criar uma issue, busque duplicata: `gh issue list --search "<termos>" --state all`.
- Itens marcados *(experimental)* podem não funcionar. Isso é aceito.
- Filosofia: preguiçoso de propósito. Reusar repositórios existentes e escrever só a cola.

## Fases


### Fase 0 – Prova de conceito

- [x] Captura de tela e fontes de vídeo (#1) - 2026-12-13
- [x] Detecção YOLO11n + rastreamento ByteTrack com IDs (#2) - 2026-12-13
- [x] Medir desempenho em CPU e documentar (#3) - 2026-12-13

### Fase 1 – Vídeo ao vivo de verdade

- [x] Benchmark em GPU AMD RX 7600 (sem CUDA) (#4) - 2026-12-13
- [x] NMS IoU igual entre torch e ONNX (#32) - 2026-12-13 *(descoberta)*
- [ ] Benchmark em 1080p (imgsz 1088) no DirectML (#30) *(descoberta)*
- [ ] Entrada por stream / OBS câmera virtual e teste com jogo real (#5) *(código e docs prontos; falta o teste de 10 min com jogo real no OBS, depende do usuário)*
- [x] Loop lento (~6 FPS) em stream HLS ao vivo 720p (#31) - 2026-12-13 *(descoberta)*
- [ ] Teto de atraso no modo HLS paced (#33) *(descoberta)*
- [ ] Separar times por cor (#6)
- [ ] Filtro de replay e close-up (#7)
- [ ] Homografia campo → vista tática (#8)
- [ ] Reduzir troca de IDs (#9)

### Fase 2 – Dados ao vivo

- [ ] Escolher API de eventos ao vivo (#10)
- [ ] Cliente da API e sincronização do relógio da partida (#11)
- [ ] Dados abertos históricos (#12)

### Fase 3 – Previsão pré-jogo

- [ ] Baseline Dixon-Coles (#13)
- [ ] Odds implícitas de referência (#14)
- [ ] Calibração e comparação: Brier e log loss vs odds (#15)

### Fase 4 – Previsão ao vivo

- [ ] Modelo de estado do jogo atualizado por evento (#16)
- [ ] Chance de V/E/D e gols esperados ao vivo (#17)
- [ ] Backtest ao vivo e calibração (#18)

### Fase 5 – Jogadores

- [ ] Chance de marcar por jogador (share de xG) (#19) *(experimental)*
- [ ] Forma recente do jogador (#20) *(experimental)*
- [ ] Química: rede de passes (#21) *(experimental)*

### Fase 6 – Posição ideal e time ideal

- [ ] Pitch control (#22) *(experimental)*
- [ ] Posição ideal e time ideal por otimização (#23) *(experimental)*

### Fase 7 – Painel ao vivo

- [ ] Painel ao vivo: vídeo com caixas + probabilidades (#24)
- [ ] Registro de sessão e replay do painel (#25)

### Fase 8 – Mercado (só leitura)

- [ ] Cliente só leitura da Gamma API do Polymarket (#26)
- [ ] Comparar modelo vs mercado (#27)
- [ ] Paper trading de 2 a 3 meses (#28)
- [ ] Decisão sobre dinheiro real (só do usuário) (#29)

## Diário

Mais recente primeiro.

### 2026-12-13
- #31 concluída: o gargalo era a leitora, não CPU/GIL, resolução (o stream já era 720p60) nem anotação. O OpenCV entrega o HLS em segmentos de ~5 s (300 quadros a 60 FPS) numa rajada de ~0,4 s e para ~4,8 s; a leitora "só o mais recente" guardava ~15 de cada 300. Medido no mesmo stream ao vivo, onnx-dml, `--out`: antes 2,5-3,2 FPS (7668 descartados em 400 quadros), depois ~29 FPS estável (0 descartados, 2000 quadros), com ms/quadro: leitura 11,3, detecção 7,3, tracker 0,7, anotação 1,9, gravação 6,8. Correção: em HLS a leitora espera o consumo e decima a fonte com `grab()` até `--live-fps` (padrão 30); novo `--profile`. Regressão em `samples/0bfacc_0.mp4`, onnx-dml, 300 quadros: 36,6 FPS, 46 IDs. Commits f7c539e, README em seguida.
- Diferente do plano: nada de limitar a altura nem mexer em threads do ORT (medido, não era o gargalo). A fonte de 60 FPS vira 30 por decimação; se o loop ficar abaixo de `--live-fps`, a transmissão atrasa em vez de pular quadros (sem teto de atraso ainda).
- #32 (descoberta em #4): IoU do NMS era 0,7 no ONNX e 0,5 no torch (padrão do ultralytics). Agora as duas pistas usam `IOU = 0.5` de `onnx_dml.py`. Gate headless, 300 quadros, `--every 2`: torch 18,8 FPS detecção, 32,2 loop, 49 IDs; onnx-dml 76,8 FPS detecção, 93,0 loop, 46 IDs (antes 57). Diferente do plano: o torch não mudou de IDs, porque já usava 0,5. Os FPS desta rodada ficaram acima dos da #4, por carga da máquina; a comparação de FPS não é confiável.
- #5 parcial (issue segue aberta): `live_boxes.py` agora aceita `cam:N` (CAP_DSHOW), `yt:<url>` (yt-dlp 2026.12.12) e lê fontes ao vivo numa thread que guarda só o quadro mais recente; imprime fps, latência e descartes a cada 5 s. README ganhou "Como usar ao vivo". Testes sem janela, onnx-dml: clipe CC-BY do YouTube via `yt:` 200 quadros, loop 154 FPS; `cam:0` (câmera virtual "Camo", imagem preta, 1280x720) 150 quadros, 30 FPS (limite da câmera); `yt:` de transmissão ao vivo (simulação de jogo) 6-7 FPS reais, 2900 quadros descartados. OBS não foi instalado: o teste de 10 min com jogo real fica para o usuário.
- Diferente do plano: yt-dlp em vez de streamlink (cobre YouTube e Twitch, API em Python). Descoberta: loop lento em stream ao vivo (#31). A latência impressa mede só a fila interna, não o atraso da transmissão/OBS.
- #4 concluída: `--backend onnx-dml` (ONNX Runtime DirectML, helper `onnx_dml.py`) roda YOLO11n na RX 7600. Detecção 84,9 FPS com `--every 2` e 87,1 com `--every 1`, contra 20,9 na CPU (torch). Loop completo 45,7 / 37,3 / 23,1 FPS. Caixas continuam nos jogadores (quadro 150 conferido). Escolha: DirectML para GPU AMD no Windows; torch segue como padrão.
- Diferente do plano: o `ultralytics` não aceita providers no carregamento do ONNX, então escrevi um helper pequeno (letterbox + decodificação + NMS). ROCm não foi tentado. 1080p ficou para #30 (descoberta). Cuidado: o export do ultralytics pode reinstalar `onnxruntime` e quebrar o pacote DirectML; reinstalar `onnxruntime-directml==1.24.4` resolve.
- Fase 0 concluída: captura de tela + YOLO11n + ByteTrack, ~22 FPS em CPU no vídeo de amostra (commits 38c00e0, 3863080, 9071b44).
- GPU AMD sem CUDA: tudo rodou na CPU. Benchmark em GPU virou a primeira tarefa da Fase 1 (#4).
- Diferente do plano: `sv.ByteTrack` não existe na supervision 0.33. Usado `trackers.ByteTrackTracker`.
- Limiares do ByteTrack e `conf=0.15` baixados: com os padrões só 6 IDs apareciam em plano aberto.
- Roadmap criado, com 29 issues em 9 milestones.

## Decisões

- **Previsão vem de dados abertos + API de eventos ao vivo.** O vídeo adiciona caixas e camada tática; não é a fonte da previsão.
- **Polymarket é só leitura.** O Brasil bloqueou o Polymarket em abr/2026. Sem robô de ordens. Parecer jurídico antes de qualquer dinheiro real. Quem decide e aposta, se apostar, é o usuário, manualmente.
- **Repositório público.** Nunca commitar amostras, saídas, pesos nem chaves de API.
- **Commits atômicos e reversíveis.** Uma unidade lógica por commit, Conventional Commits, `Refs #N`.
