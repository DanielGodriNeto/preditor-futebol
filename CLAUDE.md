# preditor-futebol

- Leia `ROADMAP.md` primeiro. É a fonte do que fazer e do que já foi feito.
- Depois de cada item: marque `[x]` com data no checklist, adicione uma linha no Diário (e "Diferente do plano: ..." se for o caso).
- Feche a issue com um comentário citando os commits.
- Commits atômicos, Conventional Commits, com `Refs #N`. Cada commit funciona e reverte sozinho.
- Sem menção a IA em commits, PRs ou comentários.
- Nunca commitar `samples/`, `outputs/`, vídeos, pesos (`*.pt`, `*.onnx`) nem chaves de API. Repositório público.
- Polymarket: só leitura. Nada de ordens automáticas.
- Rodar e instalar: veja `README.md`.

## Fluxo de issues

- **Criadores de issues** (time de agentes Haiku): só escrevem issues. Cada uma tem título, contexto, repositório a plugar, "pronto quando" e milestone/label da fase.
- **Resolvedores** (Sonnet ou Haiku): pegam uma issue aberta, resolvem e fecham com os commits (`Refs #N`).
- **Descoberta:** se o resolvedor vê feature faltando, bug ou dívida, não amplia o escopo. Abre uma issue nova (ou pede ao criador) com a label da fase e `descoberta`, e escreve "Descoberta em #N" no corpo. Adiciona a linha no checklist da fase no `ROADMAP.md` e segue. A issue nova é resolvida depois, como qualquer outra.
- **Antes de criar:** busque duplicata com `gh issue list --search "<termos>" --state all`.
