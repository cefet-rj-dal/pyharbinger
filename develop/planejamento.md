# Planejamento — o que falta no pyharbinger

> Documento vivo. **Contém só o que resta fazer.** A história do que já foi concluído está
> em `historico.md`; a correspondência de classes R↔Python em `mapeamento.md`; a metodologia
> e a matriz de paridade em `parity.md`.

Última atualização: 2026-12-05

---

## Onde estamos (resumo)

Ciclo 1 + Ciclo 2 fechados e **1.0.0 alcançado** — hoje em **pyharbinger 1.0.737**
(Production/Stable, numeração Boeing), com atualização institucional `CEFET/RJ → UFCIRJ`
aplicada. O Deep foi concluído externamente em `pydaltoolboxdp`. R `harbinger` em **2.2.777**,
tendo largado **9/9 pacotes externos de algoritmo** (PELT/BinSeg/AMOC e MODWT nativos).
História completa: `historico.md`.

---

## O que falta

### 1. ⬜ Uniformização da paridade entre repositórios
Alinhamento fino (**Fase D**) ao padrão canônico transversal descrito em
`../../pydaltoolbox/develop/parity-uniformizacao.md` — o pyharbinger já committa os `*_ref.json`
no próprio repo e está próximo do alvo; fechar o ajuste fino junto do núcleo.

## Pendências externas (Eduardo faz)
- **Submissão ao CRAN** do R `harbinger 2.2.777` (sem pacotes externos de algoritmo), incluindo a
  renderização do pipeline de docs (`examples/*.md` + `docs/`).

## Candidatos de back-implementation — CONCLUÍDOS ✅
- ✅ `ruptures` (Python) / `changepoint` (R) → PELT / BinSeg / AMOC nativos; paridade exata.
- ✅ `wavelets` (R) → MODWT nativo alinhado com `tspredit`/`pytspredit.wavelet`; paridade exata.
  O R `harbinger` largou **9/9** pacotes externos de algoritmo.

---

## Princípios em vigor

- **Docstrings:** toda classe de algoritmo traz **Teoria + `References:` (papers originais) +
  `Porting:`** (`Mirrors <arquivo_r>.R`; fidelidade exact/approximate/adapted). Redução de dep vai
  na **mensagem de commit**, não na doc.
- **Releitura nativa / `++` (Python = canônico, R = backport):** evitar dependências externas
  desnecessárias com releituras originais a partir das equações publicadas (com créditos aos
  artigos originais). Caso a caso com o Eduardo.
- **Gates:** port fiel = paridade exata do conjunto `idx` (0-based) com o R; método `++` =
  SoftED-F1 vs `event` (ground truth) acima da referência (`develop/benchmark_backimpl.py`).
- **Workflow:** incremental, verde sempre (`ruff` + `pytest` + `python notebooks/conversor.py`);
  branch por milestone → push → revisão → ff-merge; `twine upload` e commits/push no R sempre com
  **"pode fazer"** explícito do Eduardo.
