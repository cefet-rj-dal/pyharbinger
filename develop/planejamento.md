# Planejamento — o que falta no pyharbinger

> Documento vivo. **Contém só o que resta fazer.** A história do que já foi concluído está
> em `historico.md`; a correspondência de classes R↔Python em `parity.md`; a metodologia
> e a matriz de paridade em `parity.md` (derivando de `../../pydaltoolbox/develop/parity.md`);
> e a autoridade de documentação/auditoria em `documentation_authority.md`.

Última atualização: 2026-12-05

---

## Onde estamos (resumo)

Ciclo 1 + Ciclo 2 fechados e **1.0.0 alcançado** — hoje em **pyharbinger 2.2.787**
(Production/Stable, numeração Boeing), com atualização institucional `CEFET/RJ → UFCIRJ`
aplicada. O Deep foi concluído externamente em `pydaltoolboxdp`. R `harbinger` em **2.2.777**,
tendo largado **9/9 pacotes externos de algoritmo** (PELT/BinSeg/AMOC e MODWT nativos).
História completa: `historico.md`.

---

## O que falta

Nenhum item de desenvolvimento pendente no `pyharbinger`: a **Fase D** da uniformização da
paridade (`../../pydaltoolbox/develop/parity.md` §11) foi concluída (ver `historico.md`).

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
- **Ritual de paridade committada (Fase F2):** toda nova família nasce já com gerador
  `develop/parity/<fam>.R`, referência `<fam>_ref.json` e guarda R-free `tests/test_quality_<fam>.py`
  com `skipif`.
- **Autoridade de documentação:** seguir `documentation_authority.md` (docstrings, crédito `++`,
  exemplos, badges dinâmicos sem versão fixa nos READMEs).
- **Versionamento conduzido pelo Python (Boeing):** `pyharbinger` lidera a sequência Boeing
  (sempre ao menos uma sequência à frente do R `harbinger`, salvo quando já adiante). A cada
  atualização do R no CRAN, o R sobe para igualar a versão Python vigente; o próximo avanço volta
  a iniciar no Python.
- **Workflow:** incremental, verde sempre (`ruff` + `pytest` + `python notebooks/conversor.py`);
  branch por milestone → push → revisão → ff-merge; `twine upload` e commits/push no R sempre com
  **"pode fazer"** explícito do Eduardo.
