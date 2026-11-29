# Planejamento — o que falta no pyharbinger

> Documento vivo. **Contém só o que resta fazer.** A história do que já foi concluído está
> em `historico.md`; a correspondência de classes R↔Python em `mapeamento.md`; a metodologia
> e a matriz de paridade em `parity.md`; o kickoff em `nextprompt.md`.

Última atualização: 2026-11-28

---

## Onde estamos (resumo)

**`pyharbinger 0.16.0` PUBLICADA no PyPI** e mesclada em `main`. **Ciclo 1 + Ciclo 2 100%
FECHADOS** sem nenhuma dependência pesada nova no Python (Deep concluído externamente em
`pydaltoolboxdp 0.6.0`). R `harbinger` master em **2.2.757** (7 pacotes removidos: `strucchange`,
`ocp`, `forecast`, `hht`, `tsmp`, `rugarch`, `dtwclust`). História completa: `historico.md`.

---

## O que falta — fechamento até a 1.0.0

1. 🚧 **Maturidade / release Beta (`0.17.0`, roda ~1 mês):**
   - ✅ **M3 — Paridade formal R↔Python:** 7 geradores `develop/parity/<fam>.R` → `*_ref.json` +
     7 guards R-free `tests/test_quality_<fam>.py` (63 testes verdes contra R `2.2.757`).
   - ✅ **M2 — Exemplos 1:1 com plots:** 97 notebooks executáveis + 10 READMEs espelhando 1:1
     `harbinger/examples/` (`tutorial`, `general`, `datasets`, `transformations`, `anomalies`,
     `change_point`, `motifs`, `online`, `custom`), com 165 plots (`har_plot`/`har_ensemble_plot`),
     compilados via `notebooks/conversor.py` (0 falhas, 0 links quebrados).
   - ⬜ **M6 — Auditoria de crédito Py + R:** conferir Teoria + `References:` + `Porting:` em todas
     as classes (e zero frases proibidas).
   - ⬜ **M4 — Metadados Beta:** `Development Status :: 4 - Beta` e autores do port em `pyproject.toml`.
2. ⬜ **1.0.0 — estável:**
   - API congelada e matriz de paridade completa.
   - **Pós-1.0.0** adota numeração Boeing (como `tspredit` / `harbinger` R).

## Pendências externas (Eduardo faz)
- Renderização do pipeline de docs do **R `harbinger`** (`examples/*.md` + `docs/`) e submissão ao
  CRAN (master **2.2.757**; restam apenas `changepoint` e `wavelets` de pacotes externos de
  algoritmo).

## Candidatos opcionais de back-implementation ainda abertos (caso a caso)
- `ruptures` (Python) / `changepoint` (R) → PELT / BinSeg / AMOC nativos (remove a última dep com
  atrito de wheel no py3.14 no Python e `changepoint` no R; revalida `HcpAmoc`/`HcpBinseg`/
  `HcpPelt` + cutoffs dos híbridos FFT).
- `wavelets` (R) → reusar MODWT nativo do `tspredit` no R `hanr_wavelet.R` (alinhando com o Python,
  que já usa `pytspredit.wavelet.modwt`, e removendo `wavelets` do R).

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
