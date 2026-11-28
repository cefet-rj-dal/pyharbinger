# Planejamento — o que falta no pyharbinger

> Documento vivo. **Contém só o que resta fazer.** A história do que já foi concluído está
> em `historico.md`; a correspondência de classes R↔Python em `mapeamento.md`; a metodologia
> e a matriz de paridade em `parity.md`; o kickoff em `PROMPT.md`.

Última atualização: 2026-11-26 (sessão da tarde)

---

## Onde estamos (resumo)

Port Python do R **harbinger** (detecção de eventos em TS), último da família DAL, depende de
**pydaltoolbox + pytspredit** (PyPI). Núcleo + avaliação + anomalias base + FFT-híbridos +
change points (ruptures/nativos/os 3 **++** strucchange/forecast/ocp) + clustering +
multivariado + ensemble fuzzy + `HanrArima` (ARIMA++) + `HanrFftSma` + **simbólico
(`TransSax`/`TransXsax`/`HmoSax`/`HmoXsax`/`HdisSax`)** já prontos. **PyPI latest = 0.5.0**
(`HanrFftSma`, publicada em 2026-11-25). História completa: `historico.md`.

---

## O que falta — roadmap até a 1.0.0

> **0.6.0 simbólico PUBLICADA** (PyPI, mesclada em `main` HEAD `47c01a2`). Detalhes em
> `historico.md`.

### Ciclo 1 — baixa dependência (fechar a cobertura, núcleo enxuto) — ✅ FECHADO (0.11.0, 2026-11-26)
1. ✅ **Simbólico (motif/discord nativo)** — `TransSax`/`TransXsax`, `HmoSax`/`HmoXsax`/
   `HdisSax` (SAX/xSAX, nativo). Embarca `examples_motifs`. **Feito na 0.6.0** (paridade
   exata R↔Python nas 3 séries). R `hdis_sax` rotulava o resultado como `type=="motif"`
   (lapso de copy-paste) → **corrigido para `"discord"` nos dois lados** (paridade é sobre o
   conjunto de índices, não sobre `type`). Commit do R pendente de versão Boeing (ver abaixo).
2. ✅ **Ensemble simples + visualização** — `HarEnsemble` (voto majoritário, 0.7.0, paridade exata;
   corrigiu um bug latente do `HanrHistogram` — bins right-closed) + **plots** `har_plot`/
   `har_ensemble_plot`/`har_ensemble_plot_models` (matplotlib, agora dep do núcleo; adaptado,
   0.8.0). **Fecha o item 2.**
3. 🚧 **Streaming / online + datasets (fecha o Ciclo 1)** — fatiado em 3 sub-releases (Eduardo):
   - **3a ✅ framework online (0.9.0)** — `HarOnlineSession` + fontes (`HarSourceSimulated`/
     `HarSourceDataframe`/`HarSourceCallback`) + políticas de memória + estratégias de execução.
     Paridade exata R↔Python (eventos+DP+DL). **Kafka pulado** (stub reticulate-only no R).
   - **3b ✅ avaliação em streaming (0.10.0)** — `HarStreamEval` + `har_stream_experiment`. Paridade
     exata R↔Python (summary DP/DL + hard metrics + tabela do grid).
   - **3c — `united` datasets + `loadfulldata` + runner:** fatiado em 2 (Eduardo).
     - **3c-i ✅ datasets (0.11.0)** — exportador `united/etl/py_export.R` gera miniaturas Python
       (CSV + `manifest.json`) p/ o pyharbinger + full `.csv.gz` commitados no repo `united`
       (URLs raw). `datasets.benchmark`/`list_benchmarks`/`benchmark_url`/`loadfulldata`
       (urllib+gzip, sem dep nova) + `examples_harbinger`. 26 datasets, paridade exata.
     - **3c-ii — N/A (não existe runner a portar).** Correção: `harbinger/R/united.R` (606 linhas) é
       **só documentação dos datasets** (stubs roxygen `@name`), NÃO um runner; a única função,
       `loadfulldata`, já foi portada no 3c-i (`datasets.loadfulldata`). O "experimento united" é apenas
       o padrão de uso (carregar datasets + rodar detectores/`har_stream_experiment`), já suportado.
       **→ Ciclo 1 FECHADO na 0.11.0.**

### Ciclo 2 — **EMD e Wavelet PRIMEIRO, nativos via pytspredit** (decisão Eduardo, 2026-11-26)
EMD/wavelet já são nativos no tspredit/pytspredit (sem libs externas) → **reuso do pytspredit, SEM
dep pesada** (não entram `[emd]`/`[wavelet]`). Deep foi concluído externamente em
`pydaltoolboxdp` 0.6.0 local, especializando diretamente `Harbinger`; pyharbinger permanece
sem torch e sem duplicar esses modelos. Demais famílias a refinar.
7. ✅ **Wavelet (0.12.0)** — `HanrWavelet` reusa `pytspredit.wavelet.modwt` (MODWT nativo). Paridade
   EXATA nas 10 séries (pytspredit modwt == R `wavelets::modwt`). Sem dep nova, sem backport R.
6. ✅ **EMD (0.13.0)** — `HanrEmd`/`HanrRtad`/`HanrRemd` reusando `pytspredit.emd.emd` (EMD
   determinístico nativo) + `pydaltoolbox.FitCurvatureMin/Max` + `pytspredit.TsArima`. Paridade
   EXATA 10/10 em `HanrEmd` e `HanrRtad` contra R (`emd_native.R`); `HanrRemd` (com neutralização
   do warm-up ARIMA) vence o gate SoftED-F1 (**8.1327 > R `hht` 7.6020**). Sem dep nova; backport
   no R concluído (`8c20ef60`, `2.2.727`: `hanr_remd.R` em `.har_ceemd`, SoftED-F1 **8.0303**,
   `hht` 100% removido de DESCRIPTION/NAMESPACE).
4. ✅ **Motif/discord por matrix profile ++ (0.14.0)** — `HmoMp`/`HdisMp`, **100% nativo em NumPy
   puro** (sem `stumpy`, sem extra `[motif]`). Releitura canônica **Keogh++** (STOMP/MASS +
   Annotation Vectors de Dau & Keogh 2017 + discord adaptativo sem vizinhos espúrios): `HdisMp`
   vence o gate SoftED-F1 em `examples_anomalies` (**5.0905** Top-1 AV / **4.9302** Adaptativo AV vs
   **3.2610** do R `tsmp` legado), com paridade exata contra o backport R nativo (`mp_native.R`,
   `2.2.737`, `tsmp` 100% removido). Expõe `mp_`/`mpi_`/`av_` para evoluções futuras.
5. ✅ **GARCH++ (0.15.0)** — `HanrGarch`/`HcpGarch`, **100% nativo em NumPy/SciPy** (sem `arch`,
   sem extra `[garch]`). Estimador ARMA(1,1)-GARCH(1,1) MLE nativo (Engle 1982; Bollerslev 1986):
   `HanrGarch` vence o gate SoftED-F1 em `examples_anomalies` (**8.6722 > R `rugarch` 8.0372**);
   `HcpGarch++` (segmentação BIC de $\log\sigma_t^2$ $\cup$ ChangeFinder sobre $z_t$) vence em
   `examples_changepoints` (**2.6444 > R `rugarch` 2.3733**). Backport R concluído (`2.2.747`,
   pushed): motor `garch_native.R` idêntico ao Python (**8.6722** / **2.6444**) e `rugarch` 100%
   removido de DESCRIPTION/NAMESPACE.
8. ✅ **DTW (0.16.0) — FECHA O CICLO 2!** — `HanctDtw`, **100% nativo em NumPy** (DTW +
   banda de Sakoe-Chiba + centroides DBA de Petitjean et al. 2011; zero dep externa, sem extra
   `[dtw]`). Usa DTW real tanto no `fit` quanto no `detect` (corrige o fallback Euclidiano do R
   legado). **Paridade R↔Python EXATA 10/10** em `seq=1` (4.7341) e `seq=4` (2.4143) contra o
   backport R nativo (`dtw_native.R`, `2.2.757`, **`dtwclust` 100% removido**).
   **→ Ciclo 2 FECHADO com ZERO dependência externa nova no Python e 7 pacotes removidos no R!**
### Fechamento
10. ⬜ **Maturidade (espelhar pydaltoolbox/pytspredit)** — promover as checagens asseridas para
    `develop/parity/<fam>.R` + `tests/test_quality_*` (R-free); auditoria de crédito Py+R
    (Teoria+References+Porting, frases proibidas=0); metadados (`Development Status 4 - Beta`,
    autores do port). → **release BETA** (próxima `0.x.0`, roda ~1 mês).
11. ⬜ **1.0.0 — estável** — API congelada, matriz de paridade completa. **Pós-1.0.0 adota
    numeração Boeing** (como tspredit/harbinger R).

## Pendências externas (Eduardo faz)
- Renderização do pipeline de docs do **R harbinger** (examples/*.md + docs/) e submissão ao CRAN
  (master 2.1.787; `strucchange`/`ocp`/`forecast` já removidos; resta `changepoint` + libs do
  Ciclo 2).

## Candidatos de back-implementation ainda abertos (caso a caso)
- `ruptures`→PELT/Dynp/BinSeg nativos (remove a dep do núcleo + o atrito de wheel no py3.14;
  revalida HcpAmoc/Binseg/Pelt + cutoff dos híbridos FFT) — P3, maior esforço.
- EMD/wavelet nativos no Ciclo 2 (reusar os de pytspredit) em vez de `EMD-signal`/`PyWavelets`.

---

## Princípios ainda em vigor (guiam o que falta)

- **Convenção de docstring:** toda classe de algoritmo traz **Teoria + `References:` (paper
  original) + `Porting:`** (`Mirrors <arquivo_r>.R`; fidelidade exact/approximate/adapted). Sem
  frases proibidas; redução de dep vai na **mensagem de commit**, não na doc. Um `++` cita o
  original **e** os artigos que inspiraram a inovação (autoria auditável).
- **Back-implementation ++ (Python = releitura canônica, R = backport):** trocar dep por nativo
  **só** em casos nicho/atípicos (lib falta/não mantida/atrito de wheel/auto-seleção quebra
  paridade). Libs canônicas seguem embrulhadas (sklearn/scipy/ruptures/stumpy/arch/EMD-signal/
  PyWavelets). **Não é regra cega — caso a caso com o Eduardo.**
- **Gate Ação 1++:** para um `++`, o teste é **"detecta a verdade tão bem ou melhor"** —
  **SoftED-F1 vs a coluna `event`** (ground truth), comparado ao F1 do pacote de referência,
  **não** paridade com ele. Instrumento: `develop/benchmark_backimpl.py`. Para um port fiel, o
  teste segue sendo paridade com o R (conjunto detectado + scores).
- **Paridade a cada passo:** rodar R e Python sobre o mesmo input congelado (`examples_*`),
  comparar o **conjunto de índices detectados** (não o vetor de score), e travar num guard.
  **Bug em qualquer lado corrige-se nos dois repos.** Reference não é verdade.
- **Gate de dep:** validar *wheel* da dep nova para o Python alvo antes de entrar (lição do
  `ruptures` 1.0.6 + `--prefer-binary` no py3.14).
- **Como trabalhamos:** incremental, verde sempre (`ruff` + `pytest` + `python
  notebooks/conversor.py`); **branch por milestone** → push → Eduardo revisa no GitHub →
  ff-merge (sem `gh`); nada na `main` sem o Eduardo pedir; cada `twine upload` e cada
  commit/push no R exigem o **"pode fazer"** dele.
