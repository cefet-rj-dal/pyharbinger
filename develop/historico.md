# Histórico — pyharbinger (port Python do harbinger)

Relato cronológico do trabalho concluído. O que falta está em `planejamento.md`; a
correspondência de classes em `mapeamento.md`; a metodologia e a matriz de paridade em
`parity.md`. Ao concluir uma atividade, registramos aqui.

Projeto: port Python do pacote R **harbinger** (UFCIRJ, lab DAL) — framework unificado de
**detecção de eventos em séries temporais** (anomalias, change points, motifs/discords),
preservando a **Experiment Line** (`fit`/`detect`/`evaluate`). É o **último da família DAL** e
depende de **`pydaltoolbox` + `pytspredit`** (ambos no PyPI). Princípios: embrulhar libs
clássicas (numpy/pandas/scikit-learn/scipy/ruptures) com adapters finos e fiéis ao R;
back-implementar nativamente o que é nicho/atípico, **como versão ++** (avanço real de método,
com atribuição ao original); docstrings com Teoria + `References:` + `Porting:`; bug em qualquer
lado corrige-se nos dois repositórios; comparar R vs Python a cada passo.

---

## Bloco A / v1 — pipeline de detecção enxuto (0.1.0, 2026-11-18, PyPI)
Consolidado em 4 milestones (M0→M3), cada uma em branch própria, paridade R vs Python antes
de pausar. **Escopo decidido (Eduardo): trilha enxuta, sem motif; pausar a cada milestone.**
- **M0 — Scaffolding:** `pyproject` (deps pydaltoolbox+pytspredit+numpy/pandas/sklearn/scipy/
  ruptures), `src/pyharbinger/`, pipeline de docs executáveis. Datasets `examples_anomalies`
  (10 séries) + `examples_changepoints` (7) extraídos do R → CSV tidy, paridade exata. **Nota
  py3.14:** `ruptures` só tem wheel pura na 1.0.6 (1.1.x exige compilador C) → pin `>=1.0`,
  instalar com `--prefer-binary`.
- **M1 — Núcleo + Avaliação:** `utils.py` (desvios L1/L2/Huber; filtros none/boxplot/gaussian/
  mad/grubbs/ratio; seleção firstgroup/highgroup/referencedistribution), `harbinger.py`
  (`Harbinger(DalBase)` + `fit`/`detect`/`evaluate` + `_store_refs`/`_restore_refs`),
  `evaluation.py` (`HarEval` + `HarEvalSoft`, Hungarian via scipy). **Paridade EXATA** (tudo
  ≤1e-5). Chaves de métrica unificadas em TP/FP/FN/TN (hard e soft). `idx` 0-based.
- **M2 — Anomalias:** `HanrMl` (ponte pytspredit), `HanrFft`, `HanrHistogram` (`r_pretty` =
  `pretty()`/`hist()` do R), `HanrFbiad`. **Paridade EXATA** em `examples_anomalies$point_anomaly`.
  Tolerância: `HanrMl` com ELM `nhid<input_size`+purelin depende do RNG (como no pytspredit).
- **M3 — Change points + clustering + closeout:** `HcpAmoc/Binseg/Pelt` (ruptures), `HcpKswin`,
  `HcpPageHinkley`, `HanctKmeans`. **Paridade:** PageHinkley EXATO; HanctKmeans bate;
  AMOC/BinSeg ~off-by-1 (ruptures ≠ MBIC, aproximado). `HancMl` adiado p/ 0.2.0 (multivariado).
  Build + twine check + install em venv limpo OK. **`pyharbinger 0.1.0` PUBLICADO no PyPI** —
  família DAL completa em Python (pydaltoolbox + pytspredit + pyharbinger).

---

## Roadmap 0.2.0 → 1.0.0 — DOIS CICLOS (refinado 2026-11-19, Eduardo)
Estrutura em duas rodadas sobre os mesmos temas: **Ciclo 1** varre tudo só com classes de
baixa dep (✅ reuso / 🔨 nativo); **Ciclo 2** volta aos temas com as classes de dep pesada
(uma família de *extra* por release). Decisões: (A) empacotamento misto (`matplotlib` no
núcleo; pesadas como extras com import preguiçoso + erro acionável, padrão `Suggests` do R);
(B) granularidade livre; (C) datasets miniatura + `loadfulldata` = replicar o padrão do
pytspredit (benchmark de detecção: Yahoo A1–A4, gecco, MIT-BIH, NAB, oil_3w, UCR).

### Ciclo 1 — baixa dependência
- **0.2.0 — Aprendizado & multivariado** (2026-11-19): caminho **multivariado** na base
  (`_store_refs` aceita DataFrame; linha presente só se todas as colunas não-NA) +
  `HancMl` (classificador pydaltoolbox) + `HmuPca` (PCA sklearn). **Paridade:** `HancMl`
  com `ClaKnn(k=3)` exato; `HmuPca` exato **após corrigir bug no R** (ver abaixo).
  **Correção de escopo:** `AutoencBaseEd` do pydaltoolbox é **stub identidade** →
  `HanAutoencoder`/`HcpWaypoint` precisam de torch → movidos p/ o Ciclo 2 (`[deep]`).
  **Lição:** não assumir que uma classe-base do pydaltoolbox é implementação completa —
  abrir o arquivo e verificar o backend real antes de classificar a dep.
- **🐞 Bug corrigido no R `harbinger` (`R/hmu_pca.R`)** (2026-11-19, OK do Eduardo): o
  `hmu_pca` mantinha TODAS as componentes → reconstrução exata → resíduo = ruído de float
  (~1e-31), detector degenerado. Fix: params `num_components`/`variance`, reconstrução pelas
  componentes líderes (default 90% da variância, teto `p-1`). Python alinhado → paridade exata.
- **0.3.0 — Espectral (anomalia)** (2026-11-20): `mas` + 4 híbridos FFT-cut
  (`HanrFftAmoc/Binseg/AmocCusum/BinsegCusum`; cutoff = change-point no espectro via ruptures).
  **Paridade EXATA** em `examples_anomalies$point_anomaly`. **`HanrFftSma` ADIADO** (bug de recycling
  no R: `serie - ts_sma` com lengths incompatíveis; corrigido depois no R master `cb8c89d9`).
- **0.4.0 — Change point estendido (nativos exatos)** (2026-11-20): `HcpCfLr`, `HcpScp`,
  `HcpJoinpoint` (lm/DP/correlação puros). **Paridade:** CfLr e Scp EXATOS nas 7 séries;
  Joinpoint exato em bem-condicionadas (RSS→0 roundoff na `simple`, mas cp real sempre pego).
  **Perf:** joinpoint é O(n³·k) — testes usam só séries curtas.

### Iniciativa back-implementation + Pass ++ (Eduardo, 2026-11-20/21)
Além de "não reimplementar", trilha paralela para **trocar deps de terceiros por implementação
nativa** onde faz sentido (nicho/atrito/auto-seleção que quebra paridade), tornando o stack DAL
autocontido. **Não é regra cega** — caso a caso, libs canônicas seguem embrulhadas (ex.: MLP do
sklearn NÃO vira back-impl). **Decisão 2026-11-20:** uma versão por pacote de origem
(0.4.1 strucchange, 0.4.2 forecast, 0.4.3 ocp). **Decisão 2026-11-21 (++):** transformar os
ports fiéis em **versões ++** (avanço real de método, para contribuir com a ciência). Isso
**muda o gate (Ação 1++):** não é mais "bate com o pacote", é **"detecta a verdade tão bem ou
melhor"** (SoftED-F1 vs a coluna `event`, comparado ao F1 do pacote de referência); paridade
com o R vira nota `adapted (++)`. Instrumento: `develop/benchmark_backimpl.py`.

- **0.4.1–0.4.3 — ports fiéis nativos** (2026-11-21): `HcpChow`/`HcpGft` (strucchange
  reverse-engenheirado), `HcpCfArima`/`HcpCfEts` (auto.arima/ets com seleção própria via
  statsmodels), `HcpBocpd` (BOCPD Adams&MacKay, puro numpy/scipy — `ocp` só em *Suggests* no R).
  **Gate Ação 1:** BOCPD **EXATO** 7/7 (instalei o `ocp` do arquivo do CRAN p/ comparar);
  Chow/GFT exatos em 5–6/7; cf_ets exato, cf_arima com `d` exato e `(p,q)` divergindo (tol).
- **0.4.4 — strucchange++** (2026-11-21): custo **mean+variance** (não só média) + penalidade
  **LWZ** (Liu-Wu-Zidek) no lugar do BIC. **Gate:** Chow 3.73 / GFT 3.17 (soma/7) > R (3.31 / 2.20).
- **0.4.5 — forecast++** (2026-11-21): **ChangeFinder robusto** nativo = SDAR (Takeuchi-Yamanishi)
  ∪ quebra mean+variance; **puro numpy, derruba `statsmodels`**. **Gate:** cf_arima 3.84 /
  cf_ets 3.64 > R (2.92 / 2.66). Descoberta: SDAR puro é cego a rampas suaves → a união resolve.
- **0.4.6 — ocp++** (2026-11-21): BOCPD com **UPM autorregressivo Bayesiano** (sensível a
  mudança de dinâmica/slope) + recursão log-space com poda ε (**streaming** O(n·R̄)) + extração
  por surpresa preditiva (z-robusto causal). **Gate:** bocpd 3.59 vs R `ocp` 1.12 — vence 6/7
  (~3,2×). União com mean+variance piora (dilui `simple`) → ficou BOCPD puro.
- **Backports R:** harbinger master largou `strucchange`, `ocp` **e `forecast`** inteiros; bump
  Boeing até **2.1.787**. Python pyharbinger largou `statsmodels` (dos change points; volta
  transitivo via pytspredit no `HanrArima`).

### Publicações (PyPI)
0.1.0 · 0.2.0 · 0.3.0 · 0.4.0 · 0.4.2 · 0.4.4 · 0.4.5 · 0.4.6 · 0.4.7 · 0.4.8. (Nem toda
milestone dev-only virou release; a última no ar é a **0.4.8**.)

### 0.4.7 — ensemble fuzzy + fix de backend do joinpoint (PyPI, 2026-11-25)
`HarEnsembleFuzzy` (consenso fuzzy + piso absoluto) + conversor de exemplos movido para
`notebooks/conversor.py` (alinha com pytspredit) — commits `f2d80d1`/`1c7cfc8`. **Publicada no
PyPI em 2026-11-25** (Eduardo autorizou). Antes do upload, o verde não estava limpo: 2 erros de
ruff (import/`__all__` do próprio commit da 0.4.7) + o teste de paridade R do **`HcpJoinpoint`**
falhando sob numpy 2.5.5. Diagnóstico: o DP do joinpoint é **tie-degenerate** em séries
(quase-)simétricas/perfeitamente lineares — vários conjuntos de breaks com o MESMO RSS total até
o roundoff (sinusoidal `[22,45,58,76,92]` e o R `[10,26,44,57,80]`, ambos RSS 5.312944); o `<`
estrito deixava o backend de álgebra (numpy `lstsq` vs R `lm`) decidir o empate, e o numpy novo
o virou. **Fix (commit `67cc193`):** desempate tolerante (`_JOINPOINT_TOL`, mantém o co-ótimo
mais cedo) + piso de RSS (`_JOINPOINT_RSS_FLOOR`) na seleção → DP determinístico e independente
de backend; `simple` passa a recuperar limpo o único cp 50. **Mesmo fix backportado para o R**
(`hcp_joinpoint.R`, harbinger master `723607f0`, versão **2.1.767→2.1.777**). **Paridade R↔Python
EXATA nas 7 séries.** Teste reescrito para paridade-R exata nas 5 séries rápidas (complex e
increasing_amplitude verificadas offline — lentas, O(k·n²)).

### 0.4.8 — `hanr_arima`++ (PyPI, 2026-11-25)
`HanrArima` (anomaly.py) = releitura do R `hanr_arima`: em vez do `forecast::auto.arima`, reusa o
**`pytspredit.fit_arima`** (substituto DAL do auto.arima — pedido do Eduardo, não reinventar) +
resíduos ARIMA in-sample → `har_distance`/`har_outliers`/check → warm-up `sw_size=max(p,d+1,q)`.
**++ de robustez:** o `.resid` do statsmodels tem transiente de inicialização difusa nos
primeiros pontos (o Kalman do forecast não tem) que dominava o threshold e escondia a anomalia →
zera-se o warm-up **antes** das estatísticas. **Gate Ação 1++ PASSOU:** SoftED-F1 soma/10 em
`examples_anomalies` `aicc` **9.03** > R `hanr_arima`-forecast **8.58** (default `auto="aicc"`; o
`cv`/ARIMA++ dá 8.44, é afinado p/ previsão). **Backport R** (harbinger master `fcb39c17`,
2.1.777→**2.1.787**): `hanr_arima` passa a usar `tspredit::fit_arima`; **`forecast` 100% removido**
do R (DESCRIPTION+NAMESPACE; era o último usuário). R-novo = 9.03 (= Python); detecções R↔Python
aproximadas (statsmodels vs `stats::arima`), qualidade de detecção igual. Decisão travada: previsão
(`TsArima`) usa `auto="cv"`; detecção por resíduo (`HanrArima`) usa `auto="aicc"` — ambos
parametrizáveis.

### 0.5.0 — `HanrFftSma` (port fiel, branch `milestone-fft-sma`, 2026-11-26)
`HanrFftSma` (anomaly.py) = releitura **fiel** do R `hanr_fft_sma` (nome enganoso: não usa FFT no
caminho de detecção — usa o periodograma só para achar a janela da média móvel). `_fft_sma_window`
é port fiel do `stats::spec.pgram` (detrend linear + taper cosseno dividido 10% + zero-pad para
`nextn`; frequência dominante → `round(n/k)` → janela clampada em `[3, n-1]`); só o argmax importa,
então as constantes de escala do `spec.pgram` são descartadas. O resíduo é a SMA trailing alinhada
(`filtered[w-1:] = serie[w-1:] - mas(serie, w)`, com `w-1` pontos de warm-up zerados antes das
estatísticas) — já com o fix de recycling do R master. **Paridade R↔Python EXATA nas 10 séries
`examples_anomalies`** (janela idêntica 27/64/171; conjuntos de idx idênticos, incl.
decreasing_amplitude com 13 pontos). `test_fft_sma.py` (idx exato por série + janela por série +
warm-up + guarda de `None`). R não expõe `res` na detecção (só idx/event/type), então o invariante
é o conjunto de índices. Versões 0.4.8→0.5.0. Abre o tema espectral/simbólico do Ciclo 1.

## M15 — simbólico SAX/XSAX (motif/discord), port FIEL (0.6.0, 2026-11-26, branch `milestone-symbolic-sax`)
Primeiro marco do tema simbólico do Ciclo 1. `src/pyharbinger/symbolic.py`: `TransSax`/`TransXsax`
(discretização SAX/xSAX — z-norm ddof=1 + quantis type-7 + `cut(include.lowest)` via
`searchsorted` + códigos base-26/36 com pad `str_pad`), `HmoSax`/`HmoXsax` (descoberta de motifs:
palavras repetidas ≥ `qtd`, de-overlap guloso por runs consecutivos + exclusão `±round(w/2)`) e
`HdisSax` (discords: palavras únicas longe de qualquer padrão repetido, exclusão `±w`). Reusa a
janela deslizante no espaço simbólico (equivalente a `tspredit::ts_data` sobre strings); entropia
de Shannon base-2 por palavra guia o desempate (`arrange(desc(total_count), desc(entropy))`,
ties→seq asc). Dataset `examples_motifs` (3 séries: `simple` + ECG `mitdb100`/`mitdb102` com coluna
extra `symbol`) extraído do `.RData` → CSV tidy; `datasets.examples_motifs()` + loader generalizado
p/ colunas extras. **Paridade R↔Python EXATA:** códigos SAX/XSAX idênticos em `simple` + conjuntos
de idx detectados idênticos nas 3 séries × 3 detectores (hmo_sax/hmo_xsax/hdis_sax), incl. as ECG
de 7202 pontos (motifs ~1200–1500 janelas; discords simple=9, mitdb100=∅, mitdb102=[3337]). R não
expõe `res` → invariante = conjunto de idx. `test_symbolic.py` (+15: transforms, entropia, paridade
exata por série, contrato da tabela, restore sobre NA). 194 testes, ruff limpo, notebook
`symbolic/01-motifs` compila. Versões 0.5.0→0.6.0. **🐞 Achado:** R `hdis_sax` rotula o resultado
como `type=="motif"` (lapso de copy-paste de `hmo_sax`); o port usa `type=="discord"` (correto) —
a confirmar com o Eduardo p/ corrigir no backport R (paridade é sobre idx, não sobre `type`).

## M16 — HarEnsemble (voto majoritário) + fix do HanrHistogram (0.7.0, 2026-11-26, branch `milestone-ensemble`)
Segundo passo do Ciclo-1 pós-simbólico. `src/pyharbinger/ensemble.py`: **`HarEnsemble`** — port
fiel do R `har_ensemble` (voto majoritário: `res = soma dos votos`, evento onde `res > m/2`; tipo =
`"changepoint"` se algum membro votar change point, senão `"anomaly"`). Reusa `Harbinger` base; `fit`
treina cada membro na série sem NAs; `detect` empilha os votos. **🐞 Bug latente encontrado +
corrigido:** o ensemble revelou que `HanrHistogram` divergia do R na série `tt` (R:
`0,11,23,37,49,89,100`; Py: `11,37,89,100`). Causa: `np.histogram` conta com bins **fechados à
esquerda** `[a,b)`, mas `graphics::hist` do R usa **fechados à direita** (`right=TRUE`) `(a,b]` — o
valor `1.0` (e o bin `(1.0,1.5]`) caía em bin diferente, deslocando a densidade por cima/baixo do
limiar `0.05`. R é canônico aqui → **fix só no Python** (contagem right-closed via
`searchsorted(side="left")-1` + `bincount`); a busca do bin na detecção (findInterval left-closed via
`searchsorted(side="right")`) já estava certa. **`HanrHistogram` agora EXATO nas 10 séries**
`examples_anomalies` (antes só validado em `simple`). `HarEnsemble` **EXATO vs R** em
simple/contextual/tt/volatile (membros fft+fbiad+hist). 202 testes (+8: 4 ensemble-paridade
parametrizados + 3 unit + 1 regressão histograma right-closed), ruff limpo, notebook
`ensemble/01-ensemble` compila. Versões 0.6.0→0.7.0. **Falta do item 2 do Ciclo 1:** plots
(`har_plot*`). **Também nesta sessão:** R `hdis_sax` corrigido p/ `type=="discord"` (commit local
`f2a9193c`, versão Boeing **2.2.707** — novo minor reinicia a sequência; push ao master bloqueado
pelo harness, pendente do Eduardo).

## M17 — plots `har_plot*` (matplotlib), fecha o item-2 do Ciclo 1 (0.8.0, 2026-11-26, branch `milestone-plots`)
`src/pyharbinger/plots.py` — port adaptado dos helpers R (ggplot2/patchwork → **matplotlib**, agora
dep do núcleo): **`har_plot`** (série + pontos coloridos por TP verde / FN azul / FP vermelho /
segmento de motif roxo; change points como linhas verticais tracejadas; `yline` pontilhadas;
`motifs_seqs` expandindo `seq`/`seqlen`), **`har_ensemble_plot`** (2 painéis: score de consenso +
limiar, e eventos detectados) e **`har_ensemble_plot_models`** (série original + uma faixa por membro,
via `model_events`). Sem gate numérico (helper visual) — testes são smoke (estrutura da figura:
painéis, nº de linhas de CP, linhas yline, nº de faixas por membro, cores). `matplotlib>=3.5` entra
em `dependencies` do `pyproject`. 210 testes (+8 test_plots.py, backend Agg), ruff limpo, notebook
`plots/01-plots` compila, build+twine PASS. Versões 0.7.0→0.8.0. **Fecha o item-2 do Ciclo 1**
(ensemble + visualização). **Falta do Ciclo 1:** só o item-3 (streaming/online + datasets de
benchmark/`loadfulldata`).

## M18 — framework online/streaming (item-3a do Ciclo 1) (0.9.0, 2026-11-26, branch `milestone-online`)
Port FIEL do framework online R (`har_online_memory`/`executor`/`sources`/`session`, ~1045 linhas) →
`src/pyharbinger/online.py` (OO). **Fontes:** `HarSourceSimulated` (replay de vetor/matriz/DataFrame),
`HarSourceDataframe` (seleção de colunas valor/timestamp), `HarSourceCallback` (pull por função) e
**`HarSourceKafka` como abstração SEM dependência de Kafka** (ideia do Eduardo): guarda a config do
broker e delega o consumo a um `collector` com `get_next()` (espelha o `python_collector`/reticulate
do R, refinado). Embarca `HarStreamCollector` (base abstrata) + `HarSimulatedCollector` (replay
gradual em memória, testável sem broker); Kafka real = subclasse do usuário (dep fica no código dele).
`HarSourceKafka`+`HarSimulatedCollector(data)` ≡ `HarSourceSimulated(data)` (saída de sessão idêntica). **Memória:** `HarMemoryFull`/
`HarMemorySliding(batches)`/`HarMemoryLastObservations(n)` + `har_memory_label`. **Execução:**
`HarOnlineRefitFull`/`HarOnlineDetectOnly`/`HarOnlineIncremental`. **Sessão:** `HarOnlineSession`
(métodos `.fit`/`.ingest`/`.step`/`.run`/`.is_finished`/`.collect_detection`/`.collect_trace`/
`.collect_batch_log`) orquestra warmup→batching→memória→trace (DP/DL). **idx 0-based** (R é 1-based) p/
casar com a convenção offline do pyharbinger. **Paridade R↔Python EXATA** (verificada via Rscript
sourcing dos 4 arquivos online + hcp_page_hinkley, série de 20 pts): eventos (0-based 2,8,15 = R 3,9,16),
detection_probability, detection_lag_batches/observations, batch_frequency/detection_frequency do trace,
nº de batches — idênticos em **full/sliding(2)/last_obs(4)** × **refit_full/detect_only** × **pull/push
(ingest)**. 229 testes, ruff limpo, notebooks `online/01-online`+`02-kafka` compilam, build+twine PASS.
Versões 0.8.0→0.9.0. **Breakthrough Kafka (ideia do Eduardo):** `HarSourceKafka` é abstração SEM
dependência — delega a um `collector.get_next()`; embarca `HarStreamCollector` (base) + `HarSimulatedCollector`
(testável sem broker); Kafka real = subclasse do usuário. **R-backportado (2.2.717, paridade total).**
0.9.0 publicada no PyPI + mesclada (HEAD `6edc773`).

## M19 — avaliação em streaming (item-3b do Ciclo 1) (0.10.0, 2026-11-26, branch `milestone-stream-eval`)
Port FIEL de `har_stream_eval`+`har_stream_experiment` → `src/pyharbinger/streaming.py`. **`HarStreamEval`**
(`.evaluate(trace, reference=None, probability_threshold=None)`): consome o trace do `collect_trace`, produz
`summary` (DP/DL: n_obs/n_detected/mean+median DP/mean+median lag_batches+observations/zero_lag_rate),
`by_observation`, e — com `reference` — `hard_metrics` via `HarEval` (idx do trace mapeado p/ um vetor
de detecção), e — com `probability_threshold` — `threshold_detection`+`threshold_hard_metrics`.
**`har_stream_experiment(detectors, source_factory, warmup_grid, batch_grid, memory_grid, executor, reference, mode)`**:
roda o grid (detector×warmup×batch×memória) com uma sessão fresca por célula (source_factory), retorna
`{runs, summary(DataFrame)}`. **Paridade R↔Python EXATA** (Rscript): summary (meanDP 0.15, meanLagO 2.0,
zero_lag 1.0), hard (TP2/FP1/FN1, acc 0.9, F1 0.6667), threshold detection (sum 3), e a tabela do grid
(n_batches 17/9, F1 0.6667) — idênticos. idx 0-based (R 1-based). 236 testes (+7 test_streaming.py), ruff
limpo, notebook `online/03-streaming-eval` compila, build+twine PASS. Versões 0.9.0→0.10.0. R backport NÃO
necessário (port fiel). **Falta do item 3:** só 3c (`united`+`loadfulldata`+datasets de benchmark) p/ fechar o Ciclo 1.

## M20 — datasets de benchmark (item-3c-i do Ciclo 1) (0.11.0, 2026-11-26, branch `milestone-benchmark-data`)
Mecanismo Eidolon (espelha pytspredit/tspredit/tspredbench). Exportador **`united/etl/py_export.R`** (no
repo `C:\Git\dal\united`): lê os `.RData` (mini em `data/`, full em `harbinger/`), achata cada lista-de-frames
em CSV tidy (`series` + colunas do frame, união de colunas p/ séries heterogêneas), escreve (a) **miniaturas
Python** (CSV, 1ª série × 30 linhas) em `pyharbinger/src/pyharbinger/data/united/<nome>.csv`, (b) **full
`.csv.gz`** em `united/python/<nome>.csv.gz` (hospedado p/ raw.githubusercontent), (c) `manifest.json`
{kind, columns, series_mini, n_series_full, full_rows, full_url}. **26 datasets** (Yahoo A1–A4, gecco,
MIT-BIH×4, NAB×6, oil_3w×7, UCR×4). pyharbinger `datasets`: `benchmark(nome)` (mini dict série→DataFrame),
`list_benchmarks`, `benchmark_url`, **`loadfulldata(nome)`** (urllib+gzip, SEM dep nova; baixa o full do
`united`) + **`examples_harbinger()`** (6 séries, CSV embarcado, colunas extra por série via `_load_collection`).
**Paridade exata** (valores escritos pelo R): gecco full = 10 séries × 279132 linhas; mini event=bool.
Tamanhos: maior gz 13MB (mit_bih), total `united/python/` 85MB; minis 117KB (embarcam no wheel). 255 testes
(+13: test_benchmark.py, loadfulldata testado via `file://` gz, sem rede/sibling-repo), ruff limpo, notebook
`datasets/02-benchmark` compila, build+twine PASS. Versões 0.10.0→0.11.0. **Falta só o item-3c-ii** (runner
`united()`) p/ fechar o Ciclo 1.

## M21 — Ciclo 2 início: HanrWavelet (MODWT nativo via pytspredit) (0.12.0, 2026-11-26, branch `milestone-wavelet`)
Abre o Ciclo 2. **Decisão do Eduardo:** EMD e Wavelet PRIMEIRO, **nativos reusando o pytspredit** (já
implementados lá sem libs externas) → **sem deps pesadas** (`EMD-signal`/`PyWavelets` não entram); deep =
só stub depois. `src/pyharbinger/decomposition.py`: **`HanrWavelet`** = port fiel de `hanr_wavelet.R`,
reusa `pytspredit.wavelet.modwt` (MODWT nativo) em vez de R `wavelets`; soma as bandas de detalhe →
pipeline har padrão (L2/gaussian/firstgroup); `n_levels` default `floor(log2(n))` (= R). **Paridade EXATA
nas 10 séries `examples_anomalies`** (pytspredit modwt reproduz `wavelets::modwt`). Filtros haar/d4/la8/
bl14/c6. Sem dep nova, **sem backport R necessário** (R já é faithful). 272 testes (+13 test_decomposition.py),
ruff limpo, notebook `anomaly/02-wavelet` compila, build+twine PASS. Versões 0.11.0→0.12.0. **NEXT:** EMD
family (`HanrEmd`/`HanrRemd`/`HanrRtad`) reusando `pytspredit.emd` (eemd) — R usa hht::CEEMD (backend
diferente) → decidir faithful-via-backport (dropar hht no R) vs ++.

---

## Deep ++ externo — pydaltoolboxdp 0.6.0 local (2026-11-28)

`HanAutoencoder` e `HcpWaypoint` foram implementados no pacote de extensão
`pydaltoolboxdp`, ambos especializando diretamente `pyharbinger.Harbinger`. A decisão mantém
torch fora do núcleo pyharbinger e evita stubs públicos ou implementações duplicadas.
O gate contra o R harbinger foi exato a `1e-7` para resíduos, eventos e `tau`; os 12 exemplos
concretos Deep ++ foram transferidos do harbinger para daltoolboxdp e ganharam pares Python.
Não houve alteração de código ou dependência no pyharbinger.

## M22 — Ciclo 2: família EMD (`HanrEmd`, `HanrRtad`, `HanrRemd`) via pytspredit (0.13.0, 2026-11-28, branch `milestone-emd`)
`src/pyharbinger/decomposition.py`: implementa os três detectores EMD reusando o EMD determinístico
nativo `pytspredit.emd.emd` (sem dep externa `hht`/`EMD-signal`): **`HanrEmd`** (IMF de mais alta
frequência + `har_candidate_selection_highgroup`), **`HanrRtad`** (seleção de IMFs por curvatura
máxima de rugosidade via `FitCurvatureMax`, 1ª diferença + normalização por dispersão local móvel
centrada) e **`HanrRemd`** (curvatura mínima da rugosidade acumulada via `FitCurvatureMin` +
`TsArima(auto="aicc")` + `har_deviation_l1`/`har_filter_ratio` + neutralização do warm-up
`max(p, d+1, q)` antes das estatísticas, eliminando o transiente difuso do statsmodels).
**Paridade R↔Python:** `HanrEmd` e `HanrRtad` **EXATOS 10/10** em `examples_anomalies` contra o R
(`emd_native.R`, SoftED-F1 RTAD = 7.7359 em ambos); **`HanrRemd` PASSA o gate Ação 1++** com
SoftED-F1 soma/10 = **8.1327** > R `hanr_remd` (`hht::CEEMD`) **7.6020**. **Backport R concluído
(`8c20ef60`, Boeing `2.2.727`, pushed):** `hanr_remd.R` migrado para `.har_ceemd` (com guardas
`sd_fd == 0` e `nimf < 4`), SoftED-F1 R sobe para **8.0303** (7/8 séries limpas idênticas ao Python),
e `hht` 100% removido de DESCRIPTION/NAMESPACE. `test_decomposition.py` expandido (+33 testes, 289
total), notebook `anomaly/03-emd` compilado, ruff + pytest + build + twine verdes. Versões
0.12.0→0.13.0 (branch `milestone-emd` publicada). **Próximo:** Motif/discord por matrix profile
(`HmoMp`/`HdisMp`).

## M23 — Ciclo 2: Matrix Profile Keogh++ nativo (`HmoMp`, `HdisMp`) em NumPy puro (0.14.0, 2026-11-28, branch `milestone-mp`)
`src/pyharbinger/matrix_profile.py`: releitura **Keogh++** (Opção B, decidida com o Eduardo após
diagnóstico empírico de que o R `tsmp` ignorava `qtd`, puxava 3 vizinhos espúrios por discord e
rotulava discords como `"motif"`). Implementação **100% nativa em NumPy puro** (zero dependência
`stumpy`/`numba`, sem extra `[motif]`): motor único STOMP/MASS via `np.fft.rfft` e produto escalar
deslizante, expondo `mp_`, `mpi_` e `av_` na instância para futuras extensões `++`. **`HmoMp`:**
aplica Flatness Annotation Vector (Dau & Keogh 2017, *Matrix Profile V* §3.1) e respeita `qtd`
(mínimo de ocorrências) + `n_motifs=1` default. **`HdisMp`:** definição pura de discord do Keogh
(sem vizinhos espúrios, `type="discord"`) + Complexity Annotation Vector (Batista & Keogh 2014;
Dau & Keogh 2017 §3.2) + seleção adaptativa via `har_outliers` quando `qtd=None` (ou Top-K com
`qtd=k`). **Gate Ação 1++ PASSOU** em `examples_anomalies` (10 séries, `w=10`): Top-1 AV **5.0905**
/ Adaptativo AV **4.9302** > R `tsmp` legado **3.2610** (+51–56%). Documentação completa
referenciando a linhagem Keogh (2005/2014/2016/2017). **Backport R concluído (`3ad69b5e`,
`2.2.737`):** motor STOMP/MASS nativo em base R (`R/mp_native.R`), `hmo_mp.R`/`hdis_mp.R` alinhados
ao Keogh++ (SoftED-F1 `hdis_mp` = **4.9302** Adaptativo / **5.0905** Top-1, idêntico ao Python), e
**`tsmp` 100% removido** de DESCRIPTION/NAMESPACE. `test_matrix_profile.py` (+6 testes), notebook
`symbolic/02-matrix-profile` compilado, ruff + pytest + build + twine verdes. Versões 0.13.0→0.14.0.
**Próximo:** GARCH (`HanrGarch`/`HcpGarch`).

## M24 — Ciclo 2: GARCH++ nativo (`HanrGarch`, `HcpGarch`) em NumPy/SciPy (0.15.0, 2026-11-28, branch `milestone-garch`)
`src/pyharbinger/garch.py`: estimador **ARMA(1,1)-GARCH(1,1) MLE nativo** em NumPy/SciPy
(`L-BFGS-B` com parametrização suave na região estacionária $\alpha+\beta<1$, zero dependência
`arch`, sem extra `[garch]`; Engle 1982; Bollerslev 1986). Expõe `resid_`, `sigma_`, `std_resid_`
e `params_`. **`HanrGarch`:** resíduos padronizados $z_t = \varepsilon_t/\sigma_t$ no pipeline
Harbinger — **Gate Ação 1++ PASSOU** em `examples_anomalies` (**8.6722** > R `rugarch` **8.0372**).
**`HcpGarch++`:** une segmentação binária BIC em $\log(\sigma_t^2)$ (Inclán & Tiao 1994;
Kokoszka & Leipus 2000) com ChangeFinder-GARCH sobre $z_t$ — **Gate Ação 1++ PASSOU** em
`examples_changepoints` (**2.6444** > R `rugarch` **2.3733**; `increasing_amplitude` = 0.9556).
`test_garch.py` (+6 testes), notebook `anomaly/04-garch` compilado, ruff + pytest + build + twine
verdes. **Backport R concluído (`2.2.747`, pushed):** motor `garch_native.R` em base R
(`stats::optim L-BFGS-B`), paridade exata a 4 casas decimais com Python (**8.6722** / **2.6444**),
e **`rugarch` 100% removido** de DESCRIPTION/NAMESPACE. Versões 0.14.0→0.15.0 (branch
`milestone-garch` publicada). **Próximo:** DTW (`HanctDtw`) — fecha o Ciclo 2!

## M25 — Ciclo 2 FECHADO: DTW+DBA nativo (`HanctDtw`) em NumPy puro (0.16.0, 2026-11-28, branch `milestone-dtw`)
`src/pyharbinger/clustering.py`: implementa **`HanctDtw`** **100% nativo em NumPy** (zero dep
`dtaidistance`/`tslearn`, sem extra `[dtw]`): distância DTW com banda opcional de Sakoe-Chiba
(Sakoe & Chiba 1978; Berndt & Clifford 1994), inicialização determinística por quantis das médias
de janela e atualização de centroides via **DBA** (*DTW Barycenter Averaging*, Petitjean et al.
2011). Usa distância DTW real tanto no `fit` quanto no `detect` (corrigindo o fallback Euclidiano
do `hanct_dtw.R` legado). **Backport R concluído (`2.2.757`):** `R/dtw_native.R` + `R/hanct_dtw.R`,
**paridade R↔Python EXATA 10/10** em `examples_anomalies` para `seq=1` (SoftED-F1 **4.7341**) e
`seq=4` (**2.4143**), e **`dtwclust` 100% removido** de DESCRIPTION/NAMESPACE. `test_clustering.py`
expandido (+17 testes), notebook `anomaly/05-dtw` compilado, ruff + pytest + build + twine verdes.
Versões 0.15.0→0.16.0. **Ciclo 2 100% FECHADO!** Próximo passo: **Fechamento / Maturidade (Beta)**
conforme `planejamento.md` item 10.

## M26 — Maturidade M3: paridade formal R↔Python (`develop/parity/` + `tests/test_quality_*`) (2026-11-28, branch `milestone-m3-parity`)
Espelha o backfill M3 de `pydaltoolbox`/`pytspredit`. Criados **7 geradores R** em
`develop/parity/{core,anomalies,changepoints,clustering_mv,symbolic_mp,ensemble_online,datasets}.R`
rodando sobre o R `harbinger 2.2.757` (`pkgload::load_all` limpo, sem os 7 pacotes removidos) para
congelar 7 arquivos `*_ref.json`, pareados com **7 guards R-free** em `tests/test_quality_*.py`
(**63 novos testes de paridade**, total **381 testes verdes**, ruff limpo):
- `core`: `mas`, desvios L1/L2/Huber, 6 filtros, seleção `firstgroup`/`highgroup`, `HarEval` e `HarEvalSoft` (exato ≤1e-6/1e-9).
- `anomalies`: 15 detectores `Hanr*` nas 10 séries `examples_anomalies` (8 exatos; 4 híbridos FFT-ruptures exatos em `simple` + F1; `HanrGarch` F1 exato 8.6722; `HanrArima`/`HanrRemd` F1 ≥ R).
- `changepoints`: 13 detectores `Hcp*` nas 7 séries `examples_changepoints` (10 exatos incl. `HcpGarch++`, `HcpBocpd`, `HcpJoinpoint`; 3 `ruptures` por F1).
- `clustering_mv`: `HanctDtw` (`seq=1` e `seq=4`, exato 10/10), `HmuPca` e `HancMl` (`ClaKnn`) exatos.
- `symbolic_mp`: `TransSax`/`TransXsax`, `HmoSax`/`HmoXsax`/`HdisSax` (exato 3/3) e `HdisMp` Keogh++ nativo (exato 10/10, 4.9302/5.0905).
- `ensemble_online`: `HarEnsemble` (4 séries), `HarOnlineSession` + `HarStreamEval` exatos.
- `datasets`: checksums elemento-a-elemento dos 4 conjuntos embarcados (`examples_*`).
Atualizado `develop/parity.md` §4/§7. **Próximo:** M2 (exemplos 1:1 com plots) → M6 (auditoria de crédito) → M4 (Beta `0.17.0`).

## M3 — Paridade formal R↔Python retroativa (`develop/parity/` + `tests/test_quality_*`) (2026-11-28, branch `milestone-m3-parity`)
Espelha o M3 do `pytspredit` e `pydaltoolbox`. Criados 7 geradores R (`pkgload::load_all` sobre R
`harbinger 2.2.757` limpo, sem os 7 pacotes removidos) → 7 JSONs congelados em `develop/parity/`
+ 7 guards **R-free** em `tests/test_quality_<fam>.py` (**63 testes de paridade verdes**, 381 no
total, `ruff` limpo):
- `core`: `mas`, desvios L1/L2/Huber, 6 filtros, seleção `firstgroup`/`highgroup`, `HarEval` + `HarEvalSoft`.
- `anomalies`: 15 detectores (`fft`, `histogram`, `fbiad`, `fft_sma`, `wavelet`, `emd`, `rtad`, `ml_knn` exatos 10/10; `garch` SoftED-F1 exato 8.6722; `fft_*` e `arima`/`remd` por SoftED-F1).
- `changepoints`: 13 detectores (`page_hinkley`, `cf_lr`, `scp`, `joinpoint`, `chow`, `gft`, `cf_arima`, `cf_ets`, `bocpd`, `garch` exatos; `amoc`/`binseg`/`pelt` por SoftED-F1).
- `clustering_mv`: `HanctDtw` (`seq=1` e `seq=4` exatos 10/10), `HmuPca`, `HancMl` (`ClaKnn`).
- `symbolic_mp`: `TransSax`/`TransXsax`, `HmoSax`/`HmoXsax`/`HdisSax` (3/3 exatos), `HdisMp` nativo Keogh++ (10/10 exato + SoftED-F1).
- `ensemble_online`: `HarEnsemble`, `HarOnlineSession`, `HarStreamEval`.
- `datasets`: checksums elemento-a-elemento de `examples_anomalies`, `examples_changepoints`, `examples_motifs` e `examples_harbinger`.
`parity.md` §4 e §7 atualizados.

## M2 — Exemplos 1:1 com plots (`notebooks/` + `examples/`) (2026-11-28, branch `m2-examples`)
Expandidos os 19 notebooks ad-hoc para um espelho **1:1 completo de `harbinger/examples/`**:
**97 notebooks executáveis + 10 `README.md`** distribuídos nas 9 categorias (`tutorial` 10,
`general` 8, `datasets` 6, `transformations` 3, `anomalies` 32, `change_point` 16, `motifs` 9,
`online` 7, `custom` 6) + `README.md` raiz. Todos os 107 documentos foram renderizados via
`notebooks/conversor.py` (atualizado para injetar `src/` no `sys.path` durante a execução)
gerando **165 figuras PNG** (`har_plot`, `har_ensemble_plot`, `har_ensemble_plot_models`) com
**0 falhas e 0 links quebrados**.

## Back-impl final: AMOC/BinSeg/PELT nativos (remove `ruptures`/`changepoint`) + MODWT nativo no R (remove `wavelets`) (2026-11-28, branch `native-cpt-wavelet`)
- **Python (`src/pyharbinger/_cpt_native.py`):** motor puro NumPy com somas prefixadas O(1) para
  AMOC, BinSeg e PELT (custo Gaussiano mean+variance e mean-only SSE; PELT com penalidade LWZ e
  `min_size=5` → SoftED-F1 **1.7545** vs R `changepoint` 1.0878 e `ruptures` 0.8508). Removida a
  dependência `ruptures` de `pyproject.toml` (fim do atrito de wheel no Python 3.14).
- **R (`c:\Git\dal\harbinger`, `2.2.767` — pendente commit/push com OK do Eduardo):** criado
  `R/cpt_native.R` (espelho 1:1 de `_cpt_native.py`) para `hcp_{amoc,binseg,pelt}` e os 4 híbridos
  `hanr_fft_{amoc,binseg}*`, e MODWT nativo alinhado ao `tspredit`/`pytspredit` em `R/hanr_wavelet.R`.
  Removidos `changepoint` e `wavelets` de `DESCRIPTION`/`NAMESPACE` (**9/9** pacotes externos de
  algoritmo removidos do R `harbinger`).
- **Paridade:** promovidos `HcpAmoc`/`HcpBinseg`/`HcpPelt` (7/7 exato) e os 4 híbridos FFT (10/10
  exato) + `HanrWavelet` (10/10 exato) para guards exatos em `tests/test_quality_{changepoints,anomalies}.py`.

## M6 + M4 — Auditoria de crédito Py+R e Metadados Beta (`0.17.0`) (2026-11-28, branch `m6-m4-beta`)
- **M6 (Auditoria de crédito):** adicionados `Theory` + `References:` + `Porting:` em todas as
  classes de algoritmo/núcleo restantes em `pyharbinger` (`HanrMl`, `HanrFft*`, `HanrHistogram`,
  `HanrFbiad`, `HcpKswin`, `HcpPageHinkley`, `HcpCfLr`, `HcpScp`, `HcpJoinpoint`, `HancMl`,
  `HanctKmeans`, `HmuPca`, `HarEnsembleFuzzy`, `HarEval`, `HarEvalSoft`, `Harbinger`), removidas
  menções residuais a dependências em docstrings, e adicionados `@references` faltantes no R
  (`hanr_fft_amoc_cusum.R`, `hcp_cf_lr.R`) + limpeza de `@description` em `hcp_{amoc,binseg,pelt}.R`.
- **M4 (Metadados Beta):** promovido `pyharbinger` para `0.17.0` (`Development Status :: 4 - Beta`,
  `maintainers` + `authors` completos alinhados a `DESCRIPTION` do R).

## Uniformização da paridade R↔Python — Fase D (2026-12-05)
- **Alinhamento ao padrão canônico (Perfil R):** alinhada a legenda de veredictos em
  `develop/parity.md §6` à legenda compartilhada dos ports DAL (`exact` / `near-exact` /
  `backend` / `stochastic` / `quality` / `value-wise` / `selected-set` / `structural` / `++` /
  `✨` / `🐞`), fechando a **Fase D** da uniformização (`../../pydaltoolbox/develop/parity-uniformizacao.md`).
  Commit `526d5a6`.
- **Ritual de paridade committada (Fase F2):** incorporado aos princípios permanentes de
  `develop/planejamento.md`. Sem mudança de código nem publicação.

## Estado atual (o resto está em `planejamento.md`)
- **pyharbinger:** **1.0.737** (Production/Stable, numeração Boeing), atualização institucional
  `CEFET/RJ → UFCIRJ` aplicada, exemplos 1:1 com plots, paridade R↔Python formalizada e
  uniformizada (**Fase D** concluída). Deep concluído externamente em `pydaltoolboxdp`.
- **R harbinger:** **2.2.777**, tendo largado **9/9 pacotes externos de algoritmo** (PELT/BinSeg/
  AMOC e MODWT nativos). Submissão ao CRAN = Eduardo.
- `main` é a única branch de código.


## Governança unificada de documentação/paridade e alinhamento Boeing — 2.2.787 (2026-12-06)

- Adotada a autoridade única `develop/documentation_authority.md` e consolidada a paridade em duas camadas (Design/API + Behavioral) no único `develop/parity.md` (removido `mapeamento.md`).
- Padronizados logo, badges dinâmicos (incluindo `img.shields.io/pypi/dm/pyharbinger`) e `[project.urls]` (`Examples`) sem versões fixas no `README.md`.
- Formalizada a política de versionamento Boeing conduzida pelo Python e alinhada a versão para **2.2.787** (+1 sequência Boeing sobre o R 2.2.777).

## Auditoria completa de paridade 3 camadas e contract guard (2026-12-07)

- Separada a norma canônica de 3 camadas (`develop/parity.md`, com kickoff gate §0 e verificação bilateral de `@references` no R) do registro de execução (`develop/parity_result.md`).
- Adicionado o guard automatizado da Camada 3 em `tests/test_quality_contract.py` (`__all__`, frases proibidas, seções `Parameters`/`References`/`Porting`, integridade dos 97 exemplos renderizados e 165 PNGs, badges dinâmicos do `README.md` e checagem bilateral de `@references` no R).
- Corrigidas seções `References` e/ou `Parameters` a nível de classe em 8 classes (`HanrWavelet`, `TransSax`, `TransXsax`, `HmoSax`, `HmoXsax`, `HdisSax`, `HarEnsemble`, `HarEnsembleFuzzy`), removida frase proibida no `README.md`, atualizado o total de exports R no `parity_result.md` (`76 → 78`) e adicionado `pythonpath = ["src"]` em `pyproject.toml`.
- Verificação completa verde: **381 testes** (`pytest`) + `test_quality_contract.py` + `ruff check src tests`.
- **Alinhamento bilateral 1:1 de referências R↔Python (44/44 classes):** removida frase proibida (`"native implementation"`) em `harbinger/R/hmo_mp.R`, pareadas todas as 28 divergências de citações/DOIs entre Python (`src/pyharbinger/*.py`) e R (`harbinger/R/*.R` — 21 arquivos atualizados), regenerados os 21 `.Rd` via `roxygen2::roxygenise()`, com **0** divergências de anos/DOIs e **0** frases proibidas em ambos os repositórios.

## 2.3.727 — backend simbólico adaptativo otimizado (2026-12-22)

- Mantida a sequência Boeing (`2.3.717 → 2.3.727`).
- XSAX e LEMOD passaram a selecionar alfabetos com códigos inteiros compactos, contagem de
  linhas numéricas e uma grade mestra compartilhada de cortes quantílicos; palavras textuais
  são materializadas somente para o alfabeto escolhido. A paridade comportamental foi
  preservada por testes diferenciais das primitivas e dos detectores.
- O controle PCA-XSAX permanece deliberadamente fora da biblioteca: sua implementação Python
  vive apenas no repositório experimental `2026-msc-luiz`, assim como a referência R.
- Corrigido o contrato de integridade dos exemplos (`98 → 99`) após a inclusão do exemplo
  customizado SCAMP. Essa era a única falha nos workflows `pytest` e `test-coverage` do commit
  `28f9325`; o workflow de empacotamento já estava verde.

## 2.3.737 — SAX clássico vetorizado com paridade exata (2026-12-22)

- Mantida a sequência Boeing (`2.3.727 → 2.3.737`).
- `HmoSax` passou a construir janelas e palavras vetorialmente, calcular a entropia histórica
  somente para palavras recorrentes elegíveis e aplicar exclusão temporal por máscaras, sem as
  milhares de filtragens intermediárias em pandas.
- A ordem histórica de desempate por entropia foi preservada bit a bit. Em uma série MIT-BIH de
  50k, as 2.542 posições e palavras mantiveram hashes idênticos, enquanto o tempo local caiu de
  2,26 s para 0,29 s (7,9 vezes).
- Um teste diferencial reconstrói o algoritmo anterior e exige igualdade exata de posições e
  palavras. A suíte completa, o lint e a construção dos artefatos permaneceram verdes.



## Paridade `tcpd`/`tssb` e auditoria `develop/` (2026-12-28)

- Travada a paridade elemento-a-elemento (≤1e-9) das novas miniaturas UniTED `tcpd` e `tssb`
  (commits `772872a` no Python e `27137f11` no R) em `develop/parity/datasets.R` →
  `datasets_ref.json` → `tests/test_quality_datasets.py` (27 benchmarks no manifest).
- Confirmada a paridade do contrato de `hcp_waypoint` (`retrain`, `isolate_buffer`, `cooldown`
  e telemetria operacional dos commits R `ea942998`/`08b9975a`) com `pydaltoolboxdp.HcpWaypoint`.
- Sincronizados `develop/planejamento.md` (`harbinger 2.3.737`) e `develop/parity_result.md`
  (`HcpAmoc`/`HcpBinseg`/`HcpPelt` nativos exatos 7/7, 27 benchmarks UniTED).

## 2.3.747 — Curadoria UniTED (29 datasets), `smd`/`psm` e suíte sintética `multiregime*` (2026-12-28)

- Mantida a sequência Boeing (`2.3.737 → 2.3.747`) alinhada em `pyharbinger` (`pyproject.toml`,
  `__init__.py`) e `harbinger` (`DESCRIPTION`).
- **Taxonomia explícita por tarefa/sabor (29 datasets UniTED):** todos os 27 sabores originais
  preservados como datasets distintos (`oil_3w_Type_*`, `nab_*`, `A1..A4Benchmark`, `ucr_*`,
  `mit_bih_{50k,350k,650k}`, `gecco`, `tcpd`, `tssb`) + adição de `"tasks"` no `manifest.json`
  e `datasets.list_benchmarks(task=...)` / `datasets.benchmark_tasks(name)` em Python.
- **Benchmarks multivariados de anomalia (`smd` e `psm`):** ETL reproduzível em
  `united/etl/{smd,psm}/` + `publish_mv_datasets.R` gerando artefatos completos (`smd`: 38×28.479
  = 1.082.202 linhas; `psm`: 25×87.841 = 2.196.025 linhas) + miniaturas de 30 linhas no
  `harbinger` e `pyharbinger`, documentados com `@references`/DOI (Su et al. KDD 2019; Abdulaal
  et al. KDD 2021).
- **Suíte sintética multirregime (`examples_harbinger`, 11 séries):** auditoria completa do
  livro `TSED` preservando 100% das chaves usadas (`complex`, `nonstationarity`,
  `global_temperature_*`, `seattle_*`, `mitdb102`, `tt_warped`, `simple`); ETL determinístico
  em `united/etl/synthetic/01-build_examples_harbinger.R` adicionando 5 sabores multirregime
  com `multiregime` em 1º lugar (`multiregime`, `multiregime_trend_season`,
  `multiregime_drift_volatility`, `multiregime_motif_discord`, `multiregime_multivariate`),
  sincronizados em R e Python com paridade exata ≤ 1e-9 (`datasets.R` → `datasets_ref.json` →
  `test_quality_datasets.py`).
- **Exemplos re-renderizados em R e Python:** `01-orientation-examples_harbinger` e
  `06-domain-gecco` atualizados e re-renderizados nos dois repositórios (99/99 exemplos
  intactos); `TSMD` (PVLDB 2025) registrado em `develop/planejamento.md` aguardando retorno do
  servidor ENS-Cachan ou cópia local.
- **Renomeação didática de chaves de séries sintéticas (alinhada ao livro `TSED`):**
  `examples_anomalies` (`simple` → `point_anomaly`, `tt` → `train_test`, `tt_warped` →
  `train_test_warped`), `examples_changepoints` (`simple` → `mean_shift`, `complex` →
  `multiregime`) e `examples_motifs` (`simple` → `synthetic_motif`), propagada em `united`,
  `harbinger`, `pyharbinger` e `C:\Git\eogasawara\TSED`.
