# Dataset Examples

Benchmark archives and domain collections shipped as embedded Eidolon miniatures (`datasets.benchmark()`) with on-demand full archives via `datasets.loadfulldata()`. Each flavor (such as `oil_3w_Type_1`..`oil_3w_Type_8`, each NAB sub-corpus, Yahoo `A1`..`A4`, UCR domains, and MIT-BIH scales) is packaged as its own distinct dataset.

## Task Taxonomy (29 UniTED Datasets)

| Task | Datasets (`datasets.list_benchmarks(task=...)`) |
|---|---|
| **Univariate Anomaly** (`anomaly`) | `A1Benchmark`, `A2Benchmark`, `A3Benchmark`, `A4Benchmark`, `nab_artificialWithAnomaly`, `nab_realAWSCloudwatch`, `nab_realAdExchange`, `nab_realKnownCause`, `nab_realTraffic`, `nab_realTweets`, `ucr_ecg`, `ucr_int_bleeding`, `ucr_nasa`, `ucr_power_demand`, `gecco`, `smd`, `psm` |
| **Multivariate Anomaly** (`multivariate_anomaly`) | `gecco`, `smd`, `psm`, `oil_3w_Type_1`, `oil_3w_Type_2`, `oil_3w_Type_4`, `oil_3w_Type_5`, `oil_3w_Type_6`, `oil_3w_Type_7`, `oil_3w_Type_8` |
| **Change Point** (`changepoint`) | `tcpd`, `tssb`, `oil_3w_Type_1`, `oil_3w_Type_2`, `oil_3w_Type_4`, `oil_3w_Type_5`, `oil_3w_Type_6`, `oil_3w_Type_7`, `oil_3w_Type_8`, `A3Benchmark`, `A4Benchmark` |
| **Motifs** (`motif`) | `mit_bih_50k`, `mit_bih_350k`, `mit_bih_650k` |
| **Discords** (`discord`) | `ucr_ecg`, `ucr_int_bleeding`, `ucr_nasa`, `ucr_power_demand` |

## Benchmarks
- [Yahoo Webscope S5](01-benchmarks-yahoo_benchmarks.md) — `A1Benchmark` through `A4Benchmark` (anomalies; `A3`/`A4` also include change points).
- [NAB (Numenta Anomaly Benchmark)](02-benchmarks-nab.md) — 6 distinct streaming corpora (1 synthetic + 5 real-world).
- [UCR Anomaly Archive](03-benchmarks-ucr.md) — 4 domain datasets (ECG, internal bleeding, NASA, power demand).

## Domain collections
- [MIT-BIH Arrhythmia](04-domain-mit_bih.md) — 3 standardized motif-labeled benchmark scales (`50k`, `350k`, `650k`).
- [Oil 3W](05-domain-oil_3w.md) — 7 distinct multivariate oil-well fault-type datasets (`Type_1`, `Type_2`, `Type_4`..`Type_8`, change points & multivariate anomalies).
- [GECCO](06-domain-gecco.md) — multivariate water-quality monitoring benchmark.
