# <img src='https://raw.githubusercontent.com/cefet-rj-dal/harbinger/master/inst/logo.png' alt='Harbinger logo' align='centre' height='150' width='129'/> pyharbinger

[![PyPI version](https://img.shields.io/pypi/v/pyharbinger.svg)](https://pypi.org/project/pyharbinger/)
[![PyPI Downloads](https://img.shields.io/pypi/dm/pyharbinger)](https://pypi.org/project/pyharbinger/)
[![Python versions](https://img.shields.io/pypi/pyversions/pyharbinger.svg)](https://pypi.org/project/pyharbinger/)
[![GitHub Stars](https://img.shields.io/github/stars/cefet-rj-dal/pyharbinger?logo=Github)](https://github.com/cefet-rj-dal/pyharbinger)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/cefet-rj-dal/pyharbinger/blob/main/LICENSE)

Python port of the R [harbinger](https://github.com/cefet-rj-dal/harbinger) — a **framework
for time series event detection** (anomalies, change points, and motifs/discords), built on
the DAL Toolbox *Experiment Line*.

`pyharbinger` unifies many detection methods under one interface (`fit` → `detect` →
`evaluate`) and a common evaluation protocol, so different detectors can be compared fairly —
combining classic scientific libraries (scikit-learn, numpy, pandas, scipy) with self-contained
event-detection algorithms.

It is the capstone of the DAL Python family:

- Builds on **[pydaltoolbox](https://github.com/cefet-rj-dal/pydaltoolbox)** (foundation) and
  **[pytspredit](https://github.com/cefet-rj-dal/pytspredit)** (time series prediction) — its
  regressors power the forecasting-based anomaly detectors.

## Installation

```bash
pip install pyharbinger
```

## Quickstart

```python
from pyharbinger import HanrFft, HarEval, datasets

# a labeled example series (one injected anomaly)
dataset = datasets.examples_anomalies()["point_anomaly"]
serie, event = dataset["serie"], dataset["event"]

# fit -> detect -> evaluate
model = HanrFft().fit(serie)
detection = model.detect(serie)
print(detection[detection["event"]])

metrics = model.evaluate(detection, event)
print(metrics["confMatrix"])
print("F1:", metrics["F1"])
```

## What's included

Every detector extends `Harbinger` and returns a detection table with columns
`idx` / `event` / `type` (`"anomaly"`, `"changepoint"`, `"discord"` or `""`).

| Group | Classes |
|---|---|
| **Core** | `Harbinger` (base contract), deviation / filter / candidate-selection utilities |
| **Evaluation** | `HarEval` (hard), `HarEvalSoft` (SoftED, soft matching via the Hungarian algorithm) |
| **Anomaly** | `HanrMl` (forecasting residuals, wraps a pytspredit regressor), `HanrArima` (ARIMA residuals, reuses the DAL ARIMA), `HanrFft`, `HanrFftAmoc`, `HanrFftBinseg`, `HanrFftAmocCusum`, `HanrFftBinsegCusum`, `HanrFftSma` (adaptive FFT-selected moving average), `HanrHistogram`, `HanrFbiad`, `HanrEmd`, `HanrRemd`, `HanrRtad`, `HanrWavelet` (native MODWT, reuses pytspredit), `HanrGarch` |
| **Change point** | `HcpAmoc`, `HcpBinseg`, `HcpPelt`, `HcpKswin`, `HcpPageHinkley`, `HcpCfLr`, `HcpScp`, `HcpJoinpoint`, `HcpChow`, `HcpGft`, `HcpCfArima`, `HcpCfEts`, `HcpGarch`, `HcpBocpd` |
| **Clustering** | `HanctKmeans`, `HanctDtw` (anomalies / discords) |
| **Classification** | `HancMl` (supervised; wraps a pydaltoolbox classifier) |
| **Multivariate** | `HmuPca` (PCA reconstruction error) |
| **Motifs & Discords** | `HmoMp`, `HdisMp` (Matrix Profile), `TransSax` / `TransXsax` (symbolic encoding), adaptive `HmoXsax`, latent `HmoLemod` (PCA autoencoder by default), `HmoSax`, and `HdisSax` |
| **Ensemble** | `HarEnsemble` (majority vote), `HarEnsembleFuzzy` (fuzzy consensus) |
| **Plotting** | `har_plot`, `har_ensemble_plot`, `har_ensemble_plot_models` (matplotlib) |
| **Online / streaming** | `HarOnlineSession` + sources (`HarSourceSimulated`/`HarSourceDataframe`/`HarSourceCallback`/`HarSourceKafka` + collector seam), memory policies, execution strategies; `HarStreamEval` + `har_stream_experiment` |
| **Datasets** | `datasets.examples_anomalies()`, `datasets.examples_changepoints()`, `datasets.examples_motifs()`, `datasets.examples_harbinger()`; benchmark collection via `datasets.benchmark()` / `datasets.loadfulldata()` (Yahoo, gecco, MIT-BIH, NAB, oil_3w, UCR) |

Detectors accept a univariate series or, for the multivariate ones, a
`DataFrame` with one column per variable.

## Guided Tutorial Track

If you are new to `pyharbinger`, start with the guided tutorials in the
[GitHub examples collection](https://github.com/cefet-rj-dal/pyharbinger/blob/main/examples/README.md):

- [Tutorials](https://github.com/cefet-rj-dal/pyharbinger/blob/main/examples/tutorial/README.md) — a
  10-part sequential learning path covering first contact with the package, data inspection,
  plotting, baseline anomaly detection, model-based detection, evaluation, change points,
  smoothing, symbolic encodings, and motif discovery.

## Thematic Example Collections

If you already know the basic `fit` → `detect` → `evaluate` workflow, jump directly to any
thematic example collection on GitHub:

- [General examples](https://github.com/cefet-rj-dal/pyharbinger/blob/main/examples/general/README.md) — orientation datasets, deviation measures, filter criteria, candidate selection, and hard/soft evaluation.
- [Dataset examples](https://github.com/cefet-rj-dal/pyharbinger/blob/main/examples/datasets/README.md) — benchmark archives (Yahoo, NAB, UCR) and domain collections (MIT-BIH, Oil 3W, GECCO).
- [Transformation examples](https://github.com/cefet-rj-dal/pyharbinger/blob/main/examples/transformations/README.md) — moving-average smoothing (`mas`) and symbolic encodings (`TransSax`, `TransXsax`).
- [Anomaly examples](https://github.com/cefet-rj-dal/pyharbinger/blob/main/examples/anomalies/README.md) — baseline, spectral, decomposition, statistical, ML regression, supervised classification, clustering, discord, ensemble, and multivariate anomaly detectors. Deep-learning detectors (`HanAutoencoder`) live in `pydaltoolboxdp`.
- [Change-point examples](https://github.com/cefet-rj-dal/pyharbinger/blob/main/examples/change_point/README.md) — single-break, multiple-break, structural-break, ChangeFinder, volatility, window, BOCPD, ensemble, and streaming drift detectors. Deep-learning `HcpWaypoint` lives in `pydaltoolboxdp`.
- [Motif examples](https://github.com/cefet-rj-dal/pyharbinger/blob/main/examples/motifs/README.md) — Matrix Profile (`HmoMp`, `HdisMp`) and symbolic (`HmoSax`, `HmoXsax`, `HdisSax`) motif and discord discovery.
- [Online examples](https://github.com/cefet-rj-dal/pyharbinger/blob/main/examples/online/README.md) — streaming sources, online sessions, memory policies, execution strategies, stream evaluation, experiment grids, and the dependency-free Kafka collector seam.
- [Custom examples](https://github.com/cefet-rj-dal/pyharbinger/blob/main/examples/custom/README.md) — extending `pyharbinger` with custom transformations, anomaly/sequence/change-point/motif detectors, and custom evaluators.

## Main Capabilities

- **Unified abstractions** for event detectors, transformations, ensembles, evaluators, online sessions, and data sources.
- **Anomaly detection** through statistical, spectral, decomposition, residual, machine-learning, supervised classification, clustering, discord, ensemble, and multivariate approaches.
- **Change-point detection** through single-break, multiple-break, structural-break, probabilistic (BOCPD), volatility (GARCH), ChangeFinder, window, ensemble, and streaming/online approaches.
- **Motif and discord discovery** using Matrix Profile, adaptive XSAX, and LEMOD with a configurable autoencoder representation (PCA by default).
- **Time series transformations** including moving-average smoothing (`mas`), SAX, and extended SAX (`TransSax`, `TransXsax`).
- **Evaluation and visualization** with hard (`HarEval`) and soft (`HarEvalSoft` / SoftED) evaluation protocols, plotting utilities (`har_plot`, `har_ensemble_plot`), and reproducible streaming experiments (`HarOnlineSession`, `HarStreamEval`).

## Related DAL projects

- [pydaltoolbox](https://github.com/cefet-rj-dal/pydaltoolbox) — foundation (Python)
- [pytspredit](https://github.com/cefet-rj-dal/pytspredit) — time series prediction (Python)
- [daltoolbox](https://github.com/cefet-rj-dal/daltoolbox) / [tspredit](https://github.com/cefet-rj-dal/tspredit) / [harbinger](https://github.com/cefet-rj-dal/harbinger) — R originals
- [Data Analytics Lab](https://eic.cefet-rj.br/~dal/)

## License

MIT
