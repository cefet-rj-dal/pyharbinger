---
jupyter:
  jupytext:
    text_representation:
      extension: .md
      format_name: markdown
  kernelspec:
    display_name: Python 3
    language: python
    name: python3
---

# GARCH anomaly and change-point detection (GARCH++)

`HanrGarch` and `HcpGarch` use a self-contained NumPy/SciPy ARMA(1,1)-GARCH(1,1)
maximum-likelihood filter (Engle 1982; Bollerslev 1986) with no external GARCH
dependency:

- `HanrGarch`: flags large standardized GARCH residuals $z_t = \varepsilon_t / \sigma_t$.
- `HcpGarch` (`++`): combines BIC-penalized step-change segmentation on
  $\log(\sigma_t^2)$ (Inclán & Tiao 1994; Kokoszka & Leipus 2000) with
  ChangeFinder smoothing on standardized residuals.

```python
from pyharbinger import HanrGarch, HarEvalSoft, HcpGarch, datasets

# Anomaly detection on volatile series
anom = datasets.examples_anomalies()["volatile"]
m_an = HanrGarch().fit(anom["serie"])
d_an = m_an.detect(anom["serie"])
print("HanrGarch volatile:", d_an.index[d_an["event"]].tolist())
print("SoftED-F1:", round(HarEvalSoft().evaluate(d_an["event"], anom["event"])["F1"], 4))

# Change-point detection on increasing_amplitude series
cp = datasets.examples_changepoints()["increasing_amplitude"]
m_cp = HcpGarch().fit(cp["serie"])
d_cp = m_cp.detect(cp["serie"])
print("HcpGarch increasing_amplitude:", d_cp.index[d_cp["event"]].tolist())
print("SoftED-F1:", round(HarEvalSoft().evaluate(d_cp["event"], cp["event"])["F1"], 4))
```
