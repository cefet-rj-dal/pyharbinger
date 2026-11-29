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

# Multivariate Anomaly Detection — PCA (`HmuPca`)

## Objective

Detect anomalies in a multivariate time series using `HmuPca`, which projects observations onto the leading principal components and flags large reconstruction errors.

```python
import pandas as pd
from pyharbinger import HmuPca, datasets, har_plot

raw = datasets.examples_harbinger()["multidimensional"]
features = raw[["serie", "x"]]
event = raw["event"]

model = HmuPca().fit(features)
detection = model.detect(features)
print(detection[detection["event"]])
```

```python
evaluation = model.evaluate(detection, event)
print(evaluation["confMatrix"])
_ = har_plot(model, raw["serie"], detection, event)
```

## References

- Jolliffe, I. T. (2002). *Principal Component Analysis*. Springer.
- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
