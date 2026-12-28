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

# Anomaly Detection — Fuzzy Consensus Ensemble (`HarEnsembleFuzzy`)

## Objective

Combine multiple anomaly detectors with temporal fuzzy consensus via `HarEnsembleFuzzy` and visualize both the consensus score and per-member votes.

```python
from pyharbinger import (
    HanrFbiad,
    HanrFft,
    HanrHistogram,
    HarEnsembleFuzzy,
    datasets,
    har_ensemble_plot,
    har_ensemble_plot_models,
)

dataset = datasets.examples_anomalies()["point_anomaly"]
serie, event = dataset["serie"], dataset["event"]

model = HarEnsembleFuzzy(HanrFft(), HanrFbiad(), HanrHistogram()).fit(serie)
detection = model.detect(serie)
print(detection[detection["event"]])
```

```python
evaluation = model.evaluate(detection, event)
print(evaluation["confMatrix"])
_ = har_ensemble_plot(detection, serie)
```

```python
_ = har_ensemble_plot_models(detection, serie)
```

## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
