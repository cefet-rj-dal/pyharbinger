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

# Tutorial 05 — Model-Based Anomaly Detection

## Objective

After a density baseline, the next step is to model the expected dynamics of the series and inspect the residuals. `HanrArima` fits an automatic ARIMA model (reusing `pytspredit.fit_arima`) and flags large residuals as anomalies.

```python
import warnings
warnings.filterwarnings("ignore")

from pyharbinger import HanrArima, datasets, har_plot

dataset = datasets.examples_anomalies()["point_anomaly"]
model = HanrArima().fit(dataset["serie"])
detection = model.detect(dataset["serie"])
print(detection[detection["event"]])
```

```python
evaluation = model.evaluate(detection, dataset["event"])
print(evaluation["confMatrix"])
print("F1:", evaluation["F1"])
```

```python
_ = har_plot(model, dataset["serie"], detection, dataset["event"])
```

## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
