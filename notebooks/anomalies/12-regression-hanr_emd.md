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

# Anomaly Detection — EMD (`HanrEmd`)

## Objective

`HanrEmd` decomposes the series with native Empirical Mode Decomposition (`pytspredit.emd.emd`) and flags anomalies in the high-frequency component.

```python
from pyharbinger import HanrEmd, Harbinger, datasets, har_plot

dataset = datasets.examples_anomalies()["point_anomaly"]
serie, event = dataset["serie"], dataset["event"]
_ = har_plot(Harbinger(), serie, event=event)
```

### Fit, detect, and evaluate

```python
model = HanrEmd().fit(serie)
detection = model.detect(serie)
print(detection[detection["event"]])
```

```python
evaluation = model.evaluate(detection, event)
print(evaluation["confMatrix"])
print("F1:", evaluation["F1"])
```

### Plot detections

```python
_ = har_plot(model, serie, detection, event)
```

## References

- Huang, N. E., Shen, Z., Long, S. R., et al. (1998). The empirical mode decomposition and the Hilbert spectrum for nonlinear and non-stationary time series analysis. *Proc. R. Soc. Lond. A*, 454, 903-995.
- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
