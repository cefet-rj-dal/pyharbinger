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

# Change-Point Detection — ChangeFinder ARIMA (`HcpCfArima`)

## Objective

`HcpCfArima` combines online autoregressive SDAR ChangeFinder scores with Gaussian mean+variance break detection.

```python
from pyharbinger import HcpCfArima, Harbinger, datasets, har_plot

dataset = datasets.examples_changepoints()["multiregime"]
serie, event = dataset["serie"], dataset["event"]
_ = har_plot(Harbinger(), serie, event=event)
```

### Fit, detect, and evaluate

```python
model = HcpCfArima(sw_size=10).fit(serie)
detection = model.detect(serie)
print(detection[detection["event"]])
```

```python
evaluation = model.evaluate(detection, event)
print(evaluation["confMatrix"])
```

### Plot detections

```python
_ = har_plot(model, serie, detection, event)
```

## References

- Takeuchi, J., Yamanishi, K. (2006). A unifying framework for detecting outliers and change points from time series. *IEEE TKDE*, 18(4), 482-492.
- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
