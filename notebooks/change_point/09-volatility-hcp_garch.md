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

# Change-Point Detection — GARCH Volatility (`HcpGarch`)

## Objective

`HcpGarch` detects volatility and regime breaks using native ARMA(1,1)-GARCH(1,1) log-variance BIC segmentation fused with ChangeFinder on standardized residuals.

```python
import warnings
warnings.filterwarnings('ignore')

from pyharbinger import HcpGarch, Harbinger, datasets, har_plot

dataset = datasets.examples_changepoints()["volatility"]
serie, event = dataset["serie"], dataset["event"]
_ = har_plot(Harbinger(), serie, event=event)
```

### Fit, detect, and evaluate

```python
model = HcpGarch().fit(serie)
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

- Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. *Journal of Econometrics*, 31(3), 307-327.
- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
