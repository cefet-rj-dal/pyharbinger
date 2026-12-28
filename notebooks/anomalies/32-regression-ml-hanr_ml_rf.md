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

# Anomaly Detection — ML Regression with Random Forest (`HanrMl` + `TsRf`)

## Objective

Use `HanrMl` with `pytspredit.TsRf` to forecast one step ahead over sliding windows, compute residuals, and flag unusual deviations as anomalies.

```python
import warnings
warnings.filterwarnings("ignore")

import pytspredit as ts
from pyharbinger import HanrMl, Harbinger, datasets, har_plot

dataset = datasets.examples_anomalies()["point_anomaly"]
serie, event = dataset["serie"], dataset["event"]
_ = har_plot(Harbinger(), serie, event=event)
```

### Fit, detect, and evaluate

```python
model = HanrMl(ts.TsRf(ts.TsNormGminmax(), input_size=4)).fit(serie)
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

- Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5-32.
- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
