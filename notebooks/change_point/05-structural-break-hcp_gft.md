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

# Change-Point Detection — Generalized Fluctuation Test (`HcpGft`)

## Objective

`HcpGft` detects multiple structural breaks via native mean + variance segmentation with the Liu-Wu-Zidek (LWZ) penalty.

```python
from pyharbinger import HcpGft, Harbinger, datasets, har_plot

dataset = datasets.examples_changepoints()["multiregime"]
serie, event = dataset["serie"], dataset["event"]
_ = har_plot(Harbinger(), serie, event=event)
```

### Fit, detect, and evaluate

```python
model = HcpGft().fit(serie)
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

- Bai, J., Perron, P. (2003). Computation and analysis of multiple structural change models. *Journal of Applied Econometrics*, 18(1), 1-22.
- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
