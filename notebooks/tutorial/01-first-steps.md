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

# Tutorial 01 — First Steps

## Objective

This tutorial introduces the basic `pyharbinger` Experiment Line workflow (`fit -> detect -> evaluate`) using a labeled synthetic time series and the base `Harbinger` object.

```python
from pyharbinger import Harbinger, datasets, har_plot

dataset = datasets.examples_anomalies()["point_anomaly"]
dataset.head()
```

### Visualize the raw series

`har_plot()` renders the signal together with its ground-truth event labels before any detector is configured.

```python
_ = har_plot(Harbinger(), dataset["serie"], event=dataset["event"])
```

### Run the base contract

The base `Harbinger()` object is a no-op detector that returns the canonical detection table (`idx`, `event`, `type`), which every concrete detector extends.

```python
model = Harbinger().fit(dataset["serie"])
detection = model.detect(dataset["serie"])
detection.head()
```

## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
