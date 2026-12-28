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

# Tutorial 03 — Plotting Series

## Objective

`har_plot()` is part of the analytical workflow, not just a presentation helper. A quick plot reveals trends, level shifts, bursts, and labeled events before any detector is configured.

```python
from pyharbinger import Harbinger, datasets, har_plot

uni = datasets.examples_anomalies()["point_anomaly"]
_ = har_plot(Harbinger(), uni["serie"], event=uni["event"])
```

### Plotting a selected channel from a multivariate series

```python
oil = datasets.benchmark("oil_3w_Type_1")
mv = next(iter(oil.values()))
sensor_cols = [c for c in mv.columns if c not in ("idx", "event", "type")]
print("Sensors:", sensor_cols)
_ = har_plot(Harbinger(), mv["p_tpt"], event=mv["event"])
```

## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
