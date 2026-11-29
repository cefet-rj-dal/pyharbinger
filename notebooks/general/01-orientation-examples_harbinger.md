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

# General Orientation — `examples_harbinger`

## Objective

Inspect the general `examples_harbinger` collection (`nonstationarity`, global temperature, multidimensional, and Seattle series) using the base `Harbinger` contract and `har_plot()`.

```python
from pyharbinger import Harbinger, datasets, har_plot

col = datasets.examples_harbinger()
print("Available series:", list(col.keys()))
```

```python
model = Harbinger()
for name in ("nonstationarity", "global_temperature_yearly", "seattle_week"):
    df = col[name]
    det = model.fit(df["serie"]).detect(df["serie"])
    _ = har_plot(model, df["serie"], det, df["event"])
```

## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
