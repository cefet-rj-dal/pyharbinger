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

# Transformations — Moving-Average Smoothing (`mas`)

## Objective

Show how `mas()` smooths a time series with different window orders (`order=5` and `order=15`) to suppress short-term noise and reveal broader structure.

```python
from pyharbinger import Harbinger, datasets, har_plot, mas

dataset = datasets.examples_changepoints()["mean_shift"]
_ = har_plot(Harbinger(), dataset["serie"], event=dataset["event"])
```

```python
ma_5 = mas(dataset["serie"], order=5)
_ = har_plot(Harbinger(), ma_5, event=dataset["event"].iloc[4:].reset_index(drop=True))
```

```python
ma_15 = mas(dataset["serie"], order=15)
_ = har_plot(Harbinger(), ma_15, event=dataset["event"].iloc[14:].reset_index(drop=True))
```

## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
