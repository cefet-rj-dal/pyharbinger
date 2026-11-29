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

# Datasets — GECCO Water-Quality Benchmark

## Objective

Inspect the `gecco` water-quality monitoring benchmark miniature and visualize its first series.

```python
from pyharbinger import Harbinger, datasets, har_plot

gecco = datasets.benchmark("gecco")
key = next(iter(gecco))
df = gecco[key]
print(f"gecco | first={key} | shape={df.shape} | url={datasets.benchmark_url('gecco')}")
df.head()
```

```python
_ = har_plot(Harbinger(), df["value"], event=df["event"])
```

## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
