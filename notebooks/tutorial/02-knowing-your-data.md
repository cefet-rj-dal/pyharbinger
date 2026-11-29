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

# Tutorial 02 — Knowing Your Data

## Objective

Before choosing a detector, inspect the schema, dimensionality, and event column of your series. `pyharbinger` ships both univariate and multivariate benchmark miniatures (expandable via `datasets.loadfulldata()`).

```python
from pyharbinger import Harbinger, datasets, har_plot

a1 = datasets.benchmark("A1Benchmark")
first_key = next(iter(a1))
uni = a1[first_key]
print("Series name:", first_key, "| shape:", uni.shape)
uni.head()
```

```python
_ = har_plot(Harbinger(), uni["value"], event=uni["event"])
```

### Inspecting a multivariate benchmark

```python
oil = datasets.benchmark("oil_3w_Type_1")
oil_key = next(iter(oil))
mv = oil[oil_key]
print("Series name:", oil_key, "| columns:", list(mv.columns))
mv.head()
```

```python
_ = har_plot(Harbinger(), mv["p_pdg"], event=mv["event"])
```

## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
