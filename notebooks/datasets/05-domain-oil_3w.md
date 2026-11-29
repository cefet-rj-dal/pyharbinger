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

# Datasets — Oil 3W (Multivariate)

## Objective

Inspect the multivariate 3W oil-well datasets (`oil_3w_Type_1` .. `oil_3w_Type_8`) and plot one of the pressure/temperature sensor channels.

```python
from pyharbinger import Harbinger, datasets, har_plot

oil_names = [n for n in datasets.list_benchmarks() if n.startswith("oil_3w_")]
for name in oil_names:
    col = datasets.benchmark(name)
    key = next(iter(col))
    print(f"{name} | first={key} | shape={col[key].shape}")
```

```python
oil = datasets.benchmark("oil_3w_Type_1")
df = next(iter(oil.values()))
print("Columns:", list(df.columns))
_ = har_plot(Harbinger(), df["p_pdg"], event=df["event"])
```

## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
