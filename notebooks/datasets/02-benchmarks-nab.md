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

# Datasets — Numenta Anomaly Benchmark (NAB)

## Objective

Inspect the NAB collections bundled as miniatures in `pyharbinger` (`nab_artificialWithAnomaly`, `nab_realAWSCloudwatch`, `nab_realAdExchange`, `nab_realKnownCause`, `nab_realTraffic`, `nab_realTweets`).

```python
from pyharbinger import Harbinger, datasets, har_plot

nab_names = [n for n in datasets.list_benchmarks() if n.startswith("nab_")]
for name in nab_names:
    col = datasets.benchmark(name)
    key = next(iter(col))
    print(f"{name} | first={key} | shape={col[key].shape}")
```

```python
nab = datasets.benchmark("nab_artificialWithAnomaly")
df = next(iter(nab.values()))
_ = har_plot(Harbinger(), df["value"], event=df["event"])
```

## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
