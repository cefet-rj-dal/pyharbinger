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

# Datasets — Yahoo Webscope S5 Benchmarks

## Objective

Inspect the Yahoo Webscope S5 benchmark datasets (`A1Benchmark`–`A4Benchmark`) shipped as embedded miniatures in `pyharbinger`. Pass any name to `datasets.loadfulldata(name)` to download the full archive on demand.

```python
from pyharbinger import Harbinger, datasets, har_plot

for name in ("A1Benchmark", "A2Benchmark", "A3Benchmark", "A4Benchmark"):
    col = datasets.benchmark(name)
    key = next(iter(col))
    df = col[key]
    print(f"{name} | first={key} | shape={df.shape} | url={datasets.benchmark_url(name)}")
```

```python
a1 = datasets.benchmark("A1Benchmark")
df = next(iter(a1.values()))
_ = har_plot(Harbinger(), df["value"], event=df["event"])
```

## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
