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

    A1Benchmark | first=real_1 | shape=(30, 4) | url=https://raw.githubusercontent.com/cefet-rj-dal/united/refs/heads/main/python/A1Benchmark.csv.gz
    A2Benchmark | first=synthetic_1 | shape=(30, 4) | url=https://raw.githubusercontent.com/cefet-rj-dal/united/refs/heads/main/python/A2Benchmark.csv.gz
    A3Benchmark | first=TS1 | shape=(30, 4) | url=https://raw.githubusercontent.com/cefet-rj-dal/united/refs/heads/main/python/A3Benchmark.csv.gz
    A4Benchmark | first=TS1 | shape=(30, 4) | url=https://raw.githubusercontent.com/cefet-rj-dal/united/refs/heads/main/python/A4Benchmark.csv.gz



```python
a1 = datasets.benchmark("A1Benchmark")
df = next(iter(a1.values()))
_ = har_plot(Harbinger(), df["value"], event=df["event"])
```



![png](fig/01-benchmarks-yahoo_benchmarks/output_2_0.png)



## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
