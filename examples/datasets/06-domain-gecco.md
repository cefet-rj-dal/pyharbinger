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

    gecco | first=tp | shape=(30, 4) | url=https://raw.githubusercontent.com/cefet-rj-dal/united/refs/heads/main/python/gecco.csv.gz





       idx  value  event  type
    0    1    6.5  False   NaN
    1    2    6.5  False   NaN
    2    3    6.5  False   NaN
    3    4    6.5  False   NaN
    4    5    6.5  False   NaN




```python
_ = har_plot(Harbinger(), df["value"], event=df["event"])
```



![png](fig/06-domain-gecco/output_2_0.png)



## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
