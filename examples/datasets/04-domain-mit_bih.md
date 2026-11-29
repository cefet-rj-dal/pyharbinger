# Datasets — MIT-BIH Arrhythmia (ECG)

## Objective

Inspect the MIT-BIH Arrhythmia ECG lead collections (`mit_bih_MLII`, `mit_bih_V1`, `mit_bih_V2`, `mit_bih_V5`).


```python
from pyharbinger import Harbinger, datasets, har_plot

mit_names = [n for n in datasets.list_benchmarks() if n.startswith("mit_bih_")]
for name in mit_names:
    col = datasets.benchmark(name)
    key = next(iter(col))
    print(f"{name} | first={key} | shape={col[key].shape}")
```

    mit_bih_MLII | first=r100_MLII | shape=(30, 5)
    mit_bih_V1 | first=r101_V1 | shape=(30, 5)
    mit_bih_V2 | first=r102_V2 | shape=(30, 5)
    mit_bih_V5 | first=r100_V5 | shape=(30, 5)



```python
mit = datasets.benchmark("mit_bih_MLII")
df = next(iter(mit.values()))
_ = har_plot(Harbinger(), df["value"], event=df["event"])
```



![png](fig/04-domain-mit_bih/output_2_0.png)



## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
