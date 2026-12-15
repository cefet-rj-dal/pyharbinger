# Datasets — MIT-BIH Arrhythmia (ECG)

## Objective

Inspect the frozen 50,000-observation MIT-BIH benchmark (`mit_bih_50k`) and the historical ECG collections separated by lead (`mit_bih_MLII`, `mit_bih_V1`, `mit_bih_V2`, `mit_bih_V5`).


```python
from pyharbinger import Harbinger, datasets, har_plot

mit_names = [n for n in datasets.list_benchmarks() if n.startswith("mit_bih_")]
for name in mit_names:
    col = datasets.benchmark(name)
    key = next(iter(col))
    print(f"{name} | first={key} | shape={col[key].shape}")
```

    mit_bih_50k | first=r102_V2 | shape=(30, 10)
    mit_bih_MLII | first=r100_MLII | shape=(30, 5)
    mit_bih_V1 | first=r101_V1 | shape=(30, 5)
    mit_bih_V2 | first=r102_V2 | shape=(30, 5)
    mit_bih_V5 | first=r100_V5 | shape=(30, 5)



```python
mit = datasets.benchmark("mit_bih_50k")
df = next(iter(mit.values()))
_ = har_plot(Harbinger(), df["value"], event=df["event"])
```



![png](fig/04-domain-mit_bih/output_2_0.png)



The miniature contains 30 rows of the first series. Materializing the full
benchmark yields 78 series from 39 independent subjects, each with the frozen
source interval from sample 50,001 through 100,000:


```python
full = datasets.loadfulldata("mit_bih_50k")
assert len(full) == 78
assert len({frame["subject"].iloc[0] for frame in full.values()}) == 39
assert all(len(frame) == 50_000 for frame in full.values())
```

## References

- Moody, G. B., Mark, R. G. (2001). The impact of the MIT-BIH Arrhythmia Database.
- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
