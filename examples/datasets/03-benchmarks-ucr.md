# Datasets — UCR Anomaly Archive

## Objective

Inspect the UCR Anomaly Archive miniatures (`ucr_ecg`, `ucr_int_bleeding`, `ucr_nasa`, `ucr_power_demand`).


```python
from pyharbinger import Harbinger, datasets, har_plot

ucr_names = [n for n in datasets.list_benchmarks() if n.startswith("ucr_")]
for name in ucr_names:
    col = datasets.benchmark(name)
    key = next(iter(col))
    print(f"{name} | first={key} | shape={col[key].shape}")
```

    ucr_ecg | first=011_ECG1 | shape=(30, 4)
    ucr_int_bleeding | first=024_InternalBleeding10 | shape=(30, 4)
    ucr_nasa | first=048_TkeepFifthMARS | shape=(30, 4)
    ucr_power_demand | first=044_PowerDemand1 | shape=(30, 4)



```python
ucr = datasets.benchmark("ucr_ecg")
df = next(iter(ucr.values()))
_ = har_plot(Harbinger(), df["value"], event=df["event"])
```



![png](fig/03-benchmarks-ucr/output_2_0.png)



## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
