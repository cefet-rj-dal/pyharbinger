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

    nab_artificialWithAnomaly | first=art_daily_flatmiddle | shape=(30, 4)
    nab_realAWSCloudwatch | first=ec2_cpu_utilization_24ae8d | shape=(30, 4)
    nab_realAdExchange | first=exchange-2_cpc_results | shape=(30, 4)
    nab_realKnownCause | first=ambient_temperature_system_failure | shape=(30, 4)
    nab_realTraffic | first=occupancy_6005 | shape=(30, 4)
    nab_realTweets | first=Twitter_volume_AAPL | shape=(30, 4)



```python
nab = datasets.benchmark("nab_artificialWithAnomaly")
df = next(iter(nab.values()))
_ = har_plot(Harbinger(), df["value"], event=df["event"])
```



![png](fig/02-benchmarks-nab/output_2_0.png)



## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
