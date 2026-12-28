# Datasets — Multivariate Anomaly Benchmarks (`gecco`, `smd`, `psm`)

## Objective

Inspect the multivariate anomaly detection benchmark miniatures bundled in `pyharbinger`: `gecco` (water-quality monitoring), `smd` (Server Machine Dataset — OmniAnomaly, KDD 2019), and `psm` (Pooled Server Metrics — eBay, KDD 2021), and visualize their first sensor channels.


```python
from pyharbinger import Harbinger, datasets, har_plot

for name in ("gecco", "smd", "psm"):
    bench = datasets.benchmark(name)
    key = next(iter(bench))
    df = bench[key]
    print(f"{name} | first={key} | shape={df.shape} | tasks={datasets.benchmark_tasks(name)}")
    _ = har_plot(Harbinger(), df["value"], event=df["event"])
```

    gecco | first=tp | shape=(30, 4) | tasks=['anomaly', 'multivariate_anomaly']


    smd | first=feature_01 | shape=(30, 4) | tasks=['anomaly', 'multivariate_anomaly']
    psm | first=feature_0 | shape=(30, 4) | tasks=['anomaly', 'multivariate_anomaly']




![png](fig/06-domain-gecco/output_1_2.png)





![png](fig/06-domain-gecco/output_1_3.png)





![png](fig/06-domain-gecco/output_1_4.png)



## References

- Su, Y., Zhao, Y., Niu, C., Liu, R., Sun, W., & Pei, D. (2019). *Robust Anomaly Detection for Multivariate Time Series through Stochastic Recurrent Neural Network*. KDD '19, 2828–2837. doi:10.1145/3292500.3330672
- Abdulaal, A., Liu, Z., & Lancewicki, T. (2021). *Practical Approach to Asynchronous Multivariate Time Series Anomaly Detection and Localization*. KDD '21, 2485–2494. doi:10.1145/3447548.3467174
- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
