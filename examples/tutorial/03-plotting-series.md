# Tutorial 03 — Plotting Series

## Objective

`har_plot()` is part of the analytical workflow, not just a presentation helper. A quick plot reveals trends, level shifts, bursts, and labeled events before any detector is configured.


```python
from pyharbinger import Harbinger, datasets, har_plot

uni = datasets.examples_anomalies()["point_anomaly"]
_ = har_plot(Harbinger(), uni["serie"], event=uni["event"])
```



![png](fig/03-plotting-series/output_1_0.png)



### Plotting a selected channel from a multivariate series


```python
oil = datasets.benchmark("oil_3w_Type_1")
mv = next(iter(oil.values()))
sensor_cols = [c for c in mv.columns if c not in ("idx", "event", "type")]
print("Sensors:", sensor_cols)
_ = har_plot(Harbinger(), mv["p_tpt"], event=mv["event"])
```

    Sensors: ['p_pdg', 'p_tpt', 't_tpt', 'p_mon_ckp', 't_jus_ckp', 'p_jus_ckgl', 'qgl']




![png](fig/03-plotting-series/output_3_1.png)



## References

- Ogasawara, E., Salles, R., Porto, F., Pacitti, E. (2025). *Event Detection in Time Series*. Springer. doi:10.1007/978-3-031-75941-3
